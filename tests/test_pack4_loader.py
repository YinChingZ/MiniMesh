"""Independent full-checkpoint and actual file-read oracles for rank-local loading."""

import builtins
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import pytest

from minimesh.engine.safetensors_shard import LazyShardLoader, ShardPlan
from tests.safetensors_fixture import build_fixture, decode_affine, read_full_checkpoint, write_safetensors_file


def _selection(name, tensor, config, plan):
    """Select coordinates in the *on-disk* tensor independently of the loader's byte planner."""
    axes = [np.arange(size) for size in tensor.shape]
    fields = name.split(".")
    if not name.startswith("model.layers."):
        first, final = plan.layer_start == 0, plan.layer_stop == config["num_hidden_layers"]
        if name.startswith("model.embed_tokens."):
            return axes if first or (final and config["tie_word_embeddings"]) else None
        return axes if final else None

    if int(fields[2]) not in range(plan.layer_start, plan.layer_stop):
        return None
    if plan.expert_ids is not None:
        if "experts" in fields:
            owner = fields[fields.index("experts") + 1]
            if owner.isdecimal():
                if int(owner) not in plan.expert_ids:
                    return None
            else:
                axes[0] = np.array(sorted(plan.expert_ids), dtype=int)
        if "switch_mlp" in fields:
            axes[0] = np.array(sorted(plan.expert_ids), dtype=int)
    projection, field = fields[-2:]
    if field in {"gate_up_proj", "down_proj"}:
        projection = field
    if projection == "gate_up_proj":
        gate, up = np.split(axes[-2], 2)
        axes[-2] = np.concatenate((np.split(gate, plan.tp_size)[plan.tp_rank],
                                   np.split(up, plan.tp_size)[plan.tp_rank]))
        return axes
    if projection in {"q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"}:
        axis = -1 if field == "bias" else -2
        if projection in {"k_proj", "v_proj"} and config["num_key_value_heads"] < plan.tp_size:
            kv_heads = config["num_key_value_heads"]
            owned_head = plan.tp_rank * kv_heads // plan.tp_size
            axes[axis] = np.split(axes[axis], kv_heads)[owned_head]
            return axes
    elif projection in {"o_proj", "down_proj"} and field != "bias":
        axis = -1
    else:
        return axes
    axes[axis] = np.split(axes[axis], plan.tp_size)[plan.tp_rank]
    return axes


def _observe_file_reads(monkeypatch, files):
    """Intercept unbuffered headers and actual positional reads, identifying FDs by inode."""
    by_inode = {(p.stat().st_dev, p.stat().st_ino): p for p in files}
    spans = []
    orig_open, orig_pread = builtins.open, os.pread

    def pread(fd, size, offset):
        data = orig_pread(fd, size, offset)
        stat = os.fstat(fd)
        path = by_inode.get((stat.st_dev, stat.st_ino))
        if path is not None:
            spans.append((path, offset, offset + len(data)))
        return data

    class HeaderStream:
        def __init__(self, stream, path):
            self.stream, self.path = stream, path

        def read(self, size=-1):
            offset = self.stream.tell()
            data = self.stream.read(size)
            spans.append((self.path, offset, offset + len(data)))
            return data

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.stream.close()

        def __getattr__(self, name):
            return getattr(self.stream, name)

    def open_file(file, *args, **kwargs):
        stream = orig_open(file, *args, **kwargs)
        stat = os.fstat(stream.fileno())
        path = by_inode.get((stat.st_dev, stat.st_ino))
        if path is not None:
            # A buffered header read could fetch bytes beyond the header on a cache miss.
            assert isinstance(stream, io.FileIO), "checkpoint I/O must expose actual read intervals"
            return HeaderStream(stream, path)
        return stream

    monkeypatch.setattr(os, "pread", pread)
    monkeypatch.setattr(builtins, "open", open_file)
    monkeypatch.setattr(io, "open", open_file)
    return spans


def _check_rank(directory, config, raw, locations, decoded, plan, monkeypatch):
    files = {loc[0] for loc in locations.values()}
    header_ends = {path: header for path, _, _, header in locations.values()}
    with monkeypatch.context() as patch:
        reads = _observe_file_reads(patch, files)
        loader = LazyShardLoader(directory)
        assert all(end <= header_ends[path] for path, _, end in reads)
        shard = loader.load(plan)
    tensors = shard.tensors
    expected_bytes = {p: np.zeros(p.stat().st_size, dtype=bool) for p in files}
    expected_names = set()
    for name, tensor in raw.items():
        coords = _selection(name, tensor, config, plan)
        if coords is None:
            continue
        expected_names.add(name)
        actual = np.asarray(tensors[name])
        selected = np.ix_(*coords)
        assert actual.dtype == tensor.dtype, name
        np.testing.assert_array_equal(actual, tensor[selected], err_msg=name)
        path, start, stop, _ = locations[name]
        flags = np.zeros(tensor.shape, dtype=bool)
        flags[selected] = True
        expected_bytes[path][start:stop] = np.repeat(flags.ravel(), tensor.itemsize)
    assert set(tensors) == expected_names

    # Check the exact union of bytes physically read. An eager fallback or a
    # single read across gaps in a row-parallel matrix fails this check.
    observed = {p: np.zeros_like(wanted) for p, wanted in expected_bytes.items()}
    for path, start, end in reads:
        observed[path][max(start, header_ends[path]):end] = True
    for path in files:
        np.testing.assert_array_equal(observed[path], expected_bytes[path], err_msg=path.name)

    for name in expected_names:
        prefix = name.removesuffix(".weight")
        if not name.endswith(".weight") or prefix + ".scales" not in tensors:
            continue
        local = decode_affine(np.asarray(tensors[name]), np.asarray(tensors[prefix + ".scales"]),
                              np.asarray(tensors[prefix + ".biases"]), config["quantization"]["group_size"])
        full = decoded[name]
        axes = _selection(name, full, config, plan)
        np.testing.assert_array_equal(local, full[np.ix_(*axes)], err_msg=name)


@pytest.mark.parametrize("family,quantized,tied", [
    ("qwen2", False, False), ("qwen3", True, False), ("qwen2", True, True),
])
def test_dense_checkpoint_only_reads_owned_pp_tp_bytes(tmp_path, family, quantized, tied, monkeypatch):
    config, full = build_fixture(tmp_path, family=family, quantized=quantized, tied=tied)
    raw, locations = read_full_checkpoint(tmp_path)
    for start, stop in ((0, 1), (1, 2), (2, 4)):
        for rank in range(2):
            plan = ShardPlan(start, stop, tp_rank=rank, tp_size=2)
            _check_rank(tmp_path, config, raw, locations, full, plan, monkeypatch)


@pytest.mark.parametrize("family,layout,quantized", [
    ("qwen2_moe", "individual", False), ("qwen3_moe", "stacked", True),
    ("qwen3_moe", "hf_fused", False),
])
def test_read_only_assigned_experts_and_tp_slices(tmp_path, family, layout, quantized, monkeypatch):
    config, full = build_fixture(tmp_path, family=family, quantized=quantized, expert_layout=layout)
    raw, locations = read_full_checkpoint(tmp_path)
    plan = ShardPlan(1, 3, tp_rank=1, tp_size=2, expert_ids=(1, 3))
    _check_rank(tmp_path, config, raw, locations, full, plan, monkeypatch)


def test_hf_cache_snapshot_symlinks_with_replicated_kv_head(tmp_path, monkeypatch):
    repo = tmp_path / "models--offline--tiny"
    snap = repo / "snapshots" / ("1" * 40)
    blobs = repo / "blobs"
    blobs.mkdir(parents=True)
    config, full = build_fixture(snap, family="qwen2", kv_heads=1)
    # Mirror huggingface_hub's on-disk layout, including JSON metadata links.
    for path in snap.iterdir():
        blob = blobs / hashlib.sha256(path.read_bytes()).hexdigest()
        path.rename(blob)
        path.symlink_to(Path("../../blobs") / blob.name)
    raw, locations = read_full_checkpoint(snap)
    for rank in range(2):
        _check_rank(snap, config, raw, locations, full, ShardPlan(0, 2, rank, 2), monkeypatch)


def test_single_file_bfloat16_preserves_signed_raw_bits(tmp_path):
    config, _ = build_fixture(tmp_path / "source")
    raw, _ = read_full_checkpoint(tmp_path / "source")
    bits = np.resize(np.array([0x0000, 0x8000, 0x0001, 0x8080, 0x3FC0, 0xC060], "<u2"),
                     (config["hidden_size"],))
    raw["model.norm.weight"] = bits
    (tmp_path / "config.json").write_text(json.dumps(config))
    write_safetensors_file(tmp_path / "model.safetensors", raw.items())
    shard = LazyShardLoader(tmp_path).load(ShardPlan(3, 4))
    actual = np.asarray(shard.backend.cast(shard.tensors["model.norm.weight"], "float32"))
    np.testing.assert_array_equal(actual.view(np.uint32), bits.astype(np.uint32) << 16)


def test_incomplete_affine_triple_rejected_before_any_payload_read(tmp_path, monkeypatch):
    build_fixture(tmp_path, quantized=True)
    idx = tmp_path / "model.safetensors.index.json"
    index = json.loads(idx.read_text())
    del index["weight_map"]["model.layers.1.mlp.down_proj.biases"]
    idx.write_text(json.dumps(index))
    _, locations = read_full_checkpoint(tmp_path)
    files = {loc[0] for loc in locations.values()}
    ends = {path: header for path, _, _, header in locations.values()}
    with monkeypatch.context() as patch:
        reads = _observe_file_reads(patch, files)
        with pytest.raises(ValueError, match="biases|sidecar"):
            LazyShardLoader(tmp_path).load(ShardPlan(1, 2, 0, 2))
        assert all(end <= ends[path] for path, _, end in reads)
