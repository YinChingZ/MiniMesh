"""Checkpoint inspection, packed-kernel, graph-boundary and expert-routing preflight."""

from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from minimesh.core.backend import MLXBackend, get_backend
from minimesh.core.memory_governor import NodeProfile
from minimesh.core.protocol import FrameHeader, QuantMode
from minimesh.engine.distributed import _stage
from minimesh.engine.hybrid_pipeline import HybridPipeline, PipelineLayout
from minimesh.engine.moe_ep import DistributedMoELayer, ExpertPlacementPlanner
from minimesh.engine.safetensors_shard import LazyShardLoader, ShardPlan
from minimesh.engine.shadow_routing import plan_shadow_routes
from minimesh.engine.speculative_tree import TokenTree
from minimesh.profiler.tracer import Tracer
from minimesh.transport.local_sim import GIGE_1G
from scripts.inspect_checkpoint import inspect_checkpoint
from tests.safetensors_fixture import build_fixture, read_full_checkpoint, write_safetensors_file
from tests.test_pack1_foundation import _local_pool
from tests.test_pack4_hybrid_and_loader import SequentialGQA
from tests.test_pack4_loader import _observe_file_reads, _selection


@pytest.mark.parametrize("family", ["qwen2_moe", "qwen3"])
def test_preflight_header_boundaries_and_exact_rank_residency(tmp_path, monkeypatch, family):
    config, _ = build_fixture(tmp_path, family=family, quantized=True)
    raw, locations = read_full_checkpoint(tmp_path)
    files = {location[0] for location in locations.values()}
    end_of_header = {path: header for path, _, _, header in locations.values()}
    with monkeypatch.context() as patch:
        reads = _observe_file_reads(patch, files)
        patch.setenv("MINIMESH_BACKEND", "mlx")  # Price Metal storage on a CPU-only machine.
        patch.setattr(LazyShardLoader, "load", lambda *a, **kw: pytest.fail("preflight loaded tensors"))
        report = inspect_checkpoint(tmp_path, world_size=3, context_tokens=31, prefill_tokens=16, block_size=8)
    assert {p for p, _, _ in reads} == files
    assert all(stop <= end_of_header[p] for p, _, stop in reads)
    assert report["ready"] and report["schema"]["supported"]
    assert report["tensor_count"] == len(raw)
    assert report["disk_payload_bytes"] == sum(a.nbytes for a in raw.values())
    assert report["payload_bytes_read"] == 0
    has_experts = family == "qwen2_moe"
    if has_experts:
        assert any(".shared_expert.up_proj.scales" in name for name in raw)
        assert any(".experts.3.down_proj.biases" in name for name in raw)
    else:
        assert any(name.endswith("self_attn.k_norm.weight") for name in raw)
    for mode, plan in report["plans"].items():
        if mode == "EP" and not has_experts:
            assert plan["status"] == "not_applicable" and not plan["ranks"]
            continue
        assert plan["status"] == "fits" and plan["active_ranks"] == 3
        speculative = mode == "TPxPP"
        for rank, row in enumerate(plan["ranks"]):
            assert row["rank"] == rank
            assert row["total_bytes"] == row["weight_bytes"] + row["kv_bytes"] + row["scratch_bytes"]
            assert row["scratch_bytes"] > 0 and row["headroom_bytes"] > 0
            if rank == 0 and speculative:
                assert row["role"] == "draft" and row["weight_bytes"] == row["kv_bytes"] == 0
                continue
            shard = ShardPlan(*row["layers"], tp_size=plan["tp_size"], tp_rank=row["tp_rank"],
                              expert_ids=row["expert_ids"] if mode == "EP" else None)
            expected = 0
            for name, tensor in raw.items():
                axes = _selection(name, tensor, config, shard)
                if axes is not None:
                    expected += tensor.itemsize * math.prod(len(axis) for axis in axes)
            assert row["weight_bytes"] == expected
            layers = shard.layer_stop - shard.layer_start
            tree = 6 if speculative else 0
            blocks = math.ceil((31 + tree) / 8)
            head_count = config["num_key_value_heads"] // shard.tp_size
            assert row["kv_bytes"] == layers * ((blocks * 8 + tree) * 4 * head_count * config["head_dim"]
                                                + 16 * blocks)


def test_cli_flags_indexed_unknown_and_unindexed_physical_weights(tmp_path):
    build_fixture(tmp_path, family="qwen3", quantized=True)
    raw, locations = read_full_checkpoint(tmp_path)
    path = locations["model.layers.0.self_attn.q_proj.weight"][0]
    in_file = {name: value for name, value in raw.items() if locations[name][0] == path}
    sample = np.zeros((2, 2), dtype=np.float16)
    unknown = "model.layers.0.self_attn.unrecognized.weight"
    unindexed = "model.layers.0.unindexed_tensor"
    loose = "orphan_file.weight"
    in_file.update({unknown: sample, unindexed: sample})
    write_safetensors_file(path, in_file.items())
    write_safetensors_file(tmp_path / "extra.safetensors", [(loose, sample)])
    index = tmp_path / "model.safetensors.index.json"
    doc = json.loads(index.read_text())
    doc["weight_map"][unknown] = path.name
    index.write_text(json.dumps(doc))
    result = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / "scripts/inspect_checkpoint.py"),
                             "--model-dir", str(tmp_path), "--world-size", "3", "--json"],
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 1, result.stderr or result.stdout
    report = json.loads(result.stdout)
    assert report["tensor_count"] == len(raw) + 3
    diagnostics = json.dumps(report["schema"])
    for name in (unknown, unindexed, loose):
        assert name in diagnostics
    assert not report["ready"] and not report["schema"]["supported"] and not report["plans"]


def test_preflight_preserves_required_byte_counts_for_unsafe_nodes(tmp_path):
    build_fixture(tmp_path, quantized=True)
    profiles = [NodeProfile(1024**2, available_bytes=1024) for _ in range(2)]
    report = inspect_checkpoint(tmp_path, world_size=2, profiles=profiles)
    assert not report["ready"]
    for mode in ("PP", "TPxPP"):
        plan = report["plans"][mode]
        assert plan["status"] == "over_budget" and plan["reason"]
        assert all(row["total_bytes"] > row["safe_bytes"] for row in plan["ranks"])
        assert all(row["weight_bytes"] > 0 and row["headroom_bytes"] < 0 for row in plan["ranks"])


def test_unsupported_architecture_reports_physical_key_names(tmp_path):
    config, _ = build_fixture(tmp_path, family="qwen2")
    config["model_type"] = "unimplemented_model"
    (tmp_path / "config.json").write_text(json.dumps(config))
    raw, _ = read_full_checkpoint(tmp_path)
    report = inspect_checkpoint(tmp_path, world_size=2)
    assert set(report["schema"]["unknown"]) == set(raw)
    assert "unimplemented_model" in report["schema"]["incompatible"][0]
    assert not report["ready"]


def test_checkpoint_larger_than_four_gib_reads_only_its_header(tmp_path, monkeypatch):
    # Sparse regular file. Only header pages are backed on disk, even on CPU CI.
    hidden, q_heads, kv_heads, head_dim = 4096, 32, 8, 128
    vocab, intermediate, layers = 151936, 11008, 8
    config = dict(model_type="qwen3", hidden_size=hidden, vocab_size=vocab, intermediate_size=intermediate,
                  num_hidden_layers=layers, num_attention_heads=q_heads, num_key_value_heads=kv_heads,
                  head_dim=head_dim, max_position_embeddings=32768, tie_word_embeddings=False)
    (tmp_path / "config.json").write_text(json.dumps(config))
    dims = {"model.embed_tokens.weight": (vocab, hidden), "lm_head.weight": (vocab, hidden),
            "model.norm.weight": (hidden,)}
    for layer in range(layers):
        prefix = f"model.layers.{layer}."
        for name in ("input_layernorm", "post_attention_layernorm"):
            dims[prefix + name + ".weight"] = (hidden,)
        for name in ("q_norm", "k_norm"):
            dims[prefix + f"self_attn.{name}.weight"] = (head_dim,)
        for name, out in (("q_proj", hidden), ("k_proj", kv_heads * head_dim),
                          ("v_proj", kv_heads * head_dim), ("o_proj", hidden)):
            dims[prefix + f"self_attn.{name}.weight"] = (out, hidden)
        for name in ("gate_proj", "up_proj"):
            dims[prefix + f"mlp.{name}.weight"] = (intermediate, hidden)
        dims[prefix + "mlp.down_proj.weight"] = (hidden, intermediate)

    header, size = {}, 0
    for name, shape in dims.items():
        end = size + 2 * math.prod(shape)
        header[name] = dict(dtype="F16", shape=shape, data_offsets=[size, end])
        size = end
    assert size > 4 * 2**30
    packed = json.dumps(header, separators=(",", ":")).encode()
    packed += b" " * (-len(packed) % 8)
    path = tmp_path / "model.safetensors"
    with path.open("wb") as stream:
        stream.write(len(packed).to_bytes(8, "little") + packed)
        stream.truncate(8 + len(packed) + size)
    reads = _observe_file_reads(monkeypatch, {path})
    report = inspect_checkpoint(tmp_path, world_size=3, context_tokens=32)
    assert report["fitting_plans"] == ["PP", "TPxPP"]
    assert report["disk_payload_bytes"] == size
    assert sum(row["weight_bytes"] for row in report["plans"]["PP"]["ranks"]) == size
    assert [(offset, stop) for _, offset, stop in reads] == [(0, 8), (8, 8 + len(packed))]


def test_mlx_group_abi_and_unused_pipeline_ranks(tmp_path):
    config, _ = build_fixture(tmp_path, family="qwen3", quantized=True)
    raw, locations = read_full_checkpoint(tmp_path)
    config["quantization"]["group_size"] = 16
    (tmp_path / "config.json").write_text(json.dumps(config))
    for path in {loc[0] for loc in locations.values()}:
        # Split every 32-value affine group into two equal 16-value groups.
        tensors = ((name, np.repeat(x, 2, axis=-1) if name.endswith((".scales", ".biases")) else x)
                   for name, x in raw.items() if locations[name][0] == path)
        write_safetensors_file(path, tensors)
    cpu = inspect_checkpoint(tmp_path, profiles=[NodeProfile(16 * 2**30)] * 6, backend="numpy")
    assert cpu["world_size"] == 6
    assert cpu["schema"]["supported"] and cpu["fitting_plans"] == ["PP", "TPxPP"]
    pipeline = cpu["plans"]["PP"]
    assert pipeline["active_ranks"] == 4
    assert [row["role"] for row in pipeline["ranks"]] == ["target"] * 4 + ["idle"] * 2
    assert all(row["total_bytes"] == 0 for row in pipeline["ranks"][4:])
    metal = inspect_checkpoint(tmp_path, world_size=6, backend="mlx")
    assert not metal["ready"] and not metal["fitting_plans"]
    assert any("group" in issue and "16" in issue for issue in metal["schema"]["incompatible"])


def test_loader_materializes_each_packed_shard_tensor_before_the_next_import(tmp_path, monkeypatch):
    build_fixture(tmp_path, family="qwen3", quantized=True)
    loader = LazyShardLoader(tmp_path)
    backend = loader.backend
    import_tensor, evaluate = backend.checkpoint_from_bytes, backend.eval
    pending, evaluated = [], []

    def track_import(data, shape, dtype):
        assert not pending, "more than one host import is in flight"
        value = import_tensor(data, shape, dtype)
        pending.append(value)
        return value

    def track_eval(value):
        assert pending.pop() is value
        evaluated.append(id(value))
        evaluate(value)

    monkeypatch.setattr(backend, "checkpoint_from_bytes", track_import)
    monkeypatch.setattr(backend, "eval", track_eval)
    shard = loader.load(ShardPlan(1, 2))
    assert not pending
    assert set(evaluated) == {id(value) for value in shard.tensors.values()}
    assert shard.backend.dtype(shard.tensors["model.layers.1.self_attn.q_proj.weight"]) == "uint32"


def test_all_local_shadow_and_primary_hits_skip_codec_and_wire(monkeypatch):
    world = 3
    placement = ExpertPlacementPlanner(world, world, [12] * world, 4).plan(
        [1] * world, top_h=world)
    ids = [np.array([[src], [(src + 1) % world]], dtype=np.int32) for src in range(world)]
    counts = [np.bincount(route.ravel(), minlength=world) for route in ids]
    plan = plan_shadow_routes(placement, counts)
    # Intentionally neither half-precision nor INT8 representable.
    hidden = np.array([[.12345678, 1.0001234], [-.98765123, 3.0010002]], dtype=np.float32)
    gates = np.ones((2, 1), dtype=np.float32)

    def unexpected(*args, **kwargs):
        raise AssertionError("a local MoE route attempted to construct or send a wire frame")

    with _local_pool(world) as fleet, ThreadPoolExecutor(world) as pool:
        monkeypatch.setattr(FrameHeader, "from_layout", unexpected)
        jobs = []
        evaluated = [[] for _ in fleet]
        for rank, net in enumerate(fleet):
            net.tracer = Tracer(rank)
            monkeypatch.setattr(net, "_send_many", unexpected)
            mx = MLXBackend.__new__(MLXBackend)
            def record_eval(*arrays, evaluate=net.backend.eval, out=evaluated[rank]):
                evaluate(*arrays)
                out.extend(arrays)

            mx._xp = SimpleNamespace(eval=record_eval)
            monkeypatch.setattr(net.backend, "eval", mx.eval)
            experts = {expert: (lambda rows, gain=expert + 1: rows * gain)
                       for expert in placement.experts_for_rank(rank)}
            layer = DistributedMoELayer(net, placement, experts)
            jobs.append(pool.submit(layer.forward, hidden, ids[rank], gates, step_id=401,
                                    mode=QuantMode.INT8, routing_plan=plan, timeout=5))
        for rank, job in enumerate(jobs):
            actual = job.result(10)
            expected = hidden * (ids[rank] + 1).astype(np.float32)
            assert (actual.shape, np.asarray(actual).dtype) == (expected.shape, expected.dtype)
            assert any(value is actual for value in evaluated[rank])
            np.testing.assert_array_equal(actual, expected)
            events = fleet[rank].tracer.snapshot()["events"]
            assert any(e["name"] == "compute" for e in events)
            assert not any(e["name"] in {"quantize", "dequantize", "net_send", "net_recv"} for e in events)


def test_live_shadow_overflow_balances_expert_calls_across_idle_ranks():
    world, rows = 3, 18
    planner = ExpertPlacementPlanner(1, world, [4] * world, 4)
    uniform = planner.plan()
    shadow = planner.plan([rows], top_h=1, primary_by_expert=uniform.primaries)
    inputs = np.arange(rows * 2, dtype=np.float16).reshape(rows, 2)
    source = next(rank for rank in range(world) if rank != uniform.primaries[0])
    observed = []
    with _local_pool(world, GIGE_1G) as fleet, ThreadPoolExecutor(world) as pool:
        for step, placement in enumerate((uniform, shadow)):
            loads = [0] * world
            jobs = []

            def expert(batch, rank):
                loads[rank] += len(batch)
                return batch + 1

            for rank, net in enumerate(fleet):
                hidden = inputs if rank == source else inputs[:0]
                experts = {e: (lambda x, owner=rank: expert(x, owner))
                           for e in placement.experts_for_rank(rank)}
                layer = DistributedMoELayer(net, placement, experts)
                jobs.append(pool.submit(layer.forward, hidden, np.zeros((len(hidden), 1), np.int32),
                                        np.ones((len(hidden), 1), np.float32), step_id=410 + step,
                                        mode=QuantMode.FP16, timeout=5))
            for rank, job in enumerate(jobs):
                expected = inputs + 1 if rank == source else inputs[:0]
                actual = job.result(10)
                assert (actual.shape, np.asarray(actual).dtype) == (expected.shape, expected.dtype)
                np.testing.assert_array_equal(actual, expected)
            assert sum(loads) == rows
            observed.append(loads)
    assert max(observed[0]) == rows
    assert 0 < min(observed[1]) <= max(observed[1]) <= 7  # ceil(1.15 * 18/3)


def _decode_words(weights, scales, offsets, group_size, bits):
    shifts = np.arange(0, 32, bits, dtype=np.uint32)
    codes = (weights[..., None] >> shifts) & ((1 << bits) - 1)
    grouped = codes.reshape(*scales.shape, group_size).astype(np.float32)
    return (grouped * scales.astype(np.float32)[..., None] + offsets.astype(np.float32)[..., None]).reshape(
        weights.shape[0], -1)


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("device", ["cpu_mock", "mlx"])
def test_native_affine_linear_dispatch_and_bounded_embedding_gather(bits, device):
    if device == "mlx" and (platform.system() != "Darwin" or platform.machine() != "arm64"
                            or importlib.util.find_spec("mlx") is None):
        pytest.skip("native Metal packed matrix multiplication requires Apple Silicon with MLX")
    rng = np.random.default_rng(73)
    packed = rng.integers(0, 2**32, (128, 64 * bits // 32), dtype=np.uint32)
    scales = rng.uniform(.001, .02, (128, 2)).astype(np.float16)
    offsets = rng.uniform(-.12, .02, (128, 2)).astype(np.float16)
    x = rng.normal(size=(2, 3, 64)).astype(np.float16)
    expected_weight = _decode_words(packed, scales, offsets, 32, bits)
    expected = x.astype(np.float32) @ expected_weight.T
    calls = []

    expected_bits = bits
    def native_matmul(rows, weights, scales, biases, *, transpose, group_size, bits):
        assert weights is packed and weights.dtype == np.uint32 and rows.dtype == np.float32
        assert (transpose, group_size, bits) == (True, 32, expected_bits)
        calls.append("packed")
        return rows @ _decode_words(weights, scales, biases, group_size, bits).T

    def native_dequantize(weights, scales, biases, *, group_size, bits):
        assert weights.shape == (3, packed.shape[1]) and bits == expected_bits
        calls.append("gathered")
        return _decode_words(weights, scales, biases, group_size, bits)

    spy = MLXBackend.__new__(MLXBackend)
    spy._xp = SimpleNamespace(float16=np.float16, float32=np.float32, uint32=np.uint32,
                              take=np.take, quantized_matmul=native_matmul, dequantize=native_dequantize)
    spy.array = np.asarray
    backends = (spy, get_backend("numpy")) if device == "cpu_mock" else (get_backend("mlx"),)
    for be in backends:
        weights, s, o = [be.array(v) for v in (packed, scales, offsets)]
        result = be.quantized_linear(be.array(x), weights, s, o, 32, bits)
        result = np.asarray(result)
        assert result.shape == expected.shape and result.dtype == np.float32
        np.testing.assert_allclose(result, expected, rtol=1e-5, atol=2e-5)
        ids = (78, 0, 78)
        rows = be.dense_embedding(ids, weights, scales=s, offsets=o, quantization=(32, bits))
        np.testing.assert_array_equal(np.asarray(rows), expected_weight[list(ids)])
    if device == "cpu_mock":
        assert calls == ["packed", "gathered"]


@pytest.mark.parametrize("source_family,declared_family", [("qwen2", "qwen3"), ("qwen3", "qwen2")])
def test_optional_qk_norm_unit_offset_and_evaluation_boundaries(tmp_path, monkeypatch, source_family, declared_family):
    cfg, weights = build_fixture(tmp_path, family=source_family)
    cfg.update(model_type=declared_family, rms_norm_add_unit_offset=True, rope_theta=4123.0)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    if source_family == "qwen3":
        # A persisted default-RoPE vector takes precedence over the config's base.
        # This theta gives exact dyadic frequencies in the stored FP16 vector.
        cfg = dict(cfg, rope_theta=16**4)
        freq = cfg["rope_theta"] ** (-np.arange(cfg["head_dim"] // 2) * 2.0 / cfg["head_dim"])
        name = "model.rotary_emb.inv_freq"
        write_safetensors_file(tmp_path / "freq.safetensors", [(name, freq.astype("<f2"))])
        path = tmp_path / "model.safetensors.index.json"
        index = json.loads(path.read_text())
        index["weight_map"][name] = "freq.safetensors"
        index["metadata"]["total_size"] += 2 * len(freq)
        path.write_text(json.dumps(index))
    for name, tensor in weights.items():
        if "norm.weight" in name:
            weights[name] = tensor + np.float32(1)
    oracle = SequentialGQA(cfg, weights, precision="float32")
    be = get_backend("numpy")
    net = SimpleNamespace(backend=be, world_size=2, rank=1, tracer=None)
    pipe = HybridPipeline.from_checkpoint(net, PipelineLayout(2, draft=True), tmp_path, num_blocks=8,
                                          block_size=2, max_bytes=1 << 20, hidden_dtype="float32")
    # Observe exact returned arrays at the MLX lazy-evaluation API without requiring Metal.
    pending = []
    def record_eval(*arrays):
        if pending and any(value is pending[0] for value in arrays):
            pending.pop()
    mx = MLXBackend.__new__(MLXBackend)
    mx._xp = SimpleNamespace(eval=record_eval)
    monkeypatch.setattr(be, "eval", mx.eval)
    def watch(fn):
        def checked(*args):
            assert not pending, "the previous microbatch is still lazy"
            arr = fn(*args)
            pending.append(arr)
            return arr
        return checked
    monkeypatch.setattr(pipe.stage, "logits", watch(pipe.stage.logits))
    monkeypatch.setattr(be, "concatenate_rows", watch(be.concatenate_rows))
    prompt = (5, 6, 2, 0, 11)
    actual = pipe.forward(prompt, step_id=1, microbatch_size=2)
    expected, _ = oracle.sequence(prompt)
    assert not pending
    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=0)
    tree = TokenTree((-1, -1, 1), (3, 2, 7), len(prompt))
    def verify(proposal, mask):
        logits = pipe.forward(proposal.token_ids, proposal.position_ids, mask, step_id=2,
                              speculative=True, microbatch_size=2)
        result = logits + np.float32(.5)
        pending.append(result)
        return result
    _stage(net, tree, pipe.cache, verify)
    assert not pending and pipe.cache.staged_len == len(tree.token_ids)
