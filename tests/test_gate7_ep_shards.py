import json

import numpy as np
import pytest

from minimesh.engine.ep_shard import placement_from_config, read_rank_manifest
from scripts.slice_moe_checkpoint import slice_checkpoint
from tests.safetensors_fixture import write_safetensors_file


def make_checkpoint(directory):
    directory.mkdir()
    rng = np.random.default_rng(27)
    tensors = {}
    for proj in ("gate", "up", "down"):
        prefix = f"language_model.model.layers.0.mlp.switch_mlp.{proj}_proj."
        tensors[prefix + "weight"] = rng.integers(0, 2**32, (256, 64, 8), dtype=np.uint32)
        for field, bits in (("scales", 0x3C80), ("biases", 0xBD80)):
            tensors[prefix + field] = np.full((256, 64, 1), bits, dtype=np.uint16)
    tensors["language_model.model.embed_tokens.weight"] = rng.integers(0, 65536, (840, 64), dtype=np.uint16)
    write_safetensors_file(directory / "model.safetensors", tensors.items())
    (directory / "model.safetensors.index.json").write_text(
        json.dumps(dict(weight_map=dict.fromkeys(tensors, "model.safetensors")))
    )
    (directory / "config.json").write_text(
        json.dumps(
            dict(
                model_type="qwen3_5_moe",
                quantization=dict(bits=4, group_size=64),
                text_config=dict(
                    num_experts=256, num_hidden_layers=1, hidden_size=64, moe_intermediate_size=64
                ),
            )
        )
    )


def test_stacked_primary_and_shadow_outputs_and_footprint(tmp_path):
    mx = pytest.importorskip("mlx.core")
    from mlx_lm.models.activations import swiglu

    source, output = tmp_path / "src", tmp_path / "ranks"
    make_checkpoint(source)
    owners = [[e % 7] + ([r for r in range(7) if r != e % 7] if e < 4 else []) for e in range(256)]
    plan = slice_checkpoint(source, output, 7, dict(owners=owners))
    full = mx.load(str(source / "model.safetensors"))

    def compute(weights, ids):
        x = mx.ones((len(ids), 1, 64), dtype=mx.bfloat16)

        def project(p, v):
            name = f"language_model.model.layers.0.mlp.switch_mlp.{p}_proj."
            return mx.gather_qmm(
                v,
                weights[name + "weight"],
                weights[name + "scales"],
                weights[name + "biases"],
                rhs_indices=mx.array(ids),
                bits=4,
                group_size=64,
            )

        return project("down", swiglu(project("gate", x), project("up", x)))

    expected = compute(full, list(range(256)))
    for rank in range(7):
        directory = output / f"rank_{rank}"
        local = mx.load(str(directory / "model.safetensors"))
        p = read_rank_manifest(directory, rank, 7, 256)
        ids = list(p.experts_for_rank(rank))
        assert p == plan
        for key in full:
            ref = full[key][mx.array(ids)] if ".switch_mlp." in key else full[key]
            assert mx.array_equal(local[key].view(mx.uint8), ref.view(mx.uint8)).item()
        assert mx.array_equal(compute(local, list(range(len(ids)))), expected[mx.array(ids)]).item()
        nbytes = lambda path: sum(f.stat().st_size for f in path.iterdir())
        saving = 1 - nbytes(directory) / nbytes(source)
        assert 0.75 <= saving <= 0.82
    with pytest.raises(FileExistsError):
        slice_checkpoint(source, output, 7)


def test_slicer_rejects_bad_index_without_publishing(tmp_path):
    source = tmp_path / "source"
    make_checkpoint(source)
    (source / "model.safetensors.index.json").write_text('{"weight_map":{}}')
    with pytest.raises(ValueError, match="index"):
        slice_checkpoint(source, tmp_path / "dest", 7)
    assert not (tmp_path / "dest").exists()


@pytest.mark.parametrize("config", [{"owners": [[0], [1], [0, 0]]}, {"primaries": [1, 0, 3]}])
def test_ep_placement_rejects_invalid_owners(config):
    with pytest.raises(ValueError):
        placement_from_config(2, 3, config)


def test_verified_receive_is_idempotent_and_rejects_wrong_rank(tmp_path):
    import hashlib
    from minimesh.runtime.ep_transfer import receive

    payload = b"rank-local"
    manifest = {
        "files": {"model.safetensors": {"size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}}
    }
    pending, final = tmp_path / "incoming", tmp_path / "production"
    assert receive(pending, final, manifest, "prepare") == "transfer"
    (pending / "model.safetensors").write_bytes(b"wrong")
    (pending / "ep_shard_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="checksum"):
        receive(pending, final, manifest, "publish")
    assert not final.exists()
    (pending / "model.safetensors").write_bytes(payload)
    assert receive(pending, final, manifest, "publish") == "verified"
    assert receive(pending, final, manifest, "prepare") == "verified"
    with pytest.raises(ValueError, match="different rank"):
        receive(pending, final, dict(manifest, rank=6), "prepare")


@pytest.mark.parametrize("tokens", [8, 32])
def test_local_gather_matches_native_source_kernel_after_redistribution(tokens):
    mx = pytest.importorskip("mlx.core")
    from mlx import nn
    from mlx_lm.models.switch_layers import SwitchGLU
    from minimesh.core.backend import get_backend

    mx.random.seed(77)
    experts, hidden, mid = 32, 512, 128
    full = SwitchGLU(hidden, mid, experts)
    local = SwitchGLU(hidden, mid, 4)
    for module in (full, local):
        module.set_dtype(mx.bfloat16)
        nn.quantize(module, group_size=64, bits=4)
    for name in ("gate_proj", "up_proj", "down_proj"):
        target, source = getattr(local, name), getattr(full, name)
        for field in ("weight", "scales", "biases"):
            setattr(target, field, getattr(source, field)[:4])
    x = mx.random.normal((tokens, hidden)).astype(mx.bfloat16)
    ids = mx.arange(tokens * 8).reshape(tokens, 8) % experts
    expected = full(x, ids).reshape(-1, hidden)
    # Vector source -> a large receiving batch. Matrix source -> one sparse edge.
    slots = [i for i in range(ids.size) if i % experts < 4]
    if tokens == 8:
        slots *= 12
    else:
        slots = slots[:3]
    rows = x[mx.array([s // 8 for s in slots])]
    got = get_backend("mlx").qwen_local_switch(
        local, rows, [s % experts for s in slots], sorted_qmm=ids.size >= 4 * experts
    )
    assert mx.array_equal(got, expected[mx.array(slots)]).item()
