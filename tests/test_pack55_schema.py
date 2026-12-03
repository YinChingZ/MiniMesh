"""Header-only checkpoint admission and logical-name/shape oracles for text decoders."""

import json
import os

import numpy as np
import pytest

from minimesh.engine.safetensors_shard import LazyShardLoader, ShardPlan, physical_tensor_manifest
from tests.safetensors_fixture import build_fixture, read_full_checkpoint, write_safetensors_file


def _write(directory, config, tensors):
    directory.mkdir()
    items = list(tensors.items())
    mapping = {}
    for shard in range(2):
        name = f"part-{shard}.safetensors"
        subset = items[shard::2]
        write_safetensors_file(directory / name, subset)
        mapping.update({key: name for key, _ in subset})
    (directory / "config.json").write_text(json.dumps(config))
    (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))


def _rename(key, wrapper):
    if wrapper == "language_model.":
        return wrapper + key
    return wrapper + key.removeprefix("model.")


@pytest.mark.parametrize("family,wrapper", [
    ("qwen3_5_text", "model.language_model."),
    ("qwen3.6", "language_model."),
    ("qwen3_8", "model.language_model."),
])
def test_wrapped_affine_qwen_schema_and_exact_shard_values(tmp_path, family, wrapper):
    source = tmp_path / "base"
    config, _ = build_fixture(source, family="qwen3", quantized=True)
    physical, _ = read_full_checkpoint(source)
    canonical = LazyShardLoader(source).load(ShardPlan(1, 3, 1, 2))
    raw = {_rename(k, wrapper): value for k, value in physical.items()}
    raw["model.visual.blocks.0.attn.qkv.weight"] = np.zeros((32, 32), "<f2")
    # The outer prefix occurs in module-specific MLX overrides as well as tensor names.
    quant = {"bits": 8, "group_size": 32}
    quant.update({k.removesuffix(".scales"): {"bits": 4} for k in raw if k.endswith(".scales")})
    config.pop("quantization")
    config.pop("rope_theta")
    config.update(model_type=family, rope_parameters={"rope_theta": 7_500_000, "rope_type": "default"})
    dest = tmp_path / "export"
    _write(dest, {"model_type": "qwen_vl", "text_config": config, "vision_config": {},
                  "quantization": quant}, raw)
    loader = LazyShardLoader(dest)
    assert loader.config.rope_theta == 7_500_000 and loader.config.model_type == family
    audit = loader.audit_schema()
    audit.require_supported()
    assert audit.ignored == ("model.visual.blocks.0.attn.qkv.weight",)
    assert loader.payload_bytes_read == 0
    assert sorted(physical_tensor_manifest(dest), key=lambda r: r["name"]) == sorted(
        loader.tensor_manifest(), key=lambda r: r["name"])
    actual = loader.load(ShardPlan(1, 3, 1, 2))
    assert set(actual.tensors) == set(canonical.tensors)
    for key, arr in actual.tensors.items():
        assert arr.dtype == canonical.tensors[key].dtype
        np.testing.assert_array_equal(arr, canonical.tensors[key])
    assert actual.quantization("model.layers.1.self_attn.q_proj") == (32, 4)


@pytest.mark.parametrize("layout", ["individual", "stacked", "hf_fused"])
def test_newer_moe_alias_covers_router_and_optional_ungated_shared_expert(tmp_path, layout):
    source = tmp_path / "source"
    cfg, _ = build_fixture(source, family="qwen2_moe", expert_layout=layout, quantized=True)
    cfg["model_type"] = "qwen3_6_moe_text"
    raw, _ = read_full_checkpoint(source)
    raw = {k: v for k, v in raw.items() if ".shared_expert_gate." not in k}
    target = tmp_path / "export"
    _write(target, {"text_config": cfg}, raw)
    loader = LazyShardLoader(target)
    assert loader.audit_schema().supported
    shard = loader.load(ShardPlan(0, 2, expert_ids=(1, 3)))
    assert any(".shared_expert." in k for k in shard.tensors)
    assert not any(".shared_expert_gate." in k for k in shard.tensors)
    if layout == "individual":
        assert not any(".experts.0." in k for k in shard.tensors)
    else:
        prefix = "model.layers.1.mlp."
        key = prefix + ("experts.gate_up_proj" if layout == "hf_fused" else "switch_mlp.gate_proj.weight")
        np.testing.assert_array_equal(shard.tensors[key], raw[key][[1, 3]])


def test_audit_reports_physical_unknown_missing_gated_projection_and_missing_index_file(tmp_path, monkeypatch):
    source, target = tmp_path / "base", tmp_path / "export"
    cfg, _ = build_fixture(source, family="qwen3")
    raw, _ = read_full_checkpoint(source)
    missing = "model.layers.1.self_attn.k_norm.weight"
    del raw[missing]
    gate = "model.layers.2.self_attn.q_proj.weight"
    raw[gate] = np.concatenate([raw[gate]] * 2)
    raw["model.layers.1.mystery.weight"] = np.ones(16, "<f2")
    _write(target, cfg, raw)
    write_safetensors_file(target / "surprise.safetensors", [("unindexed", np.ones(32, "<f2"))])
    idx_path = target / "model.safetensors.index.json"
    index = json.loads(idx_path.read_text())
    index["weight_map"]["phantom"] = "missing-shard.safetensors"
    idx_path.write_text(json.dumps(index))
    loader = LazyShardLoader(target)
    with monkeypatch.context() as patch:
        patch.setattr(os, "pread", lambda *_: pytest.fail("schema validation read a weight payload"))
        audit = loader.audit_schema()
        assert not audit.supported
        assert {"model.layers.1.mystery.weight", "unindexed", "phantom"} <= set(audit.unknown)
        assert missing in audit.missing
        assert any(gate in reason and "shape" in reason for reason in audit.incompatible)
        assert any("missing-shard" in reason for reason in audit.incompatible)
        with pytest.raises(ValueError, match="unsupported checkpoint schema"):
            loader.load(ShardPlan(0, 1))
    assert loader.payload_bytes_read == 0


@pytest.mark.parametrize("changes,reason", [
    ({"layer_types": ["linear_attention", "full_attention"] * 2}, "linear_attention"),
    ({"linear_num_key_heads": 16}, "Gated DeltaNet"),
    ({"partial_rotary_factor": 0.25}, "partial rotary"),
    ({"rope_parameters": {"rope_type": "default", "mrope_section": [11, 11, 10]}}, "multiaxis"),
    ({"rope_scaling": {"type": "linear", "factor": -1}}, "rotary scaling"),
    ({"attn_output_gate": True}, "attn_output_gate"),
    ({"hidden_act": "relu"}, "activation"),
])
def test_architecture_features_are_rejected_before_payload_reads(tmp_path, changes, reason):
    cfg, _ = build_fixture(tmp_path, family="qwen3")
    cfg.update(model_type="qwen3_5", **changes)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    loader = LazyShardLoader(tmp_path)
    with pytest.raises(ValueError, match=reason):
        loader.load(ShardPlan(0, 1))
    assert loader.payload_bytes_read == 0


def test_mixed_dense_and_routed_layers_follow_sparse_schedule(tmp_path):
    cfg, _ = build_fixture(tmp_path / "moe", family="qwen3_moe", expert_layout="stacked")
    build_fixture(tmp_path / "dense", family="qwen3")
    mixed, _ = read_full_checkpoint(tmp_path / "moe")
    dense, _ = read_full_checkpoint(tmp_path / "dense")
    cfg["decoder_sparse_step"] = 2
    cfg["mlp_only_layers"] = [3]
    for layer in (0, 2, 3):
        prefix = f"model.layers.{layer}.mlp."
        mixed = {k: v for k, v in mixed.items() if not k.startswith(prefix)}
        mixed.update({k: v for k, v in dense.items() if k.startswith(prefix)})
    _write(tmp_path / "mixed", cfg, mixed)
    loader = LazyShardLoader(tmp_path / "mixed")
    assert [i for i in range(4) if loader.config.is_moe_layer(i)] == [1]
    loader.audit_schema().require_supported()
    assert loader.payload_bytes_read == 0
