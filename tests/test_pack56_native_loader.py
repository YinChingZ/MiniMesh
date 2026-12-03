"""Header-only gates and cache admission for the pinned mlx-lm delegate."""

import json
import os

import numpy as np
import pytest

from minimesh.core.memory_governor import GovernorModel, NodeProfile, compute_safe_shard_plan
from minimesh.engine.safetensors_shard import LazyShardLoader, ShardPlan
from scripts.inspect_checkpoint import inspect_checkpoint
from tests.safetensors_fixture import build_fixture, read_full_checkpoint, write_safetensors_file
from tests.test_pack5_6_bridge import _checkpoint


def test_hybrid_admission_prices_separate_layer_kinds_without_payloads(tmp_path, monkeypatch):
    _checkpoint(tmp_path)
    cfg = json.loads((tmp_path / "config.json").read_text())
    nodes, block, capacity = 6, 8, 24
    with monkeypatch.context() as patch:
        patch.setattr(os, "pread", lambda *_: pytest.fail("admission read native weights"))
        assert not LazyShardLoader(tmp_path).audit_schema().supported
        loader = LazyShardLoader(tmp_path, model_engine="mlx_lm")
        loader.audit_schema().require_supported()
        model = GovernorModel.from_checkpoint(loader, block_size=block, max_tree_nodes=nodes,
                                              required_tokens=capacity, max_forward_tokens=4)
        plan = compute_safe_shard_plan([NodeProfile(2**30)] * 3, model, "pp_blocking",
                                       layer_ranges=((0, 1), (1, 2), (2, 4)))
        assert loader.payload_bytes_read == 0
    dk, dv = cfg["linear_key_head_dim"], cfg["linear_value_head_dim"]
    hk, hv = cfg["linear_num_key_heads"], cfg["linear_num_value_heads"]
    conv = (cfg["linear_conv_kernel_dim"] - 1) * (2 * hk * dk + hv * dv)
    state = 4 * (conv + hv * dk * dv)
    replay = 4 * cfg["hidden_size"] * nodes
    # FP16 K and V, overlay rows, int64 block-ID and free-list storage.
    gqa = (capacity + nodes) * 4 * cfg["num_key_value_heads"] * cfg["head_dim"] + 16 * (capacity // block)
    expected = [4 * state + replay, gqa, 4 * state + replay + gqa]
    assert [r.kv_bytes for r in plan.ranks] == expected
    assert plan.ranks[0].max_blocks == plan.ranks[0].num_blocks == capacity // block
    assert model.native_cache_bytes(0, 1, 2000) == expected[0]
    assert all(r.total_bytes < r.safe_bytes for r in plan.ranks)
    report = inspect_checkpoint(tmp_path, world_size=3, model_engine="mlx_lm")
    assert report["fitting_plans"] == ["PP", "Speculative PP"]
    assert report["plans"]["TPxPP"]["status"] == "unavailable"
    assert report["plans"]["EP"]["status"] == "not_applicable"


def test_native_norm_shift_on_gqa_only_final_rank_uses_global_conv_headers(tmp_path):
    _checkpoint(tmp_path)
    raw, locations = read_full_checkpoint(tmp_path)
    for path in {loc[0] for loc in locations.values()}:
        items = ((name, value.swapaxes(-2, -1) if name.endswith("conv1d.weight") else value)
                 for name, value in raw.items() if locations[name][0] == path)
        write_safetensors_file(path, items)
    config = json.loads((tmp_path / "config.json").read_text())
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3_5", "text_config": config}))
    loader = LazyShardLoader(tmp_path, model_engine="mlx_lm")
    shard = loader.load(ShardPlan(3, 4))
    assert shard.native_needs_norm_shift and shard.raw_config["text_config"] == config
    expected = {name for name in raw if name.startswith(("model.layers.3.", "lm_head.", "model.norm."))}
    assert set(shard.tensors) == expected and loader.payload_bytes_read == sum(raw[k].nbytes for k in expected)
    assert shard.native_activation_dtype == "float16"
    for name in expected:
        np.testing.assert_array_equal(shard.tensors[name], raw[name])


def test_native_q4_moe_includes_all_owned_experts_and_reserves_stack_join(tmp_path):
    build_fixture(tmp_path, family="qwen2_moe", quantized=True)
    loader = LazyShardLoader(tmp_path, model_engine="mlx_lm")
    model = GovernorModel.from_checkpoint(loader, required_tokens=8)
    for plan in (ShardPlan(0, 1, tp_size=2), ShardPlan(0, 1, expert_ids=(0,))):
        with pytest.raises(ValueError, match="whole native layers"):
            loader.load(plan)
    assert loader.payload_bytes_read == 0
    raw, _ = read_full_checkpoint(tmp_path)
    shard = loader.load(ShardPlan(1, 2))
    expected = {k for k in raw if k.startswith("model.layers.1.")}
    assert set(shard.tensors) == expected
    stacked = {k for k in expected if ".mlp.experts." in k}
    assert model.native_sanitizer_bytes[1] >= sum(raw[k].nbytes for k in stacked)
    assert shard.quantization("model.layers.1.mlp.experts.0.down_proj") == (32, 4)
    for key in expected:
        assert shard.backend.dtype(shard.tensors[key]) == raw[key].dtype.name
        np.testing.assert_array_equal(shard.tensors[key], raw[key])


def test_native_rejects_inconsistent_interval_and_missing_delta_state_before_load(tmp_path):
    _checkpoint(tmp_path)
    path = tmp_path / "config.json"
    cfg = json.loads(path.read_text())
    cfg["full_attention_interval"] = 4
    path.write_text(json.dumps(cfg))
    index_path = tmp_path / "model.safetensors.index.json"
    idx = json.loads(index_path.read_text())
    missing = "model.layers.0.linear_attn.dt_bias"
    idx["weight_map"].pop(missing)
    index_path.write_text(json.dumps(idx))
    loader = LazyShardLoader(tmp_path, model_engine="mlx_lm")
    audit = loader.audit_schema()
    assert not audit.supported and missing in audit.missing
    assert any("interval" in issue for issue in audit.incompatible)
    with pytest.raises(ValueError, match="unsupported checkpoint schema"):
        loader.load(ShardPlan(0, 1))
    assert loader.payload_bytes_read == 0
