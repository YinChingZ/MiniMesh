import json

import pytest

from minimesh.engine.safetensors_shard import LazyShardLoader, ShardPlan
from scripts.slice_moe_pipeline import slice_pipeline
from scripts.slice_moe_shadows import slice_shadows
from tests.safetensors_fixture import build_fixture
from tests.test_gate7_ep_shards import make_checkpoint


def test_stage_catalog_admits_global_plan_but_reads_only_its_own_payload(tmp_path):
    mx = pytest.importorskip("mlx.core")
    source, stages = tmp_path/"source", tmp_path/"stages"
    build_fixture(source, family="qwen3_moe", quantized=True, expert_layout="stacked")
    slice_pipeline(source, stages, [2, 2])
    full = LazyShardLoader(source, model_engine="mlx_lm")
    for rank in range(2):
        directory = stages/f"rank_{rank}"
        loader = LazyShardLoader(directory, model_engine="mlx_lm")
        loader.audit_schema().require_supported()
        assert loader.payload_bytes_read == 0
        plan = ShardPlan(2*rank, 2*rank+2)
        actual, oracle = loader.load(plan), full.load(plan)
        assert actual.tensors.keys() == oracle.tensors.keys()
        for key in actual.tensors:
            assert mx.array_equal(actual.tensors[key], oracle.tensors[key]).item()
        with pytest.raises(ValueError, match="resident"):
            loader.load(ShardPlan(0, 4))


def test_draft_rank_admits_same_catalog_without_any_target_weights(tmp_path):
    source, stages = tmp_path/"source", tmp_path/"stages"
    build_fixture(source, family="qwen3_moe", quantized=True, expert_layout="stacked")
    slice_pipeline(source, stages, [2, 2], draft_rank=True)
    draft = LazyShardLoader(stages/"rank_0", model_engine="mlx_lm")
    draft.audit_schema().require_supported()
    assert draft.catalog_only and not list((stages/"rank_0").glob("*.safetensors"))
    assert draft.payload_bytes_read == 0
    with pytest.raises(ValueError, match="catalog-only"):
        draft.load(ShardPlan(0, 2))
    for physical in (1, 2):
        target = LazyShardLoader(stages/f"rank_{physical}", model_engine="mlx_lm")
        assert target.checkpoint_metadata() == draft.checkpoint_metadata()
        assert target.stage_range == (2 * (physical - 1), 2 * physical)


def test_shadow_delta_bytes_follow_the_profile_order(tmp_path):
    mx = pytest.importorskip("mlx.core")
    from minimesh.engine.ep_shard import ep_directories, shadow_layout
    source, stages = tmp_path/"source", tmp_path/"shadows"
    make_checkpoint(source)
    histogram = tmp_path/"hist.json"
    histogram.write_text(json.dumps(dict(prefill=[list(range(256))])))
    slice_shadows(source, stages, 7, histogram)
    full = mx.load(str(source/"model.safetensors"))
    for rank in range(7):
        directory = stages/f"rank_{rank}"
        _, meta = ep_directories(directory)
        placements = shadow_layout(directory, meta, rank, 7, 1, 256)
        ids = meta["hot"][0][rank]
        assert ids == [e for e in reversed(range(256)) if e % 7 != rank][:8]
        assert all(rank in placements[0].owners[e] for e in ids)
        for name, local in mx.load(str(directory/"shadow.safetensors")).items():
            assert mx.array_equal(local, full[name][mx.array(ids)]).item()


def test_trace_compaction_handles_early_demand_from_next_layer_group():
    from minimesh.profiler.tracer import Tracer
    tracer = Tracer(0)
    for step in (1000, 1039, 1040):
        with tracer.span("net_send", step=step, bytes=31, msg_type="MOE_DISPATCH"):
            pass
    counts = tracer.compact_forward(1000, 1040)
    assert counts["wire_bytes"] == 62 and counts["dispatch_edges"] == 2
    assert [e["args"]["step"] for e in tracer.snapshot()["events"]] == [1000, 1040]
