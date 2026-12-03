"""Independent capacity, resident-weight accounting and host-probe oracles."""

from dataclasses import replace

import pytest

from minimesh.core.memory_governor import (
    GovernorModel, MemoryGovernor, NodeProfile, UnsafeShardPlan, compute_safe_shard_plan, probe_local_memory,
)
from minimesh.engine.hybrid_pipeline import PipelineLayout
from minimesh.engine.paged_kv import PagedKVCache
from minimesh.engine.safetensors_shard import LazyShardLoader
from tests.safetensors_fixture import build_fixture


GIB = 1024**3
MIB = 1024**2


def _darwin(override_mb, name="mini01", pressure="1"):
    values = {"hw.memsize": str(16 * GIB), "iogpu.wired_limit_mb": str(override_mb),
              "vm.swapusage": "total = 3072.00M  used = 81.25M  free = 2990.75M  (encrypted)",
              "kern.memorystatus_vm_pressure_level": pressure}
    return probe_local_memory(system="Darwin", read_sysctl=values.__getitem__, hostname=name)


def test_governor_darwin_default_and_tuned_heterogeneous_assignment():
    default = _darwin(0)
    tuned = _darwin(13_107, "mini02")
    assert default.physical_bytes == tuned.physical_bytes == 16 * GIB
    assert default.effective_wired_limit == 16 * GIB * 2 // 3
    assert tuned.effective_wired_limit == 13_107 * MIB
    assert tuned.swap_used_bytes == 81 * MIB + MIB // 4 and tuned.pressure == "normal"
    assert NodeProfile.from_dict(default.as_dict()) == default
    profiles = [default, tuned, default, tuned, default]
    model = GovernorModel(layer_bytes=(GIB,) * 44, num_kv_heads=4, head_dim=64,
                          block_size=16, required_tokens=128, max_tree_nodes=0,
                          activation_scratch_bytes=64 * MIB)
    plan = compute_safe_shard_plan(profiles, model, "pp_adaptive")
    widths = [b - a for a, b in plan.layer_ranges]
    assert sum(widths) == 44 and widths[1] > widths[0] and widths[3] > widths[4]
    layout = PipelineLayout(len(profiles), layer_ranges=plan.layer_ranges)
    for r, p in enumerate(plan.ranks):
        assert layout.shard_plan(r, 44) == p.shard_plan
        assert p.total_bytes == p.weight_bytes + p.activation_scratch_bytes + p.kv_bytes
        assert p.total_bytes <= p.safe_bytes == profiles[r].effective_wired_limit * 85 // 100


def test_governor_refuses_mini02_oom_and_critical_pressure_before_allocation(monkeypatch):
    failures = []
    def allocated(*_args, **_kwargs):
        failures.append(True)
        raise AssertionError("planner attempted an allocation")
    monkeypatch.setattr(PagedKVCache, "__init__", allocated)
    model = GovernorModel(layer_bytes=(256 * MIB,) * 10, required_tokens=128,
                          head_bytes=64 * MIB, activation_scratch_bytes=8 * MIB)
    profiles = [_darwin(0, f"mini{r+1:02}") for r in range(5)]
    profiles[1] = replace(profiles[1], available_bytes=128 * MIB)
    with pytest.raises(UnsafeShardPlan, match=r"mini02.*Reduce context"):
        compute_safe_shard_plan(profiles, model, "pp_blocking")
    profiles[1] = _darwin(13_107, "mini02", pressure="4")
    with pytest.raises(UnsafeShardPlan, match="mini02.*critical"):
        compute_safe_shard_plan(profiles, model, "pp_adaptive")
    assert not failures


def test_linux_procfs_provider_and_cgroup_headroom():
    files = {"/proc/meminfo": "MemTotal: 16384000 kB\nMemAvailable: 11000000 kB\n"
                              "SwapTotal: 1024 kB\nSwapFree: 64 kB\n",
             "/sys/fs/cgroup/memory.max": str(4 * GIB), "/sys/fs/cgroup/memory.current": str(GIB)}
    p = probe_local_memory(system="Linux", read_file=files.__getitem__, hostname="sandbox")
    assert p.swap_used_bytes == 960 * 1024 and p.available_bytes == 3 * GIB
    assert p.safe_bytes == 3 * GIB * 85 // 100


def test_memory_governor_provider_and_checkpoint_scratch_floor(tmp_path):
    fake = NodeProfile(4 * GIB, 3 * GIB, hostname="injected")
    governor = MemoryGovernor(profile_provider=lambda: fake.as_dict())
    assert governor.probe() == fake
    build_fixture(tmp_path, family="qwen2", quantized=False)
    loader = LazyShardLoader(tmp_path)
    model = GovernorModel.from_checkpoint(loader, required_tokens=12)
    plan = governor.compute_safe_shard_plan([fake, fake], model, "pp_blocking")
    # An FP16 FFN input matrix requires an FP32 cast even with zero explicit scratch.
    ffn_cast = 4 * loader.config.intermediate_size * loader.config.hidden_size
    assert all(r.activation_scratch_bytes >= ffn_cast for r in plan.ranks)
    assert loader.payload_bytes_read == 0


@pytest.mark.parametrize("quantize", [True, False])
def test_exact_max_blocks_and_tuned_tp_with_separate_draft(quantize):
    model = GovernorModel(layer_bytes=(3000,) * 5, num_kv_heads=4, head_dim=8,
                          block_size=4, required_tokens=14, max_tree_nodes=6,
                          sink_tokens=3, quantize=quantize, tp_size=2,
                          activation_scratch_bytes=(93, 113, 123, 99, 100),
                          draft_weight_bytes=4000, draft_kv_bytes=321)
    profiles = [NodeProfile(900_000, n) for n in (80_000, 140_000, 150_000, 220_000, 210_000)]
    plan = compute_safe_shard_plan(profiles, model, "speculative")
    draft = plan.ranks[0]
    assert draft.shard_plan is None and draft.num_blocks == 0 and draft.weight_bytes == 4000
    assert draft.kv_bytes == 321 and draft.total_bytes == 4414
    layout = PipelineLayout(5, tp_size=2, draft=True, layer_ranges=plan.layer_ranges)
    for r in plan.ranks[1:]:
        s = layout.shard_plan(r.rank, len(model.layer_bytes))
        assert s == r.shard_plan and r.num_blocks == 4
        n = s.layer_stop - s.layer_start
        budget = r.safe_bytes - r.weight_bytes - r.activation_scratch_bytes
        kwargs = dict(max_bytes=budget, sink_tokens=3, max_tree_nodes=6, quantize=quantize)
        right_sized = PagedKVCache(n, r.num_blocks, 4, 2, 8, **kwargs)
        assert right_sized.allocated_bytes == r.kv_bytes
        maximum = PagedKVCache(n, r.max_blocks, 4, 2, 8, **kwargs)
        assert maximum.allocated_bytes <= budget
        with pytest.raises(MemoryError):
            PagedKVCache(n, r.max_blocks + 1, 4, 2, 8, **kwargs)


@pytest.mark.parametrize("mode", ("ep_uniform", "ep_shadow"))
def test_governed_ep_ownership_accounts_for_every_hot_copy(mode):
    profiles = [NodeProfile(1000, b) for b in (92, 64, 48)]
    model = GovernorModel.for_experts(12, 8, activation_scratch_bytes=2, shared_weight_bytes=4,
                                      top_h=2, routing_histogram={1: 90, 3: 40})
    plan = compute_safe_shard_plan(profiles, model, mode)
    for r in plan.ranks:
        assert r.num_blocks == 0 and r.kv_bytes == 0
        assert r.expert_ids == plan.placement.experts_for_rank(r.rank)
        assert r.weight_bytes == 4 + 8 * len(r.expert_ids)
        assert r.total_bytes <= r.safe_bytes
    copies = sum(len(p.expert_ids) for p in plan.ranks)
    if mode == "ep_shadow":
        assert copies > 12 and plan.placement.hot_experts == (1, 3)
    else:
        assert copies == 12


def test_checkpoint_governor_counts_actual_packed_tp_and_tied_head_before_pread(tmp_path, monkeypatch):
    build_fixture(tmp_path, family="qwen3", quantized=True, tied=True)
    loader = LazyShardLoader(tmp_path)
    profiles = [NodeProfile(8 * MIB, i * MIB) for i in (5, 4, 3, 6)]
    with monkeypatch.context() as patch:
        def fail_pread(*args):
            pytest.fail("governor touched weight payload")
        patch.setattr("os.pread", fail_pread)
        model = GovernorModel.from_checkpoint(loader, tp_size=2, required_tokens=20,
                                               activation_scratch_bytes=4096, max_tree_nodes=8)
        plan = compute_safe_shard_plan(profiles, model, "pp_adaptive")
    assert loader.payload_bytes_read == 0
    for r in plan.ranks:
        shard = loader.load(r.shard_plan)
        assert r.weight_bytes == sum(v.nbytes for v in shard.tensors.values())


def test_checkpoint_ep_counts_real_shared_router_and_stacked_quantized_weights(tmp_path):
    build_fixture(tmp_path, family="qwen3_moe", quantized=True, expert_layout="stacked", tied=True)
    loader = LazyShardLoader(tmp_path)
    model = GovernorModel.from_checkpoint(loader, required_tokens=8, routing_histogram={0: 2}, top_h=1)
    profiles = [NodeProfile(3 * MIB, 2 * MIB) for _ in range(3)]
    plan = compute_safe_shard_plan(profiles, model, "ep_shadow")
    assert loader.payload_bytes_read == 0
    for r in plan.ranks:
        shard = loader.load(r.shard_plan)
        assert r.weight_bytes == sum(v.nbytes for v in shard.tensors.values())
        assert 0 in r.expert_ids


def test_seven_rank_research_matrix_command(tmp_path):
    import json
    from pathlib import Path
    import subprocess
    import sys

    from minimesh.bench.report import CASES
    from minimesh.bench.synthetic import build_synthetic_checkpoint
    from tests.pack5_reference import assert_matrix_reference

    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, "bench/run_research_matrix.py", "--mode", "sim",
                             "--prompt-length", "514", "--microbatch-size", "512", "--output-root", str(tmp_path)],
                            cwd=root, capture_output=True, text=True, timeout=240)
    assert result.returncode == 0, result.stderr
    report = (tmp_path / "docs/BENCHMARK_REPORT.md").read_text()
    assert result.stdout.rstrip() == report.rstrip()
    results = {}
    summaries = {}
    for case in CASES:
        trace = tmp_path / f"traces/sim_pack5_{case}.json"
        assert trace.name in report
        data = json.loads(trace.read_bytes())
        clocks = data["otherData"]["clocks"]
        assert {c["rank"] for c in clocks if c["samples"] >= 1} == set(range(7))
        measurement = data["otherData"]["measurements"]
        assert measurement["world_size"] == 7 and measurement["case"] == case
        summaries[case] = measurement
        rows = measurement["ranks"]
        results[case] = [r["result"] for r in rows]
        assert [r["rank"] for r in rows] == list(range(7))
        assert {e["pid"] for e in data["traceEvents"] if e["ph"] == "X"} == set(range(7))
        for row in rows:
            for name in ("compute_pct", "comm_pct", "codec_pct", "bubble_pct"):
                assert row[name] is None or 0 <= row[name] <= 100.000001
            assert row["result"]["peak_rss_bytes"] > 0
            admitted = row["result"]["admission"]
            requested = sum(admitted[field] for field in ("weight_bytes", "activation_scratch_bytes", "kv_bytes"))
            assert requested == admitted["total_bytes"] <= admitted["safe_bytes"]
            assert 0 <= admitted["num_blocks"] <= admitted["max_blocks"]
            swap = row["result"]["peak_swap_bytes"]
            assert swap is None or swap >= 0
        if case.startswith("ep_"):
            assert measurement["moe_input_tps"] > 0 and measurement["ttft_ms"] is None
        else:
            assert measurement["ttft_ms"] > 0 and measurement["decode_tps"] > 0
    def modes(case):
        return {mode for r in summaries[case]["ranks"] for mode in r["pp_activation_frames"]}
    assert modes("pp_blocking") == {"FP16"}
    assert modes("pp_adaptive") == {"INT8", "FP16"}
    assert summaries["ep_shadow"]["wire_bytes"] < summaries["ep_uniform"]["wire_bytes"]
    assert results["pp_blocking"][0]["layer_ranges"] == results["pp_adaptive"][0]["layer_ranges"]
    assert results["ep_uniform"][0]["primary_by_expert"] == results["ep_shadow"][0]["primary_by_expert"]
    draft = results["speculative"][0]
    assert draft["prefetch_hits"] + draft["prefetch_misses"] > 0
    checkpoint = build_synthetic_checkpoint(tmp_path / "independent-checkpoint")
    assert_matrix_reference(results, checkpoint, summaries["speculative"]["options"])


def test_admission_digest_is_mount_independent_and_checks_model_configuration(tmp_path):
    import json
    from shutil import copytree
    from types import SimpleNamespace

    from minimesh.bench.workloads import prepare_workload
    from minimesh.core.backend import get_backend

    checkpoint = tmp_path / "first_mount"
    mirror = tmp_path / "second_mount"
    build_fixture(checkpoint, quantized=True)
    copytree(checkpoint, mirror)
    net = SimpleNamespace(world_size=2, backend=get_backend())
    profiles = [_darwin(0, "mini01"), _darwin(0, "mini02")]

    def signature(path):
        plan = prepare_workload(net, {"model_dir": path, "prompt_length": 4},
                                "pp_blocking", profiles)
        assert plan.loader.payload_bytes_read == 0
        return plan.signature

    expected = signature(checkpoint)
    assert len(expected) == 64 and signature(mirror) == expected
    config_path = mirror / "config.json"
    config = json.loads(config_path.read_text())
    config["rope_theta"] *= 2
    config_path.write_text(json.dumps(config))
    assert signature(mirror) != expected


def test_fixed_primary_owners_use_fresh_budgets_for_hot_copies():
    model = GovernorModel.for_experts(6, 10, routing_histogram={0: 10, 3: 9}, top_h=2)
    fixed = (0, 0, 0, 1, 1, 1)
    fresh = [NodeProfile(1000, 40, hostname="mini01"), NodeProfile(1000, 60, hostname="mini02")]
    plan = compute_safe_shard_plan(fresh, model, "ep_shadow", primary_by_expert=fixed)
    assert plan.placement.primaries == fixed
    assert plan.placement.owners[0] == (0, 1) and plan.placement.owners[3] == (1,)
    assert plan.placement.bytes_per_rank == (30, 40)
    weak = [replace(fresh[0], wired_limit_bytes=30), fresh[1]]
    assert compute_safe_shard_plan(weak, model, "ep_uniform").placement.primaries != fixed
    with pytest.raises(UnsafeShardPlan, match="rank 0.*need 30 B"):
        compute_safe_shard_plan(weak, model, "ep_shadow", primary_by_expert=fixed)
    for owners in ((0, 1), (0, 0, 0, 0, 0, 2)):
        with pytest.raises(ValueError):
            compute_safe_shard_plan(fresh, model, "ep_uniform", primary_by_expert=owners)


def test_fixed_layer_split_covers_model_and_checks_current_rank_capacity():
    model = GovernorModel(layer_bytes=(2000,) * 4, block_size=1, required_tokens=1, head_dim=2)
    profiles = [NodeProfile(100_000, 8_000), NodeProfile(100_000, 35_000)]
    forced = ((0, 3), (3, 4))
    assert compute_safe_shard_plan(profiles, model, "pp_adaptive").layer_ranges != forced
    p = compute_safe_shard_plan(profiles, model, "pp_adaptive", layer_ranges=forced)
    assert p.layer_ranges == forced and p.ranks[0].weight_bytes == 6_000
    weak = [replace(profiles[0], wired_limit_bytes=6000), profiles[1]]
    with pytest.raises(UnsafeShardPlan, match="rank 0.*Weights=6000"):
        compute_safe_shard_plan(weak, model, "pp_adaptive", layer_ranges=forced)
    for malformed in (((0, 2),), ((0, 1), (2, 4)), ((0, 2), (2, 2)), ((0, 1), (1, 3))):
        with pytest.raises(ValueError):
            compute_safe_shard_plan(profiles, model, "pp_adaptive", layer_ranges=malformed)
