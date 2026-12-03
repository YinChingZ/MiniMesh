"""Checkpoint routers and shared expert execution over persistent rank transports."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from minimesh.engine.expert_placement import ExpertPlacementPlanner
from minimesh.engine.moe_ep import DistributedMoELayer
from minimesh.engine.safetensors_shard import LazyShardLoader, ShardPlan
from tests.safetensors_fixture import build_fixture
from tests.test_pack1_foundation import _local_pool


def _reference_experts(x, weights, cfg, layout, *, gate_shared, local_experts):
    prefix = "model.layers.1.mlp."
    logits = x.astype(np.float32) @ weights[prefix + "gate.weight"].T
    ids = np.argsort(-logits, axis=-1, kind="stable")[..., :cfg["num_experts_per_tok"]]
    distribution = np.exp(logits - logits.max(axis=-1, keepdims=True))
    distribution /= distribution.sum(axis=-1, keepdims=True)
    gates = np.take_along_axis(distribution, ids, -1)
    if cfg.get("norm_topk_prob"):
        gates /= gates.sum(axis=-1, keepdims=True)

    def ffn(vector, name, expert=None):
        def mat(proj):
            key = prefix + name + "." + proj
            weight = weights[key] if key in weights else weights[key + ".weight"]
            return weight if expert is None else weight[expert]
        if layout == "hf_fused" and expert is not None:
            gate, up = np.split(mat("gate_up_proj") @ vector, 2)
        else:
            gate, up = mat("gate_proj") @ vector, mat("up_proj") @ vector
        return mat("down_proj") @ ((gate / (1 + np.exp(-gate))) * up)

    combined = np.zeros_like(x, dtype=np.float32)
    for coord in np.ndindex(x.shape[:-1]):
        local = x[coord].astype(np.float32)
        for slot, expert in enumerate(ids[coord]):
            remote = expert not in local_experts
            sent = local.astype(np.float16).astype(np.float32) if remote else local
            if layout == "individual":
                out = ffn(sent, f"experts.{expert}")
            else:
                out = ffn(sent, "switch_mlp" if layout == "stacked" else "experts", expert)
            returned = out.astype(np.float16).astype(np.float32) if remote else out
            combined[coord] += gates[coord][slot] * returned
        if cfg.get("shared_expert_intermediate_size"):
            shared = ffn(local, "shared_expert")
            if gate_shared:
                gate = weights[prefix + "shared_expert_gate.weight"] @ local
                shared *= 1 / (1 + np.exp(-gate))
            combined[coord] += shared
    return combined.astype(x.dtype)


@pytest.mark.parametrize("family,layout,gate_shared", [
    ("qwen2_moe", "individual", True), ("qwen2_moe", "stacked", False),
    ("qwen3_moe", "hf_fused", False)])
def test_checkpoint_expert_parallel_router_and_shared_ffn(tmp_path, family, layout, gate_shared):
    cfg, weights = build_fixture(tmp_path, family=family, quantized=layout != "hf_fused", expert_layout=layout)
    # Make the shared sigmoid distinguishable from constant gating on every input.
    rng = np.random.default_rng(842)
    acts = [rng.standard_normal((r + 1, 2, cfg["hidden_size"])).astype(np.float32) for r in range(2)]
    counts = cfg["num_experts"]
    placement = ExpertPlacementPlanner(counts, 2, [counts // 2] * 2, 1).plan()
    with _local_pool(2) as pool, ThreadPoolExecutor(2) as workers:
        jobs = []
        for rank, net in enumerate(pool):
            shard = LazyShardLoader(tmp_path, backend=net.backend).load(
                ShardPlan(1, 2, expert_ids=placement.experts_for_rank(rank)))
            if not gate_shared:
                shard.tensors.pop("model.layers.1.mlp.shared_expert_gate.weight", None)
            layer = DistributedMoELayer.from_checkpoint(net, placement, shard, 1)
            assert set(layer.local_experts) == set(placement.experts_for_rank(rank))
            jobs.append(workers.submit(layer.forward_hidden, acts[rank], step_id=57))
        for rank, (x, job) in enumerate(zip(acts, jobs)):
            actual = job.result(10)
            expected = _reference_experts(x, weights, cfg, layout, gate_shared=gate_shared,
                                          local_experts=placement.experts_for_rank(rank))
            assert actual.shape == expected.shape and pool[rank].backend.dtype(actual) == expected.dtype.name
            # Matrix-vector and grouped matrix-matrix accumulation can round on opposite
            # sides of one FP16 return-wire ULP before the FP32 router-weighted sum.
            np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-6)
