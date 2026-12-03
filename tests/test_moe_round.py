"""Small-rank edge cases for the same distributed forward used by the scale test."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import pytest

import minimesh.core.protocol as protocol
from minimesh.engine.moe_ep import DenseExpertFFN, DistributedMoELayer, ExpertPlacementPlanner
from tests.test_pack1_foundation import _local_pool


def test_dense_ffn_with_mixed_token_shapes_and_repeated_routes():
    up = np.array([[1, -2, .5], [-.5, 1, 1]], np.float32)
    down = np.array([[1, .5], [-1, 1], [.5, -2]], np.float32)
    hidden = [np.array([1, -1], np.float32), np.array([[[2, .5]], [[-1, 3]]], np.float32)]
    ids = [np.array([0, 0]), np.array([[[1, 0]], [[0, 1]]])]
    gates = [np.array([.25, .25]), np.array([[[.25, .75]], [[0., 1.]]])]
    plan = ExpertPlacementPlanner(2, 2, [48] * 2, 48).plan()
    with _local_pool(2) as pool, ThreadPoolExecutor(2) as workers:
        jobs = []
        for rank, net in enumerate(pool):
            expert = DenseExpertFFN(up, down * (rank + 1), backend=net.backend)
            assert expert.nbytes == 48
            layer = DistributedMoELayer(net, plan, {rank: expert})
            jobs.append(workers.submit(layer.forward, hidden[rank], ids[rank], gates[rank], step_id=0))
        for rank, job in enumerate(jobs):
            base = np.maximum(hidden[rank] @ up, 0) @ down
            expected = base * ((ids[rank] + 1) * gates[rank]).sum(axis=-1, keepdims=True)
            result = job.result(10)
            assert result.shape == hidden[rank].shape and pool[rank].backend.dtype(result) == "float32"
            np.testing.assert_array_equal(result, expected)


def test_expert_callbacks_can_reuse_output_scratch():
    plan = ExpertPlacementPlanner(4, 2, [8, 8], 4).plan()
    with _local_pool(2) as pool, ThreadPoolExecutor(2) as workers:
        jobs = []

        def fill(expert_id, scratch, rows):
            scratch[:len(rows)] = expert_id + 1
            return scratch[:len(rows)]

        for rank, net in enumerate(pool):
            scratch = np.empty((2, 3), np.float16)
            experts = {e: partial(fill, e, scratch) for e in plan.experts_for_rank(rank)}
            layer = DistributedMoELayer(net, plan, experts)
            jobs.append(workers.submit(layer.forward, np.ones((1, 3), np.float16),
                                       np.array([[3, 0, 2, 1]]), np.array([[.5, 0, .25, .25]]),
                                       step_id=0))
        for job in jobs:
            np.testing.assert_array_equal(job.result(10), np.full((1, 3), 3.25, np.float16))


def test_failed_ranks_signal_peers_and_allow_retry(monkeypatch):
    plan = ExpertPlacementPlanner(2, 2, [4, 4], 4).plan()
    rows = np.array([[1, 2], [3, 4]], np.float16)
    ids = np.array([[0], [1]])
    weights = np.ones_like(ids, dtype=np.float32)
    broken = True

    def expert(x):
        if broken:
            raise ArithmeticError("expert failed")
        return x

    with _local_pool(2) as pool, ThreadPoolExecutor(2) as workers:
        layers = [DistributedMoELayer(net, plan, {i: (expert if i == 1 else lambda x: x)})
                  for i, net in enumerate(pool)]

        def submit(step, rank0_ids):
            return [workers.submit(layer.forward, rows, rank0_ids if i == 0 else ids,
                                   weights, step_id=step, timeout=5)
                    for i, layer in enumerate(layers)]

        bad_router, peer = submit(1, ids + 1)
        with pytest.raises(ValueError, match="expert IDs"):
            bad_router.result(10)
        with pytest.raises(ValueError, match="ranks"):
            peer.result(10)
        peer, bad_expert = submit(2, ids)
        with pytest.raises(ArithmeticError, match="expert failed"):
            bad_expert.result(10)
        with pytest.raises(RuntimeError, match="ranks"):
            peer.result(10)
        broken = False
        with monkeypatch.context() as env:
            env.setattr(protocol, "MAX_BYTES", 7)  # Each nonempty metadata group requires 8 bytes.
            for job in submit(3, ids):
                with pytest.raises(ValueError, match="size limit"):
                    job.result(10)
        for job in submit(4, ids):
            np.testing.assert_array_equal(job.result(10), rows)


def test_sparse_failures_reach_disconnected_rank_and_allow_retry():
    from minimesh.engine.shadow_routing import plan_shadow_routes

    size = 3
    placement = ExpertPlacementPlanner(size, size, [4] * size, 4).plan()
    # Source 0 sends to rank 1. Rank 2 has no activation edges to either.
    resident = [next(iter(placement.experts_for_rank(r))) for r in range(size)]
    ids = [np.array([[resident[1]]]), np.array([[resident[0]]]), np.array([[resident[2]]])]
    plan = plan_shadow_routes(placement, [{int(x.item()): 1} for x in ids])
    rows = np.array([[1.25, -.5]], np.float32)
    weights = np.ones((1, 1), np.float32)
    with _local_pool(size) as pool, ThreadPoolExecutor(size) as workers:
        def broken(x):
            raise ArithmeticError("sparse fault")

        layers = [DistributedMoELayer(net, placement, {resident[r]: lambda x: x})
                  for r, net in enumerate(pool)]

        def submit(step, ids):
            return [workers.submit(layer.forward, rows, ids[r], weights, step_id=step,
                                   routing_plan=plan, timeout=3) for r, layer in enumerate(layers)]

        stale = [np.array([[resident[0]]]), *ids[1:]]
        for r, future in enumerate(submit(20, stale)):
            with pytest.raises(ValueError, match="routing plan" if r == 0 else "ranks"):
                future.result(5)

        layers[1].local_experts[resident[1]] = broken
        for r, future in enumerate(submit(21, ids)):
            with pytest.raises(ArithmeticError if r == 1 else RuntimeError,
                               match="sparse fault" if r == 1 else "ranks"):
                future.result(5)

        layers[1].local_experts[resident[1]] = lambda x: x
        for future in submit(22, ids):
            np.testing.assert_array_equal(future.result(5), rows)


def test_mismatched_live_load_ratio_fails_collectively():
    placement = ExpertPlacementPlanner(1, 2, [4] * 2, 4).plan()
    rows, ids, weights = np.ones((1, 2), np.float16), np.array([[0]]), np.ones((1, 1))
    with _local_pool(2) as pool, ThreadPoolExecutor(2) as workers:
        layers = [DistributedMoELayer(net, placement, {e: lambda x: x for e in placement.experts_for_rank(r)})
                  for r, net in enumerate(pool)]
        for step, ratios in enumerate([(1.1, 1.15), (True, 1.0)]):
            jobs = [workers.submit(layer.forward, rows, ids, weights, step_id=step,
                                   max_local_load_ratio=ratio, timeout=3)
                    for layer, ratio in zip(layers, ratios, strict=True)]
            for job in jobs:
                with pytest.raises(ValueError, match="ranks|ratio"):
                    job.result(5)


@pytest.mark.parametrize("expert_count, ids", [(64, [0, 17]), (64, list(range(64))),
                                                 (300, [270, 272]), (2, [1] * 280), (300, [])])
def test_demand_encoding_keeps_full_expert_ids_and_counts(expert_count, ids):
    from collections import Counter
    from minimesh.engine.moe_ep import _decode_counts, _encode_counts
    from collections.abc import Mapping

    packet = _encode_counts(ids, expert_count)
    counts = _decode_counts(packet, expert_count)
    decoded = counts if isinstance(counts, Mapping) else {i: n for i, n in enumerate(counts) if n}
    assert decoded == Counter(ids)
