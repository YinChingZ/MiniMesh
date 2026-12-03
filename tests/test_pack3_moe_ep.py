"""Seven-process expert parallelism with an independent token-by-token oracle."""

from collections import Counter
from functools import partial
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pytest

from minimesh.core.protocol import QuantMode
from minimesh.engine.moe_ep import DistributedMoELayer, ExpertPlacementPlanner
from minimesh.engine.shadow_routing import plan_shadow_routes
from minimesh.profiler.tracer import Tracer, export_trace
from minimesh.transport.local_sim import GIGE_1G, LocalSimTransport, local_listeners


EXPERTS, TOP_K, WIDTH = 64, 4, 128
HOT = (2, 13, 37, 54)
MODES = (QuantMode.FP16, QuantMode.INT8)
PHASES = {
    5100 + 2 * i + j: (placement, mode)
    for i, placement in enumerate(("uniform", "shadow")) for j, mode in enumerate(MODES)
}
TRACE_FILE = Path(__file__).resolve().parents[1] / "traces" / "sim_pack3_moe.json"


def _workload(rank, size):
    # One rank contributes no tokens but still owns and executes remote experts.
    rows = 0 if rank == size - 1 else 52 + 3 * rank
    rng = np.random.default_rng(104729 + rank)
    hidden = np.clip(rng.normal(size=(rows, WIDTH)), -3, 3).astype(np.float16)
    if rows:
        hidden[0] = 0
    # Precomputed top-4 router. The four hot experts have 40x the cold odds.
    scores = rng.gumbel(size=(rows, EXPERTS))
    scores[:, HOT] += np.log(40)
    ids = np.argsort(-scores, axis=-1, kind="stable")[:, :TOP_K].astype(np.int32)
    selected = np.take_along_axis(scores, ids, axis=1)
    gates = np.exp(selected - selected.max(axis=1, keepdims=True))
    return hidden, ids, (gates / gates.sum(axis=1, keepdims=True)).astype(np.float32)


def _expert_parameters(expert):
    rng = np.random.default_rng(16381 + expert)
    return (rng.uniform(-1, 1, WIDTH).astype(np.float32),
            rng.uniform(-0.4, 0.4, WIDTH).astype(np.float32),
            rng.uniform(-1, 1, WIDTH).astype(np.float32))


def _expert_batch(expert, parameters, rows):
    # Sparse ReLU FFN with expert-specific off-diagonal output connections.
    in_gain, bias, out_gain = parameters
    activation = np.maximum(np.asarray(rows).astype(np.float32) * in_gain + bias, 0)
    return np.roll(activation * out_gain, 1 + expert, axis=-1).astype(np.float16)


def _quantized_row(row):
    """Single token, independent of the engine's activation codec."""
    values = row.astype(np.float32)
    peak = np.max(np.abs(values))
    if peak == 0:
        return row.copy()
    scale = peak / np.float32(127)
    return (np.rint(values / scale).clip(-127, 127) * scale).astype(np.float16)


def _reference(hidden, ids, gates, mode, remote=None):
    # Evaluate exactly in token / original top-k slot order. No gather, dispatch,
    # transport, or expert batching is shared with the layer here. The remote
    # mask identifies which slots actually cross the wire twice.
    params = [_expert_parameters(i) for i in range(EXPERTS)]
    result = np.zeros(hidden.shape, np.float32)
    for token, row in enumerate(hidden):
        for slot in range(ids.shape[1]):
            lossy = mode == QuantMode.INT8 and remote[token, slot]
            x = _quantized_row(row) if lossy else row
            expert = ids[token, slot]
            w1, bias, w2 = params[expert]
            preactivation = np.add(bias, np.multiply(w1, x.astype(np.float32)))
            out = np.multiply(np.where(preactivation > 0, preactivation, 0), w2).astype(np.float16)
            out = out[(np.arange(WIDTH) - 1 - expert) % WIDTH]
            y = _quantized_row(out) if lossy else out
            result[token] += np.multiply(gates[token, slot], y.astype(np.float32))
    return result.astype(np.float16)


def _plans(inputs):
    size = len(inputs)
    counts = np.bincount(np.concatenate([ids.ravel() for _, ids, _ in inputs]), minlength=EXPERTS)
    # Account for the three physical FP32 parameter vectors in every local instance.
    expert_bytes = 3 * WIDTH * np.dtype(np.float32).itemsize
    capacity = (EXPERTS + size - 1) // size + len(HOT)
    planner = ExpertPlacementPlanner(EXPERTS, size, [capacity * expert_bytes] * size, expert_bytes)
    return {"uniform": planner.plan(), "shadow": planner.plan(counts, top_h=len(HOT))}, counts


def _route_oracle(placement, inputs):
    histograms = [Counter(ids.flat) for _, ids, _ in inputs]
    plan = plan_shadow_routes(placement, histograms)
    destinations = [np.asarray(plan.destinations_for(src, ids.flat), dtype=np.int32).reshape(ids.shape)
                    for src, (_, ids, _) in enumerate(inputs)]
    return plan, destinations


def _worker(rank, endpoints, listener, plans, data):
    tracer = Tracer(rank)
    outputs = {}
    calls = {}
    with LocalSimTransport(rank, endpoints, listener=listener, profile=GIGE_1G, tracer=tracer) as net:
        tracer.calibrate(net, samples=5)
        for step, (label, mode) in PHASES.items():
            plan = plans[label]
            batch_counts = Counter()

            def counted_expert(expert, parameters, rows):
                batch_counts[expert] += len(rows)
                return _expert_batch(expert, parameters, rows)

            experts = {e: partial(counted_expert, e, _expert_parameters(e))
                       for e, owners in enumerate(plan.owners) if rank in owners}
            layer = DistributedMoELayer(net, plan, experts)
            with tracer.span("compute", op="moe_forward", placement=label, mode=mode.name, step=step):
                value = layer.forward(*data, step_id=step, mode=mode, timeout=30)
            outputs[step] = np.asarray(value)
            calls[step] = dict(batch_counts)
    return rank, outputs, calls, tracer.snapshot()


@pytest.fixture(scope="module")
def cluster():
    size = 7
    inputs = [_workload(rank, size) for rank in range(size)]
    plans, counts = _plans(inputs)
    assert set(np.argsort(counts)[-len(HOT):]) == set(HOT)
    assert np.all(counts > 0)
    assert plans["uniform"].primaries == plans["shadow"].primaries
    ctx = mp.get_context("spawn")
    with (pytest.MonkeyPatch.context() as env, local_listeners(size) as listeners):
        env.setenv("OPENBLAS_NUM_THREADS", "1")
        env.setenv("OMP_NUM_THREADS", "1")
        endpoints = [s.getsockname() for s in listeners]
        with ctx.Pool(size) as workers:
            jobs = [workers.apply_async(_worker, (rank, endpoints, listener, plans, inputs[rank]))
                    for rank, listener in enumerate(listeners)]
            ranks = [job.get(timeout=90) for job in jobs]
    return inputs, plans, counts, ranks


@pytest.mark.parametrize("mode", MODES, ids=lambda mode: mode.name)
def test_sharded_experts_match_single_process(cluster, mode):
    inputs, plans, _, ranks = cluster
    baseline = [_reference(*d, QuantMode.FP16) for d in inputs]
    for step, (label, wire_mode) in PHASES.items():
        if wire_mode != mode:
            continue
        plan, destinations = _route_oracle(plans[label], inputs)
        expected = [_reference(*data, mode, destinations[src] != src) for src, data in enumerate(inputs)]
        # Audit the expert invocations, including the rank with no origin tokens.
        assignments = Counter((int(dst), int(e)) for (_, ids, _), dsts in zip(inputs, destinations)
                              for dst, e in zip(dsts.flat, ids.flat))
        measured_loads = tuple(sum(calls[step].values()) for _, _, calls, _ in ranks)
        assert measured_loads == plan.loads
        assert max(measured_loads) <= plan.effective_cap
        for rank, outputs, calls, _ in ranks:
            assert Counter(calls[step]) == Counter({e: n for (dst, e), n in assignments.items() if dst == rank})
            actual = outputs[step]
            assert actual.shape == inputs[rank][0].shape and actual.dtype == np.float16
            np.testing.assert_array_equal(actual, expected[rank])
            if actual.size:
                error = np.max(np.abs(actual.astype(np.float32) - baseline[rank].astype(np.float32)))
                # Rows are bounded by 3, |expert slope| <= 1, |output| <= 3.4.
                # Two symmetric INT8 roundings plus FP16 casts fit this budget.
                bound = 1e-5 if mode == QuantMode.FP16 else (3 + 3.4) / 254 + 0.01
                assert error <= bound


def _traffic(snapshots, step, label):
    sends = Counter()
    receives = Counter()
    rows = Counter()
    bytes_by_kind = Counter()
    for snapshot in snapshots:
        rank = snapshot["rank"]
        for event in snapshot["events"]:
            args = event["args"]
            if args.get("step") != step:
                continue
            args["placement"] = label
            if event["name"] not in ("net_send", "net_recv"):
                continue
            peer, kind, nbytes = args["peer"], args["msg_type"], args["bytes"]
            assert rank != peer and nbytes > 0
            if event["name"] == "net_send":
                sends[rank, peer, kind, nbytes] += 1
                bytes_by_kind[kind] += nbytes
                if kind in ("MOE_DISPATCH", "MOE_RETURN"):
                    count, width = args["shape"]
                    assert width == WIDTH
                    rows[kind] += count
            else:
                receives[peer, rank, kind, nbytes] += 1
    assert sends == receives
    assert rows["MOE_DISPATCH"] == rows["MOE_RETURN"]
    return {"framed_bytes": sum(bytes_by_kind.values()), "frames": sum(sends.values()),
            "cross_rank_routes": rows["MOE_DISPATCH"], "bytes_by_message_type": dict(bytes_by_kind)}


def test_shadow_traffic_and_perfetto_trace(cluster):
    inputs, plans, counts, ranks = cluster
    snapshots = [r[3] for r in ranks]
    total_routes = int(counts.sum())
    metrics = {}
    numerical = {}
    linear = [_reference(*data, QuantMode.FP16) for data in inputs]
    for step, (label, mode) in PHASES.items():
        traffic = _traffic(snapshots, step, label)
        plan, destinations = _route_oracle(plans[label], inputs)
        actual_loads = [sum(calls[step].values()) for _, _, calls, _ in ranks]
        assert traffic["cross_rank_routes"] == sum(int(np.count_nonzero(d != i))
                                                  for i, d in enumerate(destinations))
        assert actual_loads == list(plan.loads)
        traffic.update(executed_rows_by_rank=actual_loads, requested_cap=plan.cap,
                       minimum_feasible_cap=plan.minimum_feasible_cap,
                       effective_cap=plan.effective_cap, overflow_routes=plan.overflow_routes)
        traffic["step_id"] = step
        traffic["local_routes"] = total_routes - traffic["cross_rank_routes"]
        metrics.setdefault(mode.name, {})[label] = traffic
        reference = [_reference(*data, mode, destinations[src] != src) for src, data in enumerate(inputs)]

        def max_difference(reference_rows):
            return max(float(np.max(np.abs(outputs[step].astype(np.float32) - reference_rows[rank])))
                       for rank, outputs, _, _ in ranks if outputs[step].size)

        numerical.setdefault(mode.name, {})[label] = {"vs_codec_reference": max_difference(reference),
                                                       "vs_uncompressed": max_difference(linear)}
    for results in metrics.values():
        base, shadow = results["uniform"], results["shadow"]
        assert shadow["cross_rank_routes"] < base["cross_rank_routes"]
        saved = base["framed_bytes"] - shadow["framed_bytes"]
        assert saved > 0
        results["saved_bytes"] = saved
        results["reduction_pct"] = 100 * saved / base["framed_bytes"]
    measurement = {
        "profile": GIGE_1G._asdict(), "world_size": len(inputs), "num_experts": EXPERTS,
        "top_k": TOP_K, "hidden_width": WIDTH, "tokens_per_rank": [len(x[0]) for x in inputs],
        "expert_route_counts": counts.tolist(), "total_routes": total_routes,
        "primary_by_expert": list(plans["uniform"].primaries),
        "shadow_experts": list(plans["shadow"].hot_experts),
        "weight_bytes_per_rank": {name: list(plan.bytes_per_rank) for name, plan in plans.items()},
        "traffic": metrics, "max_absolute_error_by_placement": numerical,
        "max_absolute_error": {mode: {key: max(result[key] for result in placements.values())
                                      for key in ("vs_codec_reference", "vs_uncompressed")}
                               for mode, placements in numerical.items()},
    }
    export_trace(TRACE_FILE, snapshots, measurements=measurement)
    trace = json.loads(TRACE_FILE.read_bytes())
    assert trace["otherData"]["measurements"] == measurement
    assert {c["rank"] for c in trace["otherData"]["clocks"]} == set(range(len(ranks)))
    assert all(c["samples"] >= 3 for c in trace["otherData"]["clocks"])
    forwards = [e for e in trace["traceEvents"] if e.get("args", {}).get("op") == "moe_forward"]
    assert {(e["pid"], e["args"]["step"]) for e in forwards} == {
        (rank, step) for rank in range(len(ranks)) for step in PHASES
    }
