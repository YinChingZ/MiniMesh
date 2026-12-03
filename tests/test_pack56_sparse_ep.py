"""Step-scoped sparse MoE exchanges on seven persistent TCP endpoints."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np

from minimesh.core.protocol import QuantMode
from minimesh.engine.moe_ep import DistributedMoELayer, ExpertPlacementPlanner
from minimesh.engine.shadow_routing import plan_shadow_routes
from minimesh.profiler.tracer import Tracer
from minimesh.transport.local_sim import GIGE_1G
from tests.test_pack1_foundation import _local_pool


def _expert(expert, x):
    return x * np.float32(1 + expert / 8) + np.float32(.03125 * expert)


def _round_row(x):
    peak = np.abs(x).max()
    scale = peak / np.float32(127) if peak else np.float32(1)
    return np.clip(np.rint(x / scale), -127, 127) * scale


def _reference(src, hidden, ids, gates, wire):
    out = np.zeros_like(hidden)
    for i, row in enumerate(hidden):
        for slot, expert in enumerate(ids[i]):
            remote = src != expert  # The fixture explicitly fixes primary expert e on rank e.
            x = _round_row(row) if remote and wire else row
            y = _expert(expert, x)
            if remote and wire:
                y = _round_row(y)
            out[i] += gates[i, slot] * y
    return out


def _assert_step_traffic(fleet, step, reservations, counts, width, agreed, star):
    events = [e for net in fleet for e in net.tracer.snapshot()["events"] if e["args"].get("step") == step]
    sends = [e for e in events if e["name"] == "net_send"]
    receives = [e for e in events if e["name"] == "net_recv"]
    charges = Counter((e["pid"], e["args"]["peer"], e["args"]["bytes"]) for e in sends)
    assert charges == reservations
    assert charges == Counter((e["args"]["peer"], e["pid"], e["args"]["bytes"]) for e in receives)

    remote = {(src, dst): int(n) for src, row in enumerate(counts)
              for dst, n in enumerate(row) if src != dst and n}
    expected = {("MOE_DISPATCH", s, d): n for (s, d), n in remote.items()}
    expected.update({("MOE_RETURN", d, s): n for (s, d), n in remote.items()})
    data = [e for e in sends if e["args"]["msg_type"] in ("MOE_DISPATCH", "MOE_RETURN")]
    actual_edges = [(e["args"]["msg_type"], e["pid"], e["args"]["peer"]) for e in data]
    assert Counter(actual_edges) == Counter(expected.keys())
    assert all(e["args"]["shape"] == (expected[key], width)
               for key, e in zip(actual_edges, data, strict=True))
    encodes = [(e["args"]["msg_type"], e["pid"]) for e in events
               if e["name"] == "quantize" and e["args"]["msg_type"] in ("MOE_DISPATCH", "MOE_RETURN")]
    decodes = [(e["args"]["msg_type"], e["args"]["peer"], e["pid"]) for e in events
               if e["name"] == "dequantize" and e["args"]["msg_type"] in ("MOE_DISPATCH", "MOE_RETURN")]
    assert Counter(encodes) == Counter((kind, s) for kind, s, _ in expected)
    assert Counter(decodes) == Counter(expected.keys())
    # Unknown demand requires discovery, and global failure reporting on mixed
    # plans needs a verdict. Both use a star, including ranks with zero origin rows.
    controls = Counter((e["args"]["msg_type"], e["pid"], e["args"]["peer"]) for e in sends
                       if e["args"]["msg_type"] not in ("MOE_DISPATCH", "MOE_RETURN"))
    kinds = ([] if agreed else ["MOE_ROUTES"]) + (["MOE_STATUS"] if remote or not agreed else [])
    assert controls == Counter((kind, s, d) for kind in kinds for s, d in star)
    world = len(fleet)
    pairs = {(s, d) for s, d, _ in charges}
    assert pairs == ({(s, d) for _, s, d in expected} | (star if kinds else set()))
    assert len(pairs) <= len(sends) < world * (world - 1)


def test_seven_rank_sparse_masks_follow_each_step_on_the_same_pool(monkeypatch):
    world = 7
    placement = ExpertPlacementPlanner(world, world, [4] * world, 4).plan(primary_by_expert=range(world))
    star = {(src, dst) for src in range(world) for dst in range(world) if src != dst and 0 in (src, dst)}
    # Empty origins, repeated slots, local rows, pairs appearing/disappearing, and a fully local round.
    skew = {1: [(4, 4)] * 17 + [(4, 1)], 2: [(2, 2)], 4: [(1, 1)], 6: [(5, 6)]}
    shifted = {3: [(2, 3)] * 7, 0: [(6, 0)], 5: [(5, 5)]}
    local = {r: [(r, r)] for r in range(0, world, 2)}
    cases = [(skew, False), (shifted, False), (local, False), ({}, False),
             (skew, True), (local, True), ({}, True), (shifted, True)]

    with _local_pool(world, GIGE_1G) as fleet, ThreadPoolExecutor(world) as pool:
        reservations = Counter()
        layers = []
        for r, net in enumerate(fleet):
            net.tracer = Tracer(r)
            reserve = net._reserve_send

            def charge(dst, nbytes, *, src=r, original=reserve):
                reservations[src, dst, nbytes] += 1
                return original(dst, nbytes)

            monkeypatch.setattr(net, "_reserve_send", charge)
            layers.append(DistributedMoELayer(net, placement, {r: partial(_expert, r)}))

        for step, (demands, agreed) in enumerate(cases, 7170):
            reservations.clear()
            ids = [np.array(demands.get(r, []), np.int32).reshape(-1, 2) for r in range(world)]
            hidden = [np.random.default_rng(step + r).uniform(-1, 1, (len(route), 5)).astype(np.float32)
                      for r, route in enumerate(ids)]
            gates = [np.tile(np.array([.25, .75], np.float32), (len(row), 1)) for row in ids]
            counts = [np.bincount(row.ravel(), minlength=world) for row in ids]
            plan = plan_shadow_routes(placement, counts)
            masks = bytes(sum(1 << dst for dst, n in enumerate(row) if n) for row in counts)
            assert plan.dispatch_masks == masks
            for rank in range(world):
                assert plan.peers_for(rank) == (tuple(np.flatnonzero(counts[rank])),
                                                tuple(r for r, row in enumerate(counts) if row[rank]))

            jobs = [pool.submit(layer.forward, hidden[r], ids[r], gates[r], step_id=step, timeout=4,
                                mode=QuantMode.INT8, routing_plan=plan if agreed else None)
                    for r, layer in enumerate(layers)]
            for rank, job in enumerate(jobs):
                actual = job.result(8)
                reference = _reference(rank, hidden[rank], ids[rank], gates[rank], wire=True)
                assert fleet[rank].backend.dtype(actual) == reference.dtype.name and actual.shape == reference.shape
                np.testing.assert_array_equal(actual, reference)
                uncompressed = _reference(rank, hidden[rank], ids[rank], gates[rank], wire=False)
                np.testing.assert_allclose(actual, uncompressed, atol=.015, rtol=0)

            _assert_step_traffic(fleet, step, reservations, counts, hidden[0].shape[1], agreed, star)
