"""Seven spawned Metal workers on localhost TCP, with a full-duplex Gigabit NIC per rank."""

import argparse
import json
import multiprocessing as mp
from collections import defaultdict
from pathlib import Path
from statistics import median
import tempfile
import time

from minimesh.core.backend import get_backend
from minimesh.core.memory_governor import MemoryGovernor
from minimesh.engine.mlxlm_bridge import Qwen35MoEEPRunner
from minimesh.profiler.tracer import Tracer, export_trace
from minimesh.transport.local_sim import LocalSimTransport, local_listeners
from scripts.gate7_fixture import WORLD, input_ids


def compare(mx, got, oracle):
    if got.shape != oracle.shape or got.dtype != oracle.dtype or got.dtype != mx.bfloat16:
        raise ValueError("reference tensor shape or BF16 dtype mismatch")
    diff = mx.max(mx.abs(got.astype(mx.float32) - oracle.astype(mx.float32))).item()
    a, b = mx.argmax(got, axis=-1), mx.argmax(oracle, axis=-1)
    matches = mx.sum(a == b).item()
    return dict(max_abs_diff=diff, rows=a.size, top1_matches=matches)


def worker(rank, listener, endpoints, barrier, root, dest, pairs):
    import mlx.core as mx

    tracer = Tracer(rank)
    be = get_backend("mlx")
    if not mx.metal.is_available():
        raise RuntimeError("Metal unavailable")
    with LocalSimTransport(rank, endpoints, backend=be, tracer=tracer, listener=listener) as net:
        tracer.calibrate(net)
        runners = {
            mode: Qwen35MoEEPRunner(net, root / mode / f"rank_{rank}") for mode in ("uniform", "shadow")
        }
        mx.clear_cache()
        oracle = mx.load(str(root / "oracle.safetensors"))
        checks = {}
        for j, (mode, runner) in enumerate(runners.items()):
            cache = runner.make_cache()
            base = 100 + j * 16
            pre = runner.forward(input_ids(rank, 8), step_id=base, cache=cache)
            dec = runner.forward(input_ids(rank, 1, 8), step_id=base + 2, cache=cache)
            checks[mode] = dict(
                prefill=compare(mx, pre, oracle[f"prefill_{rank}"]),
                decode=compare(mx, dec, oracle[f"decode_{rank}"]),
            )
            emb = runner.model.language_model.model.embed_tokens(input_ids(rank, 8))
            for i, layer in enumerate(runner.layers):
                single = layer.forward_hidden(emb, step_id=base + 4 + i)
                checks[mode][f"moe_{i}"] = compare(mx, single, oracle[f"moe_{i}_{rank}"])
        parity_histograms = {m: r.activation_histograms() for m, r in runners.items()}
        base = 1000
        for depth in (1, 2):
            for rows in (1, 8, 32):
                for pair in range(-1, pairs):
                    order = ("uniform", "shadow") if pair % 2 == 0 else ("shadow", "uniform")
                    for mode in order:
                        runner = runners[mode]
                        cache = runner.make_cache()
                        # Both placements start with the same eight-token history.
                        p = runner.model.language_model.model.embed_tokens(input_ids(rank, 8))
                        h = runner.forward_layers(p, depth=depth, step_id=base, cache=cache)
                        mx.eval(h, *[c.state for c in cache[:depth]])
                        x = runner.model.language_model.model.embed_tokens(input_ids(rank, rows, 8))
                        mx.eval(x)
                        barrier.wait(timeout=90)
                        with tracer.span(
                            "compute",
                            op="gate7_trial",
                            step=base + 3,
                            depth=depth,
                            rows=rows,
                            pair=pair,
                            placement=mode,
                        ):
                            out = runner.forward_layers(x, depth=depth, step_id=base + 3, cache=cache)
                            mx.eval(out, *[c.state for c in cache[:depth]])
                        barrier.wait(timeout=90)
                        key = f"trial_{depth}_{rows}"
                        check = compare(mx, out, oracle[f"{key}_{rank}"])
                        total = checks[mode].setdefault(key, dict(max_abs_diff=0, rows=0, top1_matches=0))
                        total["rows"] += check["rows"]
                        total["top1_matches"] += check["top1_matches"]
                        total["max_abs_diff"] = max(total["max_abs_diff"], check["max_abs_diff"])
                        base += 8
        (dest / f"rank{rank}.json").write_text(
            json.dumps(
                dict(
                    rank=rank, snapshot=tracer.snapshot(), checks=checks, parity_histograms=parity_histograms
                )
            )
        )
        barrier.wait(timeout=60)


def summarize(records):
    snapshots = [r["snapshot"] for r in records]
    events = [e for s in snapshots for e in s["events"]]
    markers = {}
    sends_by_step = defaultdict(list)
    for event in events:
        args = event["args"]
        if event["name"] == "net_send":
            sends_by_step[args["step"]].append(event)
        if args.get("op") == "gate7_trial" and args["pair"] >= 0:
            key = (args["depth"], args["rows"], args["placement"], args["pair"], args["step"])
            markers.setdefault(key, []).append(event)
    groups = {}
    for (depth, rows, mode, pair, step), windows in markers.items():
        assert {e["pid"] for e in windows} == set(range(WORLD))
        us = max(e["ts"] + e["dur"] for e in windows) - min(e["ts"] for e in windows)
        sends = [e for layer_step in range(step, step + depth) for e in sends_by_step[layer_step]]
        edges = {
            (e["args"]["step"], e["pid"], e["args"]["peer"])
            for e in sends
            if e["args"]["msg_type"] == "MOE_DISPATCH"
        }
        payload = [e for e in sends if e["args"]["msg_type"] in ("MOE_DISPATCH", "MOE_RETURN")]
        assert all(e["args"]["mode"] == "BF16" and e["args"]["peer"] != e["pid"] for e in payload)
        groups.setdefault((depth, rows, mode), []).append(
            dict(
                pair=pair,
                input_tps=WORLD * rows * 1e6 / us,
                ms_per_layer=us / (1000 * depth),
                framed_bytes=sum(e["args"]["bytes"] for e in sends),
                data_frame_bytes=sum(e["args"]["bytes"] for e in payload),
                active_peers=len(edges) / (WORLD * depth),
            )
        )
    result = []
    for (depth, rows, mode), trials in groups.items():
        metrics = {k: median(t[k] for t in trials) for k in trials[0] if k != "pair"}
        result.append(dict(depth=depth, rows_per_rank=rows, placement=mode, **metrics, trials=trials))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fixture", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--pairs", type=int, default=21)
    args = p.parse_args()
    if args.pairs < 1 or args.output.exists() or args.trace.exists():
        p.error("use fresh output paths and at least one measured pair")
    need = sum(
        f.stat().st_size
        for m in ("uniform", "shadow")
        for f in (args.fixture / m).glob("rank_*/*.safetensors")
    )
    budget = MemoryGovernor().probe().safe_bytes
    if need + WORLD * 256 * 2**20 > budget:
        raise MemoryError(
            f"local fleet requires {need} packed bytes plus worker scratch, safe budget {budget}"
        )
    ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp, local_listeners(WORLD) as servers:
        endpoints = [s.getsockname() for s in servers]
        barrier = ctx.Barrier(WORLD)
        jobs = [
            ctx.Process(target=worker, args=(i, s, endpoints, barrier, args.fixture, Path(tmp), args.pairs))
            for i, s in enumerate(servers)
        ]
        try:
            for job in jobs:
                job.start()
            deadline = time.monotonic() + 600
            while any(job.is_alive() for job in jobs):
                failed = [job.exitcode for job in jobs if job.exitcode not in (0, None)]
                if failed or time.monotonic() > deadline:
                    raise RuntimeError(f"Metal rank group failed or timed out: {failed}")
                time.sleep(0.2)
            if any(job.exitcode for job in jobs):
                raise RuntimeError("Metal rank failed")
            records = [json.loads((Path(tmp) / f"rank{i}.json").read_text()) for i in range(WORLD)]
        finally:
            for job in jobs:
                if job.is_alive():
                    job.terminate()
            for job in jobs:
                if job.pid:
                    job.join()
    for r in records:
        assert r["parity_histograms"]["uniform"] == r["parity_histograms"]["shadow"]
    result = dict(
        admission=dict(weights_bytes=need, worker_scratch_bytes=WORLD * 256 * 2**20, safe_bytes=budget),
        calibration=json.loads((args.fixture / "calibration.json").read_text()),
        metrics=summarize(records),
        ranks=[{k: v for k, v in r.items() if k != "snapshot"} for r in records],
    )
    export_trace(
        args.trace,
        [r["snapshot"] for r in records],
        measurements=dict(
            world_size=WORLD,
            backend="mlx",
            mode="localhost-gigabit",
            pairs=args.pairs,
            rtt_ms=0.35,
            bandwidth_mbps=940,
        ),
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for r in records:
        for mode, checks in r["checks"].items():
            for name, c in checks.items():
                if c["max_abs_diff"] > 1e-2 or c["top1_matches"] != c["rows"]:
                    raise RuntimeError(f"rank {r['rank']} {mode} {name} {c}")


if __name__ == "__main__":
    main()
