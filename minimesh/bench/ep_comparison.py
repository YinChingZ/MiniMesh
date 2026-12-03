"""Run counterbalanced, repeated EP forwards on one persistent fleet per hidden width."""

import argparse
import gzip
import os
from collections import defaultdict
from pathlib import Path
from shutil import copyfileobj
from statistics import median, quantiles
from tempfile import TemporaryDirectory

from minimesh.bench import EP_CASES
from minimesh.bench.workloads import EP_EXPERTS
from minimesh.bench.report import ep_forward_metrics
from minimesh.profiler.tracer import export_trace
from minimesh.runtime.launcher import eligible_aliases, run_case
from minimesh.transport.base import MAX_WORLD_SIZE, validate_world


def summarize_pairs(records, options):
    records = sorted(records, key=lambda record: record["rank"])
    count = len(records)
    if [r["rank"] for r in records] != list(range(count)) or any(r["snapshot"]["samples"] < 1 for r in records):
        raise ValueError("paired comparison requires calibrated results from every rank")
    events_by_rank = [r["snapshot"]["events"] for r in records]
    head = records[0]["result"]
    bounds = defaultdict(dict)
    steps = {}
    for rank, events in enumerate(events_by_rank):
        for event in events:
            args = event["args"]
            if args.get("op") != "ep_trial":
                continue
            key = args["case"], args["trial"]
            if rank in bounds[key] or steps.setdefault(key, args["step"]) != args["step"]:
                raise ValueError("duplicate or inconsistent EP trial markers")
            bounds[key][rank] = event["ts"], event["ts"] + event["dur"]
    rows = count * options["moe_tokens_per_rank"]
    pairs = options["ep_pairs"]
    warmups = options["ep_warmups"]
    if set(bounds) != {(case, i) for i in range(-warmups, pairs) for case in EP_CASES}:
        raise ValueError("missing or unexpected EP trials")
    trials = {case: [] for case in EP_CASES}
    for (case, trial), windows in sorted(bounds.items()):
        if len(windows) != count:
            raise ValueError(f"missing rank at {case}, trial {trial}")
        start = min(lo for lo, _ in windows.values())
        stop = max(hi for _, hi in windows.values())
        step = steps[case, trial]
        forward = ep_forward_metrics(events_by_rank, step, head["route_plans"][case])
        if trial >= 0:
            trials[case].append({"trial": trial, "step": step, "duration_us": stop - start,
                                 "input_tps": rows * 1e6 / (stop - start),
                                 "pack5_input_tps": rows * 1e6 / max(hi - lo for lo, hi in windows.values()),
                                 "rank0_codec_pct": 100 * forward["rank0_codec_us"] / (stop - start),
                                 **forward})
    summary = {}
    for case, rows in trials.items():
        invariant = ("framed_bytes", "control_bytes", "bytes_by_type", "frames_by_type", "expert_rows_by_rank",
                     "remote_rows_by_source", "overflow_routes", "requested_cap", "effective_cap")
        fixed = {key: rows[0][key] for key in invariant}
        if any(row[key] != value for row in rows for key, value in fixed.items()):
            raise ValueError(f"EP traffic or work changed across repeated {case} forwards")
        summary[case] = {**fixed,
                         "median_input_tps": median(x["input_tps"] for x in rows),
                         "median_pack5_input_tps": median(x["pack5_input_tps"] for x in rows),
                         "median_duration_us": median(x["duration_us"] for x in rows),
                         "median_rank0_codec_us": median(x["rank0_codec_us"] for x in rows),
                         "median_rank0_codec_pct": median(x["rank0_codec_pct"] for x in rows)}
    ratios = [b["input_tps"] / a["input_tps"] for a, b in zip(*trials.values(), strict=True)]
    quartiles = quantiles(ratios, n=4, method="inclusive") if len(ratios) > 1 else ratios * 3
    return {"options": options, "world_size": count, "source_sha256": records[0]["source_sha256"],
            "run_id": records[0]["run_id"], "primary_by_expert": head["primary_by_expert"],
            "output_digests_by_rank": [r["result"]["output_digest"] for r in records],
            "warmup_pairs": warmups, "measured_pairs": pairs, "trials": trials, "summary": summary,
            "paired_speedup": median(ratios), "paired_speedup_iqr": [quartiles[0], quartiles[2]],
            "shadow_wins": sum(r > 1 for r in ratios)}


def _shadow_advantage(measurement):
    a, b = (measurement["summary"][case] for case in EP_CASES)
    return (measurement["paired_speedup_iqr"][0] > 1 and b["median_input_tps"] > a["median_input_tps"]
            and b["framed_bytes"] < a["framed_bytes"])


def _refine_width(measurements, grid):
    """Bisect the measured bracket on an explicit alignment grid."""
    if not grid:
        return None
    widths = sorted((m["options"]["moe_hidden_width"], _shadow_advantage(m)) for m in measurements)
    winning = next((i for i, (_, good) in enumerate(widths) if good), None)
    if winning is None or winning == 0:
        return None
    lo, hi = widths[winning - 1][0], widths[winning][0]
    return (lo // grid + hi // grid) // 2 * grid if hi - lo > grid else None


def render_report(measurements, links, mode):
    first = measurements[0]
    opts = first["options"]
    intermediate = opts.get("expert_intermediate_size")
    net = "localhost TCP, NumPy, 0.35 ms RTT and 940 Mbps per rank" if mode == "sim" else "fleet TCP and MLX"
    lines = [
        "# Expert-parallel hidden-width crossover" if intermediate else "# Expert-parallel preflight", "",
        f"{first['world_size']} ranks, {net}. Each rank routes {opts['moe_tokens_per_rank']} FP16 input tokens "
        f"to four of 64 experts. Three slots select hot experts. The fixture seed is {opts['seed']}.",
        "",
        f"Each width used {first['warmup_pairs']} warmup pairs followed by {first['measured_pairs']} measured "
        "pairs, alternating which placement ran first. Both placements used identical primary weights, "
        "replica values, input tensors, clocks and persistent sockets within each pair. Every rank "
        "checked its complete FP16 output digest on every forward.",
        "",
        ("Each measured forward exchanged its current demand and computed the routes. "
         if opts["ep_routing"] == "dynamic" else
         "Each measured forward used a pre-agreed deterministic demand histogram. Plan computation and demand "
         "exchange are outside this static-schedule experiment. ") +
        "Times cover the first rank entering through the last rank completing each forward, including "
        "backend evaluation. Process startup, warmup, inter-trial fences and output hashing are outside this "
        "window. Bytes count complete MiniMesh frames for one forward, including all routing and status control. "
        "Rank 0 codec time is the union of encoding and decoding spans, including RAW control. Its percentage uses "
        "the same fleet interval as the primary throughput column. The Pack 5 throughput column uses "
        "the slowest single-rank duration as its denominator.",
        "",
        "| Hidden width | Placement | Median input tok/s | Pack 5 input tok/s | Median forward ms | Framed bytes | Control bytes | "
        "Remote rows | Overflow rows | Rank 0 codec ms | Rank 0 codec % |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    if intermediate is not None:
        hits = [m for m in measurements if _shadow_advantage(m)]
        if hits:
            threshold = min(m["options"]["moe_hidden_width"] for m in hits)
            lower = [m["options"]["moe_hidden_width"] for m in measurements if m["options"]["moe_hidden_width"] < threshold]
            outcome = f"The smallest tested width meeting all three criteria was **{threshold}**."
            if lower:
                outcome += f" The adjacent lower tested width was {max(lower)}."
        else:
            outcome = "No tested width met all three criteria."
        lines[2:2] = [
            f"The FFN intermediate width stays at {intermediate}. Each expert applies dense FP32 "
            f"matrix multiplies with shapes [H, {intermediate}] and [{intermediate}, H]. The FP16 "
            "row size and per-token work both grow linearly with H. The earlier square-FFN experiment "
            "grew matrix work quadratically. [Square-FFN measurements](EP_PREFLIGHT.md)",
            "", "The crossover criterion requires fewer framed bytes, higher median throughput and a lower "
            "quartile above 1× for within-pair throughput ratios. " + outcome,
            "",
        ]
    for m in measurements:
        for case, data in m["summary"].items():
            lines.append(f"| {m['options']['moe_hidden_width']} | {case} | {data['median_input_tps']:,.1f} "
                         f"| {data['median_pack5_input_tps']:,.1f} | {data['median_duration_us']/1000:.3f} | {data['framed_bytes']:,} "
                         f"| {data['control_bytes']:,} | {sum(data['remote_rows_by_source']):,} "
                         f"| {data['overflow_routes']:,} | {data['median_rank0_codec_us']/1000:.3f} "
                         f"| {data['median_rank0_codec_pct']:.2f}% |")
    lines += ["", "## Paired results", ""]
    for m, link in zip(measurements, links, strict=True):
        width = m["options"]["moe_hidden_width"]
        a, b = [m["summary"][case] for case in EP_CASES]
        savings = a["framed_bytes"] - b["framed_bytes"]
        per_cent = 100 * savings / a["framed_bytes"] if a["framed_bytes"] else 0
        lines += [f"- Width {width} saved {savings:,} bytes ({per_cent:.2f}%). The median within-pair "
                  f"throughput ratio was {m['paired_speedup']:.3f}× (interquartile range "
                  f"{m['paired_speedup_iqr'][0]:.3f}–{m['paired_speedup_iqr'][1]:.3f}×). Shadows were faster in "
                  f"{m['shadow_wins']}/{m['measured_pairs']} pairs. Uniform executed "
                  f"{a['expert_rows_by_rank']} rows and shadows executed {b['expert_rows_by_rank']} rows, "
                  f"in rank order. The requested cap was {b['requested_cap']}, with feasible caps "
                  f"{a['effective_cap']} and {b['effective_cap']} respectively. [Perfetto trace]({link})"]
    command = (f"python -m minimesh.bench.ep_comparison --mode {mode} --world-size {first['world_size']} "
               f"--hidden-widths {' '.join(str(m['options']['moe_hidden_width']) for m in measurements)} "
               f"--tokens-per-rank {opts['moe_tokens_per_rank']} --pairs {first['measured_pairs']} "
               f"--warmups {first['warmup_pairs']} --seed {opts['seed']} --routing {opts['ep_routing']}")
    if intermediate is not None:
        command += f" --expert-intermediate-size {intermediate}"
    if mode == "sim":
        lines += ["", "These timings come from CPU simulation. M4 hardware throughput remains unmeasured."]
    lines += ["", "## Reproduction", "", "```bash", command, "```", ""]
    return "\n".join(lines)


def compare(*, widths, world_size, mode, output, options, fleet_config, refine_step=None):
    validate_world(world_size)
    if not widths or min(widths) < 1 or len(set(widths)) != len(widths):
        raise ValueError("provide distinct positive hidden widths")
    if min(options["ep_pairs"], options["ep_warmups"], options["moe_tokens_per_rank"]) < 1:
        raise ValueError("pairs, warmups and rows must be positive")
    output = Path(output)
    intermediate = options.get("expert_intermediate_size")
    if refine_step is not None and (refine_step < 1 or intermediate is None or any(w % refine_step for w in widths)):
        raise ValueError("crossover refinement needs a fixed intermediate size and grid-aligned hidden widths")
    if intermediate is not None and intermediate < 1:
        raise ValueError("expert intermediate size must be positive")
    report = output / "docs" / ("EP_PREFLIGHT.md" if intermediate is None else "EP_WIDTH_CROSSOVER.md")
    measurements, links = [], []
    primaries = {"primary_by_expert": [e % world_size for e in range(EP_EXPERTS)]} if mode == "sim" else {}
    trace_dir = output / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=trace_dir) as tmp:
        work = Path(tmp)
        pending = list(widths)
        while pending:
            width = pending.pop(0)
            run_options = {**options, **primaries, "moe_hidden_width": width}
            variant = "" if intermediate is None else f"_i{intermediate}"
            name = f"{mode}_pack55_ep_{options['ep_routing']}{variant}_h{width}.json"
            path = work / name
            records = run_case("ep_shadow", world_size, mode=mode, fleet_config=fleet_config,
                               options=run_options, trace_path=path)
            m = summarize_pairs(records, run_options)
            if measurements and measurements[0]["source_sha256"] != m["source_sha256"]:
                raise RuntimeError("MiniMesh source changed during the EP width sweep")
            export_trace(path, [r["snapshot"] for r in records], measurements=m)
            archive = path.with_suffix(".json.gz")
            with path.open("rb") as src, gzip.open(archive, "wb", compresslevel=5) as dst:
                copyfileobj(src, dst)
            path.unlink()
            primaries = {"primary_by_expert": m["primary_by_expert"]}
            measurements.append(m)
            links.append("../traces/" + archive.name)
            if not pending:
                midpoint = _refine_width(measurements, refine_step)
                if midpoint is not None:
                    pending.append(midpoint)
        ordered = sorted(zip(measurements, links), key=lambda pair: pair[0]["options"]["moe_hidden_width"])
        measurements, links = zip(*ordered)
        report.parent.mkdir(parents=True, exist_ok=True)
        (work / report.name).write_text(render_report(measurements, links, mode), encoding="utf-8")
        for link in links:
            archive = work / Path(link).name
            os.replace(archive, trace_dir / archive.name)
        os.replace(work / report.name, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("sim", "cluster"), default="sim")
    parser.add_argument("--world-size", type=int)
    parser.add_argument("--fleet-config", default="configs/cluster_detected.json")
    parser.add_argument("--hidden-widths", type=int, nargs="+", default=[32])
    parser.add_argument("--expert-intermediate-size", type=int,
                        help="hold the expert FFN intermediate width fixed across the hidden-width sweep")
    parser.add_argument("--refine-step", type=int,
                        help="bisect the bracket below the first qualifying width on this alignment grid")
    parser.add_argument("--tokens-per-rank", type=int, default=32)
    parser.add_argument("--pairs", type=int, default=11)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--routing", choices=("dynamic", "agreed"), default="dynamic")
    parser.add_argument("--output-root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    world_size = args.world_size
    if world_size is None:
        world_size = MAX_WORLD_SIZE if args.mode == "sim" else len(eligible_aliases(args.fleet_config))
    opts = {"moe_tokens_per_rank": args.tokens_per_rank, "ep_pairs": args.pairs,
            "ep_warmups": args.warmups, "seed": args.seed, "ep_routing": args.routing}
    if args.expert_intermediate_size is not None:
        opts["expert_intermediate_size"] = args.expert_intermediate_size
    path = compare(widths=args.hidden_widths, world_size=world_size, mode=args.mode,
                   output=args.output_root, options=opts, fleet_config=args.fleet_config, refine_step=args.refine_step)
    print(path.read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
