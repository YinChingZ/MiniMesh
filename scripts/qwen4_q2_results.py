"""Compute Qwen4 gates and baseline metrics from archived rank output."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median, quantiles


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def compare(oracle, runs):
    import mlx.core as mx

    reference = jsonl(oracle / "trials.jsonl")
    output = {}
    for run in runs:
        rank0 = run / "mini01"
        actual = jsonl(rank0 / "trials.jsonl")
        comparisons = []
        for i, (expected, observed) in enumerate(zip(reference, actual, strict=True)):
            equal = sum(a == b for a, b in zip(expected["token_ids"], observed["token_ids"], strict=True))
            want = mx.load(str(oracle / f"logits_{i}.safetensors"))
            have = mx.load(str(rank0 / f"logits_{i}.safetensors"))
            comparisons.append({
                "trial": expected["name"], "matched": equal, "tokens": len(expected["token_ids"]),
                "max_abs_diff": {key: float(mx.max(mx.abs(want[key]-have[key])).item()) for key in ("first", "last")},
            })
        output[run.name] = comparisons
    return {"pass": bool(output) and all(x["matched"] == x["tokens"] for group in output.values() for x in group),
            "planes": output}


def tail_hit(run):
    rows = jsonl(run / "mini01/trials.jsonl")
    index = {x["name"]: x for x in rows}
    pairs = []
    for turn in range(1, 4):
        cold = index[f"turn{turn}_cold"]
        warm = index[f"turn{turn}_tail_hit"]
        tokens = len(cold["token_ids"])
        matched = sum(a == b for a, b in zip(cold["token_ids"], warm["token_ids"], strict=True))
        pairs.append({
            "turn": turn, "prefix_tokens": warm["reused_tokens"], "input_tokens": warm["prompt_tokens"],
            "prefix_fraction": warm["reused_tokens"] / warm["prompt_tokens"],
            "cold_ttft_seconds": cold["ttft_seconds"], "tail_hit_ttft_seconds": warm["ttft_seconds"],
            "speedup": cold["ttft_seconds"] / warm["ttft_seconds"],
            "tokens": tokens, "matched": matched,
            "cold_decode_tok_s": throughput(cold["decode_seconds"]),
            "tail_hit_decode_tok_s": throughput(warm["decode_seconds"]),
        })
    return {"pass": all(pair["matched"] == pair["tokens"] for pair in pairs), "turns": pairs}


def throughput(intervals):
    return len(intervals) / sum(intervals) if intervals else None


def percentiles(values):
    if not values:
        return None
    q = quantiles(values, n=100, method="inclusive") if len(values) > 1 else values * 99
    return {"n": len(values), "mean": mean(values), "median": median(values),
            "p50": median(values), "p95": q[94], "p99": q[98]}


def integrate(samples, origin_ns, end_ns):
    """Integrate complete sample intervals in rank-zero monotonic time."""
    watts = []
    freqs = []
    joules = 0.
    disk = 0.
    disk_sampled = False
    for (previous, _), (current, sample) in zip(samples, samples[1:]):
        seconds = max(0, min(end_ns, current) - max(origin_ns, previous)) / 1e9
        if seconds:
            watts.append(sample["gpu_power"])
            freqs.append(sample["gpu_freq_mhz"])
            joules += sample["gpu_power"] * seconds
            if sample.get("disk_read") is not None:
                disk += sample["disk_read"] * seconds
                disk_sampled = True
    return {"disk_read_bytes_integrated": disk if disk_sampled else None, "gpu_power_W": percentiles(watts), "gpu_frequency_MHz": percentiles(freqs),
            "total_gpu_J": joules if watts else None}


def interval_totals(events):
    """Measure compute and wire unions plus their intersection on a common clock."""
    ends = defaultdict(lambda: [0, 0])
    for event in events:
        kind = 0 if event["name"] == "compute" else 1
        ends[event["ts"]][kind] += 1
        ends[event["ts"] + event["dur"]][kind] -= 1
    clocks = [0, 0]
    comp = comm = overlap = 0.
    previous = min(ends, default=0)
    for now in sorted(ends):
        span = now - previous
        comp += span if clocks[0] else 0
        comm += span if clocks[1] else 0
        overlap += span if all(clocks) else 0
        for i, delta in enumerate(ends[now]):
            clocks[i] += delta
        previous = now
    union = comp + comm - overlap
    return {"compute_union_seconds": comp/1e6, "wire_union_seconds": comm/1e6,
            "overlap_seconds": overlap/1e6, "overlap_fraction_of_union": overlap/union if union else None}


def baseline(run):
    rank0 = run / "mini01"
    ranks = [run / f"mini{i:02}" for i in range(1, 8)]
    traces = [json.loads((rank / "transport_trace.json").read_text()) for rank in ranks]
    stages = [jsonl(rank / "steps.jsonl") for rank in ranks]
    memory = [jsonl(rank / "memory.jsonl") for rank in ranks]
    power = [
        [(item["monotonic_ns"] + int(trace["offset_us"]*1000), item["sample"])
         for item in jsonl(rank / "macmon.jsonl") if "sample" in item]
        for rank, trace in zip(ranks, traces, strict=True)
    ]
    output = []
    for row in jsonl(rank0 / "trials.jsonl"):
        wanted = {step for low, high in row["prefill_steps"] for step in range(low, high)}
        wire_args = {"PP_ACTIVATION", "PP_LOGITS"}
        prefill = [
            event for trace in traces for event in trace["events"]
            if event["args"].get("step") in wanted and (
                event["name"] == "compute" or event["name"] in {"net_send", "net_recv"}
                and event["args"].get("msg_type") in wire_args)
        ]
        start, end = row["start_monotonic_ns"], row["end_monotonic_ns"]
        details = {}
        for i, (trace, mem, watts) in enumerate(zip(traces, memory, power, strict=True)):
            offset = int(trace["offset_us"] * 1000)
            selected = [item for item in mem if start <= item.get("monotonic_ns", -10**21) + offset <= end]
            if not selected:
                selected = [min(mem, key=lambda x: abs(x["monotonic_ns"] + offset - start))]
            gpu = integrate(watts, start, end)
            file_backed = [x["file_backed_pages"] for x in selected if x.get("file_backed_pages") is not None]
            details[f"mini{i+1:02}"] = {
                "system_wired_peak_bytes": max(x["system_wired_bytes"] for x in selected),
                "mlx_peak_bytes": max(x["mlx_peak_bytes"] for x in selected),
                "swapin_delta_bytes": selected[-1]["swapin_bytes"]-selected[0]["swapin_bytes"],
                "swapout_delta_bytes": selected[-1]["swapout_bytes"]-selected[0]["swapout_bytes"],
                "pageins_delta": selected[-1]["pageins"]-selected[0]["pageins"],
                "file_backed_pages_min_max": [min(file_backed), max(file_backed)] if file_backed else None,
                **gpu,
            }
        edges = defaultdict(list)
        compute = defaultdict(list)
        for event in prefill:
            rank, elapsed = event["pid"], event["dur"] / 1e6
            if event["name"] == "compute":
                compute[str(rank)].append(elapsed)
            else:
                meta = event["args"]
                src, dst = ((rank, meta["peer"]) if event["name"] == "net_send" else (meta["peer"], rank))
                edges[f"{src}->{dst}:{event['name']}:{meta['msg_type']}"].append(elapsed)
        active = row["prompt_tokens"] - row["reused_tokens"]
        total_energy = [item["total_gpu_J"] for item in details.values()]
        pages = row.get("ple_page_residency_before")
        cache_phase = None
        if pages is not None:
            cache_phase = "cold" if not pages["resident_mapping_pages"] else "resident_pages_present"
        output.append({
            **row, "observed_initial_ple_cache": cache_phase,
            "prefill_tok_s_including_first_token": active / row["ttft_seconds"],
            "decode_tok_s": throughput(row["decode_seconds"]),
            "decode_instantaneous_tok_s": percentiles([1/x for x in row["decode_seconds"]]),
            "decode_latency_seconds": percentiles(row["decode_seconds"]),
            "prefill": {**interval_totals(prefill),
                        "compute_seconds_by_rank": {k: sum(v) for k, v in sorted(compute.items())},
                        "transfer_seconds_by_edge_event": {k: sum(v) for k, v in sorted(edges.items())}},
            "rank_memory_power": details,
            "all_nodes_gpu_J_per_generated_token": sum(total_energy)/len(row["token_ids"])
            if all(x is not None for x in total_energy) else None,
            "ple_mmap_prefill_lookup_seconds": percentiles(
                [x["elapsed_seconds"] for rank in stages for x in rank if x["task"] == "ple_mmap"
                 and x["step"] in wanted and x["lookups"]]),
        })
    return {"status": "measured", "trials": output,
            "clock_alignment": [{k: t[k] for k in ("rank", "offset_us", "min_rtt_us", "samples")} for t in traces]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    modes = parser.add_subparsers(dest="mode", required=True)
    parity = modes.add_parser("parity")
    parity.add_argument("oracle", type=Path)
    parity.add_argument("runs", nargs="+", type=Path)
    for name in ("tail_hit", "baseline"):
        sub = modes.add_parser(name)
        sub.add_argument("run", type=Path)
    args = parser.parse_args()
    if args.mode == "parity":
        result = compare(args.oracle, args.runs)
    else:
        result = (tail_hit if args.mode == "tail_hit" else baseline)(args.run)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    if result.get("pass") is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
