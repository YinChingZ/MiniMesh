"""Reduce calibrated rank events into a reproducible, machine-readable case summary."""

from collections import Counter, defaultdict
import math
from pathlib import Path

from minimesh.bench import DENSE_CASES

# Keep the historical five-case research matrix stable.
CASES = ("pp_blocking", "pp_adaptive", "speculative", "ep_uniform", "ep_shadow")

NAMES = {
    "pp_blocking": "PP blocking native wire",
    "pp_overlap_bf16": "PP lossless + overlap",
    "pp_adaptive_int8": "PP adaptive INT8 + overlap",
    "pp_adaptive": "PP adaptive + overlap",
    "speculative": "Tree + prefetch",
    "ep_uniform": "EP uniform",
    "ep_shadow": "EP hot shadows",
}


def _union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if start >= end:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _outside(intervals, blocked):
    """Subtract waits on the same thread before combining concurrent work."""
    j = 0
    for lo, hi in _union(intervals):
        while j < len(blocked) and blocked[j][1] <= lo:
            j += 1
        for k in range(j, len(blocked)):
            start, end = blocked[k]
            if start >= hi:
                break
            if lo < start:
                yield lo, start
            lo = max(lo, end)
        if lo < hi:
            yield lo, hi


def _duration(intervals):
    return sum(stop - start for start, stop in _union(intervals))


def _marker(events, case):
    markers = [e for e in events if e["args"].get("op") == "benchmark_request"
               and e["args"].get("case") == case and e["ph"] == "X"]
    if len(markers) != 1 or not math.isfinite(markers[0]["dur"]) or markers[0]["dur"] <= 0:
        raise ValueError(f"expected one completed measurement window for {case}")
    return markers[0]["ts"], markers[0]["ts"] + markers[0]["dur"]


def _rank_metrics(record, case, envelope_us):
    events = record["snapshot"]["events"]
    lo, hi = _marker(events, case)
    compute, waits = defaultdict(list), defaultdict(list)
    comm, codec, stage = [], [], []
    wire_bytes = 0
    activation_modes = defaultdict(int)
    for event in events:
        name, args = event["name"], event["args"]
        if event["ph"] != "X" or args.get("op") == "benchmark_request":
            continue
        start, stop = max(lo, event["ts"]), min(hi, event["ts"] + event["dur"])
        if stop <= start:
            continue
        interval = (start, stop)
        tid = event["tid"]
        if name == "compute":
            compute[tid].append(interval)
            if args.get("op") == "pipeline_stage":
                stage.append(interval)
        elif name == "bubble_wait":
            waits[tid].append(interval)
        elif name in ("quantize", "dequantize"):
            codec.append(interval)
        elif name in ("net_send", "net_recv"):
            comm.append(interval)
            if name == "net_send":
                wire_bytes += args["bytes"]
                if args.get("msg_type") == "PP_ACTIVATION":
                    activation_modes[args["mode"]] += 1
    busy = [part for tid, spans in compute.items() for part in _outside(spans, _union(waits[tid]))]
    factor = 100 / envelope_us
    return {
        "rank": record["rank"], "alias": record["alias"], "result": record["result"],
        "compute_pct": factor * _duration(busy), "comm_pct": factor * _duration(comm),
        "codec_pct": factor * _duration(codec),
        "bubble_pct": 100 - factor * _duration(stage) if stage else None,
        "wire_bytes": wire_bytes, "pp_activation_frames": dict(activation_modes),
    }


def ep_forward_metrics(events_by_rank, step, plan):
    """Audit one forward by its protocol step, including all control and payload frames."""
    sent_bytes, sent_frames = Counter(), Counter()
    loads = [0] * len(events_by_rank)
    remote = [0] * len(events_by_rank)
    returned = [0] * len(events_by_rank)
    codec = []
    for rank, events in enumerate(events_by_rank):
        for event in events:
            args = event["args"]
            if event.get("ph") != "X" or args.get("step") != step:
                continue
            kind = args.get("msg_type", "")
            if event["name"] == "net_send" and kind.startswith("MOE_"):
                sent_bytes[kind] += args["bytes"]
                sent_frames[kind] += 1
                if kind == "MOE_DISPATCH":
                    remote[rank] += args["shape"][0]
                elif kind == "MOE_RETURN":
                    returned[args["peer"]] += args["shape"][0]
            elif args.get("op") == "moe_expert":
                loads[rank] += args["rows"]
            elif rank == 0 and event["name"] in ("quantize", "dequantize") and kind.startswith("MOE_"):
                codec.append((event["ts"], event["ts"] + event["dur"]))
    if loads != plan["loads"] or remote != plan["remote_routes_by_source"] or remote != returned:
        raise ValueError(f"traced MoE forward differs from plan at step {step}: "
                         f"executed {loads}, dispatched {remote}, returned {returned}, plan {plan}")
    return {"framed_bytes": sum(sent_bytes.values()), "bytes_by_type": dict(sent_bytes),
            "frames_by_type": dict(sent_frames), "expert_rows_by_rank": loads, "remote_rows_by_source": remote,
            "control_bytes": sum(n for kind, n in sent_bytes.items() if kind not in ("MOE_DISPATCH", "MOE_RETURN")),
            "rank0_codec_us": _duration(codec), "overflow_routes": plan["overflow_routes"],
            "requested_cap": plan["requested_cap"], "effective_cap": plan["effective_cap"]}


def summarize(case, records, options, world_size):
    records = sorted(records, key=lambda r: r["rank"])
    if [r["rank"] for r in records] != list(range(world_size)):
        raise ValueError(f"missing or duplicate rank results for {case}")
    bounds = []
    for r in records:
        snap = r["snapshot"]
        if snap["rank"] != r["rank"] or snap["samples"] <= 0:
            raise ValueError(f"missing clock calibration for rank {r['rank']}")
        bounds.append(_marker(snap["events"], case))
    envelope = max(end for _, end in bounds) - min(start for start, _ in bounds)
    ranks = [_rank_metrics(r, case, envelope) for r in records]
    head = ranks[0]["result"]
    ttft = decode = accepted = routed = None
    if case in DENSE_CASES:
        ttft = head["ttft_s"] * 1000
        count = head["generated_tokens"]
        if count != options["decode_tokens"] or len(head["generated_token_ids"]) != count:
            raise ValueError(f"{case} emitted an incomplete token sequence")
        if count > 1:
            decode = (count - 1) / head["decode_s"]
            if case == "speculative":
                accepted = head["accepted_tokens"] / head["decode_s"]
    else:
        routed = sum(r["result"]["routed_tokens"] for r in ranks) / max(
            r["result"]["elapsed_s"] for r in ranks)
    summary = {"case": case, "world_size": world_size, "options": options,
               "source_sha256": records[0]["source_sha256"], "run_id": records[0]["run_id"],
               "target_envelope_us": envelope, "ttft_ms": ttft, "decode_tps": decode,
               "accepted_tps": accepted, "moe_input_tps": routed,
               "wire_bytes": sum(r["wire_bytes"] for r in ranks), "ranks": ranks}
    if head["workload_kind"] == "moe_layer":
        summary["moe_forward"] = ep_forward_metrics([r["snapshot"]["events"] for r in records], 100,
                                                    head["route_plans"][case])
        summary["wire_bytes"] = summary["moe_forward"]["framed_bytes"]
    for metric in ("compute_pct", "comm_pct", "codec_pct", "bubble_pct"):
        values = [r[metric] for r in ranks if r[metric] is not None]
        summary[metric] = sum(values) / len(values) if values else None
    return summary


def _fmt(number, digits=2):
    return "—" if number is None else f"{number:,.{digits}f}"


def _mib(value):
    return _fmt(value / (1 << 20), 1) if value is not None else "—"


def render_report(summaries, *, mode, trace_links, options, world_size, generated_checkpoint):
    sim = mode == "sim"
    title = "Localhost simulation" if sim else "M4 cluster"
    network = "NumPy over localhost TCP with 0.35 ms RTT and a 940 Mbps cap" if sim else "MLX over persistent fleet TCP connections"
    source = "generated Qwen2 checkpoint" if generated_checkpoint else "local checkpoint"
    model = summaries[0]["ranks"][0]["result"]["model_config"]
    lines = [
        "# MiniMesh Pack 5 benchmark", "",
        f"{title}, {world_size} ranks. Each case ran once with seed {options['seed']} using {network}.",
        f"The dense cases shared a {options['prompt_length']}-token prompt, a {options['decode_tokens']}-token output budget "
        f"and a {options['microbatch_size']}-token prefill microbatch. Timing excludes process startup, checkpoint loading and clock calibration.",
        f"The {source} has {model['num_hidden_layers']} layers and hidden width {model['hidden_size']}. "
        "The tree uses a context bigram draft and greedy target verification. Both EP cases use the same synthetic 64-expert Top-4 layer.",
        "The paired PP runs share layer boundaries. The paired EP runs share primary expert owners.",
        "", "| Case | TTFT ms | Decode tok/s | Accepted draft tok/s | MoE input tok/s | Compute % | Comm % | Codec % | Pipeline bubble % | Wire KiB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        fields = [s[k] for k in ("ttft_ms", "decode_tps", "accepted_tps", "moe_input_tps",
                                  "compute_pct", "comm_pct", "codec_pct", "bubble_pct")]
        lines.append("| " + " | ".join([NAMES[s["case"]], *map(_fmt, fields), _fmt(s["wire_bytes"] / 1024)]) + " |")
    spec = next(s for s in summaries if s["case"] == "speculative")["ranks"][0]["result"]
    lines += ["", f"The verifier accepted {spec['accepted_tokens']} of {spec['drafted_tokens']} proposed nodes across "
              f"{spec['verification_rounds']} rounds."]
    if "prefetch_hits" in spec and "prefetch_misses" in spec:
        lines.append(f"The draft worker recorded {spec['prefetch_hits']} prefetch hits and {spec['prefetch_misses']} misses. "
                     f"{spec['prefetch_ready_hits']} prefetched trees were ready when the verified prefix arrived.")
    sequences = [s["ranks"][0]["result"]["generated_token_ids"] for s in summaries[:3]]
    if all(seq == sequences[0] for seq in sequences[1:]):
        lines.append(f"All three dense cases emitted the same {len(sequences[0])} token IDs.")
    else:
        lines.append("The dense cases produced different token sequences. Each trace includes its emitted IDs.")
    uniform, shadow = summaries[-2:]
    saved = uniform["wire_bytes"] - shadow["wire_bytes"]
    if uniform["wire_bytes"]:
        lines.append(f"Hot-expert replication saved {saved:,} framed bytes ({100 * saved / uniform['wire_bytes']:.2f}%).")
    for measurement in (uniform, shadow):
        forward = measurement["moe_forward"]
        lines.append(f"{NAMES[measurement['case']]} executed {forward['expert_rows_by_rank']} expert rows "
                     f"in rank order, moved {forward['overflow_routes']} overflow assignments, and sent "
                     f"{forward['control_bytes']:,} control bytes. Rank 0 spent {forward['rank0_codec_us']:.0f} µs "
                     "in codec spans.")
    lines += ["", "Rank 0 measures TTFT through the first emitted token. Decode throughput counts subsequent output tokens. "
              "Accepted draft throughput counts verified draft tokens over the same decode interval. "
              "The MoE cases run one routed layer and report input tokens divided by the slowest rank’s forward time.",
              "", "## Rank measurements", ""]
    metal = any(r["result"].get("peak_metal_allocator_bytes") is not None for s in summaries for r in s["ranks"])
    lines += ["| Case | Rank | Compute % | Comm % | Codec % | Pipeline bubble % | Peak RSS MiB | Peak host swap MiB |"
              + (" Peak MLX MiB |" if metal else ""),
              "|---|---:|---:|---:|---:|---:|---:|---:|" + ("---:|" if metal else "")]
    for summary in summaries:
        for row in summary["ranks"]:
            result = row["result"]
            fields = [_fmt(row[k]) for k in ("compute_pct", "comm_pct", "codec_pct", "bubble_pct")]
            fields.extend((_mib(result["peak_rss_bytes"]), _mib(result["peak_swap_bytes"])))
            if metal:
                fields.append(_mib(result.get("peak_metal_allocator_bytes")))
            lines.append("| " + " | ".join([NAMES[summary["case"]], str(row["rank"]), *fields]) + " |")
    lines += ["", "Percentages use the calibrated request interval across ranks. Compute excludes traced waits on the same thread. "
              "Send/receive, codec and compute can overlap. Pipeline bubble is the fraction outside a target’s stage spans. "
              "The case row averages each share across participating ranks.",
              "", "RSS is each worker process’s lifetime high-water mark. Swap is the highest sampled host-wide usage. "
              + ("All simulated ranks share one host." if sim else "Each worker samples its own Mac."),
              "", "## Perfetto traces", ""]
    for case, link in zip(CASES, trace_links, strict=True):
        lines.append(f"- [{NAMES[case]}]({Path(link).as_posix()})")
    return "\n".join(lines) + "\n"
