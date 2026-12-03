"""Measure and export calibrated pipeline trials from actual complete trace events."""

from bisect import bisect_right
from collections import Counter, defaultdict
from statistics import median

from minimesh.profiler.tracer import export_trace


def _interval(event):
    return event["ts"], event["ts"] + event["dur"]


def _union(intervals):
    """Return disjoint intervals, including when different threads traced nested work."""
    merged = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(end, merged[-1][1])
        else:
            merged.append((start, end))
    return merged


def _overlap(first, second):
    """Total intersection duration of two disjoint sorted interval lists."""
    i = j = 0
    total = 0.0
    while i < len(first) and j < len(second):
        a, b = first[i]
        c, d = second[j]
        total += max(0.0, min(b, d) - max(a, c))
        if b <= d:
            i += 1
        else:
            j += 1
    return total


def _label(snapshot, suite, trials):
    rank = snapshot["rank"]
    windows = sorted((e for e in snapshot["events"]
                      if e["args"].get("op") == "pack4_trial" and e["args"]["suite"] == suite),
                     key=lambda e: e["ts"])
    starts = [w["ts"] for w in windows]
    for i, w in enumerate(windows):
        if i and _interval(windows[i - 1])[1] > w["ts"]:
            raise ValueError("benchmark markers overlap on a single rank")
        key = w["args"]["case"], w["args"]["trial"]
        if rank in trials[key]:
            raise ValueError("duplicate trial marker on a rank")
        trials[key][rank] = (w, [])
    selected = []
    for event in snapshot["events"]:
        start, end = _interval(event)
        i = bisect_right(starts, start) - 1
        if i < 0 or start >= _interval(windows[i])[1]:
            i += 1
            if i == len(windows) or end <= starts[i]:
                continue
        args = windows[i]["args"]
        case, trial = args["case"], args["trial"]
        labeled = {**event, "args": {**event["args"], "suite": suite, "case": case, "trial": trial}}
        selected.append(labeled)
        trials[case, trial][rank][1].append(labeled)
    return {**snapshot, "events": selected}


def _measure(phases, targets, reference_rank):
    stage_us = wait_us = stage_overlap = arithmetic_overlap = 0.0
    controls = defaultdict(Counter)
    starts, ends = [], []
    draft_calls = []
    trace_requests, trace_replies = {}, {}
    for rank, (marker, events) in phases.items():
        bounds = _interval(marker)
        kind_intervals = defaultdict(list)
        if rank in targets:
            starts.append(bounds[0])
            ends.append(bounds[1])
        for event in events:
            args = event["args"]
            op, name, message = args.get("op"), event["name"], args.get("msg_type", "")
            start, end = _interval(event)
            clipped = max(bounds[0], start), min(bounds[1], end)
            if op == "pipeline_stage":
                kind_intervals["stage"].append(clipped)
            elif op in ("dense_attention", "dense_mlp"):
                kind_intervals["arithmetic"].append(clipped)
            if name == "bubble_wait":
                kind_intervals["wait"].append(clipped)
            if name == "net_send" and message == "PP_ACTIVATION":
                kind_intervals["activation_send"].append(clipped)
            if name == "net_send" and message.startswith("TREE_"):
                controls[args["step"]][message] += 1
            if rank == reference_rank:
                if op == "pack4_draft_step":
                    draft_calls.append({"ts": start, "duration_us": event["dur"],
                                        "step": args.get("step", args.get("step_id"))})
                if name == "net_send" and message == "TREE_PROPOSAL":
                    trace_requests[args["step"], args["peer"]] = start
                if name == "net_recv" and message == "TREE_DECISION":
                    trace_replies[args["step"], args["peer"]] = end
        if rank in targets:
            def intervals(kind):
                return _union(kind_intervals[kind])
            stage, waits, sends = intervals("stage"), intervals("wait"), intervals("activation_send")
            stage_us += sum(b - a for a, b in stage)
            wait_us += sum(b - a for a, b in waits)
            stage_overlap += _overlap(sends, stage)
            arithmetic_overlap += _overlap(sends, intervals("arithmetic"))

    if not set(targets).issubset(phases) or reference_rank not in phases:
        raise ValueError("missing benchmark marker on a required participant")
    makespan = max(ends) - min(starts)
    capacity = len(targets) * makespan
    if capacity <= 0:
        raise ValueError("empty benchmark interval")
    responses = [{"step": step, "verifier_rank": peer,
                  "duration_us": end - trace_requests[step, peer]}
                 for (step, peer), end in sorted(trace_replies.items()) if (step, peer) in trace_requests]
    # Count once per logical broadcast/reply exchange, regardless of fanout.
    prune_exchanges = {
        str(step): int("TREE_DECISION" in counts and "TREE_READY" in counts)
                   + int("TREE_COMMIT" in counts and "TREE_ACK" in counts)
        for step, counts in sorted(controls.items()) if "TREE_PROPOSAL" in counts and "TREE_DECISION" in counts
    }
    return {
        "end_to_end_us": phases[reference_rank][0]["dur"], "target_makespan_us": makespan,
        "target_capacity_rank_us": capacity, "target_stage_rank_us": stage_us,
        "bubble_ratio": 1.0 - stage_us / capacity, "wait_share": wait_us / capacity,
        "same_rank_send_stage_overlap_us": stage_overlap,
        "same_rank_send_compute_overlap_us": arithmetic_overlap,
        "draft_steps": sorted(draft_calls, key=lambda d: d["ts"]), "proposal_to_decision": responses,
        "tree_frames_per_step": {str(k): dict(v) for k, v in sorted(controls.items())},
        "standalone_prune_exchanges_per_step": prune_exchanges,
    }


def export_benchmarks(path, snapshots, *, suite, target_ranks, reference_rank, workload=None):
    """Return exactly the measurements embedded in the Perfetto JSON.

    Trial wrappers carry op=pack4_trial, suite, case and trial on each rank.
    Negative trial IDs mark warmups. Metrics use local rank intervals for
    socket/compute intersections and calibrated cross-rank time for makespan.
    """
    targets = tuple(target_ranks)
    trials = defaultdict(dict)
    selected = [_label(snapshot, suite, trials) for snapshot in snapshots]
    baseline, alternative = {"prefill": ("sequential", "overlapped"),
                             "prune": ("strict_2pc", "piggyback")}[suite]
    cases = {}
    for case in (baseline, alternative):
        runs = [{"trial": n, **_measure(phases, targets, reference_rank)}
                for (label, n), phases in sorted(trials.items()) if label == case and n >= 0]
        if not runs:
            raise ValueError(f"missing measured {suite} trials for {case}")
        summary = {"trials": runs}
        for metric in ("end_to_end_us", "bubble_ratio", "wait_share",
                       "same_rank_send_stage_overlap_us", "same_rank_send_compute_overlap_us"):
            summary["median_" + metric] = median(run[metric] for run in runs)
        for table, metric in (("draft_steps", "draft_step"), ("proposal_to_decision", "proposal_response")):
            samples = [e["duration_us"] for run in runs for e in run[table]]
            if samples:
                summary[f"median_{metric}_us"] = median(samples)
        cases[case] = summary
    base, alt = cases[baseline], cases[alternative]
    change = {"bubble_reduction_percentage_points": 100 * (base["median_bubble_ratio"]
                                                          - alt["median_bubble_ratio"])}
    for metric in ("end_to_end", "draft_step", "proposal_response"):
        key = f"median_{metric}_us"
        if key in base and key in alt and base[key] > 0:
            change[f"{metric}_reduction_pct"] = 100 * (base[key] - alt[key]) / base[key]
    measurements = {
        "suite": suite, "reference_rank": reference_rank, "target_ranks": list(targets),
        "workload": workload or {}, "baseline": baseline, "alternative": alternative,
        "cases": cases, "change": change, "definitions": {
            "end_to_end_us": "Local reference-rank wall duration of the entire marked trial.",
            "bubble_ratio": "One minus target pipeline-stage occupancy. Active time is the per-rank "
                            "union of stage spans, including TP communication inside stages. Capacity "
                            "is target count times the calibrated envelope of all target trial spans.",
            "wait_share": "Per-rank union of explicit bubble_wait spans divided by target capacity. "
                          "A TP wait inside an occupied stage contributes to this measure.",
            "same_rank_send_compute_overlap_us": "Sum of same-target-rank intersections between "
                                                 "PP_ACTIVATION socket sends and dense attention/MLP spans.",
            "same_rank_send_stage_overlap_us": "Same calculation with all pipeline-stage work.",
            "draft_steps": "Individual draft API durations inside each trial.",
            "proposal_to_decision": "Draft clock from proposal socket-send start to decision "
                                    "socket-receive end for the same peer and step.",
            "standalone_prune_exchanges_per_step": "Count observed DECISION/READY and COMMIT/ACK "
                                                   "logical exchange pairs per proposal step.",
            "change": "Signed improvement against baseline, using medians over measured samples. "
                      "Negative changes mean the alternative measured higher.",
        },
    }
    export_trace(path, selected, measurements=measurements)
    return measurements
