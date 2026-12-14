"""Reduce Q4 rank logs and audit greedy parity against PP7."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from scripts.qwen4_q2_results import jsonl, percentiles


def parity(reference, run, *, logits=True):
    expected = jsonl(reference / "mini01/trials.jsonl")
    observed = jsonl(run / "mini01/trials.jsonl")
    results = []
    for number, (want, got) in enumerate(zip(expected, observed, strict=True)):
        pairs = list(zip(want["token_ids"], got["token_ids"], strict=True))
        bad = next((i for i, (a, b) in enumerate(pairs) if a != b), None)
        item = {
            "trial": want["name"], "tokens": len(pairs), "matched": sum(a == b for a, b in pairs),
            "first_divergence": None, "compared_logits_rows": 0, "max_abs_logit_delta": None,
        }
        if bad is not None:
            item["first_divergence"] = {
                "position_1_based": bad + 1, "pp7_id": pairs[bad][0], "mtp_id": pairs[bad][1],
            }
        if logits:
            import mlx.core as mx

            ref = mx.load(str(reference / "mini01" / f"logits_{number}.safetensors"))["all"][0]
            prefill = got["prefill_steps"][-1][-1] - 1
            segments = [(prefill, 1)] + [(row["verify_step"], len(row["delivered"]))
                                        for row in got["mtp_rounds"]]
            offset = 0
            maximum = 0.0
            for step, length in segments:
                trial = mx.load(str(run / "mini07" / f"verify_{step}.safetensors"))["all"][0, :length]
                compared = length if bad is None else min(length, bad + 1 - offset)
                maximum = max(maximum, mx.max(mx.abs(ref[offset:offset+compared] - trial[:compared])).item())
                if bad is not None and offset <= bad < offset + length:
                    row = trial[bad - offset]
                    ids = list(pairs[bad])
                    item["first_divergence"].update(
                        pp7_logits=ref[bad, ids].tolist(), mtp_logits=row[ids].tolist(),
                        max_abs_row_delta=mx.max(mx.abs(ref[bad] - row)).item(),
                    )
                offset += compared
                if bad is not None and offset > bad:
                    break
            item["compared_logits_rows"] = offset
            item["max_abs_logit_delta"] = maximum
        results.append(item)
    return results


def power_window(samples, start, end):
    energy = duration = weighted_freq = 0.0
    active_duration = active_freq = 0.0
    peak = count = 0
    for (previous, _), (stamp, sample) in zip(samples, samples[1:]):
        seconds = max(0, min(stamp, end) - max(previous, start)) / 1e9
        if seconds:
            energy += sample["gpu_power"] * seconds
            freq = sample["gpu_freq_mhz"]
            weighted_freq += freq * seconds
            active = seconds * sample.get("gpu_active_ratio", 0.0)
            active_freq += freq * active
            active_duration += active
            peak = max(peak, freq)
            duration += seconds
            count += 1
    return {
        "gpu_J": energy if duration else None, "gpu_W": energy / duration if duration else None,
        "gpu_frequency_mean_MHz": weighted_freq / duration if duration else None,
        "gpu_frequency_active_mean_MHz": active_freq / active_duration if active_duration else None,
        "gpu_frequency_peak_MHz": peak if duration else None,
        "sample_count": count, "coverage": duration / ((end - start) / 1e9),
    }


def measure(run):
    ranks = [run / f"mini{i:02}" for i in range(1, 8)]
    traces = [json.loads((rank / "transport_trace.json").read_text()) for rank in ranks]
    memory = [jsonl(rank / "memory.jsonl") for rank in ranks]
    power = [
        [(row["monotonic_ns"] + round(trace["offset_us"] * 1000), row["sample"])
         for row in jsonl(rank / "macmon.jsonl") if "sample" in row]
        for rank, trace in zip(ranks, traces, strict=True)
    ]
    ingress_steps = {(row["step"], row["task"]): row for row in jsonl(ranks[0] / "steps.jsonl")}
    tail_steps = {(row["step"], row["task"]): row for row in jsonl(ranks[-1] / "steps.jsonl")}
    local_ssr = [{e["step"]: e["seconds"] for e in jsonl(rank / "steps.jsonl")
                  if e["task"] == "fast_ssr"} for rank in ranks[:-1]]
    proposals = [
        {event["args"]["step"]: event for event in trace["events"]
         if event["name"] == kind and event["args"].get("msg_type") == "TREE_PROPOSAL"}
        for trace, kind in ((traces[0], "net_recv"), (traces[-1], "net_send"))
    ]
    trials = []
    for row in jsonl(ranks[0] / "trials.jsonl"):
        start, end = row["start_monotonic_ns"], row["end_monotonic_ns"]
        decode_start = row["decode_start_monotonic_ns"]
        generated = len(row["token_ids"])
        decode_s = sum(row["decode_seconds"])
        details = {}
        for rank, trace, mem, watts in zip(ranks, traces, memory, power, strict=True):
            offset = round(trace["offset_us"] * 1000)
            baseline = next((m for m in reversed(mem) if m["monotonic_ns"] + offset <= start), mem[0])
            selected = [m for m in mem if start <= m["monotonic_ns"] + offset <= end]
            selected = [baseline, *selected]
            details[rank.name] = {
                "peak_wired_MiB": max(m["system_wired_bytes"] for m in selected) / 2**20,
                "swapin_delta_bytes": selected[-1]["swapin_bytes"] - baseline["swapin_bytes"],
                "swapout_delta_bytes": selected[-1]["swapout_bytes"] - baseline["swapout_bytes"],
                "request": power_window(watts, start, end),
                "decode": power_window(watts, decode_start, end),
            }
        all_energy = [d["request"]["gpu_J"] for d in details.values()]
        decode_energy = [d["decode"]["gpu_J"] for d in details.values()]
        round_rows = []
        for step in row["mtp_rounds"]:
            proposal = step["proposal_step"]
            recv, send = (p[proposal] for p in proposals)
            verify = step["verify_step"]
            ple = ingress_steps.get((verify, "ple_mmap"), {})
            fast = step["commit_step"] is None
            if fast:
                draft = tail_steps[verify, "fast_draft"]["seconds"]
                ssr = tail_steps[verify, "fast_ssr"]["seconds"]
                previous_ssr = sum(rank.get(verify, 0) for rank in local_ssr)
                next_ssr = sum(rank[verify + 1] for rank in local_ssr)
                # RTT includes prior carry settlement, tail repair, and next drafting.
                verified = step["verify_seconds"] - draft - ssr - previous_ssr
                draft_origin = tail_steps.get((proposal, "fast_draft"), tail_steps.get((proposal, "mtp_propose")))
                drafted = draft_origin["seconds"]
            else:
                drafted = tail_steps[proposal, "mtp_propose"]["seconds"]
                ssr, verified = step["commit_seconds"], step["verify_seconds"]
                previous_ssr = next_ssr = 0
            round_rows.append({
                **step, "proposal_payload_bytes": send["args"]["shape"][0],
                "proposal_wire_frame_bytes": send["args"]["bytes"],
                "tail_draft_ms": 1000 * drafted,
                "return_trace_ms": (recv["ts"] + recv["dur"] - send["ts"]) / 1000,
                "tail_send_seconds": send["dur"] / 1e6,
                "pp_verify_ms": 1000 * verified,
                "ssr_ms": 1000 * (ssr + next_ssr),
                "ssr_tail_ms": 1000 * ssr if fast else None,
                "ssr_carried_forward_ms": 1000 * next_ssr if fast else None,
                "ssr_carried_in_from_prior_round_ms": 1000 * previous_ssr if fast else None,
                "mini01_ple_ms": 1000 * ple["elapsed_seconds"] if ple.get("lookups") else None,
            })
        request_s = (end-start) / 1e9
        measured_s = (end-decode_start) / 1e9
        trials.append({
            **row, "mtp_rounds": round_rows, "rank_memory_power": details,
            "decode_tok_s": (generated - 1) / decode_s,
            "cluster_decode_gpu_W": sum(decode_energy) / measured_s if None not in decode_energy else None,
            "decode_gpu_J_per_token": sum(decode_energy) / (generated - 1) if None not in decode_energy else None,
            "request_gpu_W": sum(all_energy) / request_s if None not in all_energy else None,
            "request_gpu_J_per_token": sum(all_energy) / generated if None not in all_energy else None,
        })
    return {
        "raw_path": str(run), "trials": trials,
        "clock_alignment": [{k: t[k] for k in ("rank", "offset_us", "min_rtt_us", "samples")} for t in traces],
        "return_trace_definition": "Clock-aligned receiver completion minus sender syscall start. "
                                   "Sub-millisecond differences include clock calibration uncertainty.",
    }


def summarize(trials):
    rounds = [row for trial in trials for row in trial["mtp_rounds"]]
    offered, accepted = Counter(), Counter()
    for row in rounds:
        offered.update(range(1, len(row["proposal"])))
        accepted.update(range(1, row["accepted"] + 1))
    ranks = [d for t in trials for d in t["rank_memory_power"].values()]
    arrays = ["decode_tok_s", "ttft_seconds", "cluster_decode_gpu_W", "decode_gpu_J_per_token",
              "request_gpu_W", "request_gpu_J_per_token"]
    return {
        **{k: percentiles([t[k] for t in trials if t[k] is not None]) for k in arrays},
        "alpha": sum(accepted.values()) / sum(offered.values()) if offered else None,
        "offered_drafts": sum(offered.values()),
        "accepted_drafts": sum(accepted.values()),
        "position_histogram": {p: {"offered": n, "accepted": accepted[p], "rate": accepted[p] / n}
                               for p, n in sorted(offered.items())},
        "rounds": len(rounds) if rounds else sum(len(t["decode_seconds"]) for t in trials),
        "mean_confirmed_per_round": mean(r["retained"] for r in rounds) if rounds else 1.0,
        "mean_delivered_per_round": mean(len(r["delivered"]) for r in rounds) if rounds else 1.0,
        "round_ms": {k: percentiles([r[k] for r in rounds if r[k] is not None])
                     for k in ("tail_draft_ms", "return_trace_ms", "pp_verify_ms", "ssr_ms", "mini01_ple_ms")},
        "mini07_peak_wired_MiB": max(t["rank_memory_power"]["mini07"]["peak_wired_MiB"] for t in trials),
        "peak_wired_MiB": max(d["peak_wired_MiB"] for d in ranks),
        "swapin_delta_bytes": sum(d["swapin_delta_bytes"] for d in ranks),
        "swapout_delta_bytes": sum(d["swapout_delta_bytes"] for d in ranks),
        "average_rank_gpu_frequency_MHz": mean(d["decode"]["gpu_frequency_mean_MHz"] for d in ranks
                                               if d["decode"]["sample_count"]),
        "peak_gpu_frequency_MHz": max(d["decode"]["gpu_frequency_peak_MHz"] for d in ranks
                                      if d["decode"]["sample_count"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    result = parity(args.reference, args.run) if args.reference else measure(args.run)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
