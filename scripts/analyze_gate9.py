"""Reduce Gate 9 physical runs. Preserve raw trials, device samples and token IDs."""

import argparse
import gzip
import itertools
import json
import math
from datetime import datetime
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs"


def read(p):
    return json.loads(p.read_text())


def write(name, data):
    (DOC / name).write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")


def power_samples(path):
    values = []
    for line in path.read_text().splitlines():
        if not line.endswith("}"):
            continue
        row = json.loads(line)
        values.append(
            {
                "utc": datetime.fromisoformat(row["timestamp"]).timestamp(),
                "watts": row["gpu_power"],
                "mhz": row["gpu_freq_mhz"],
            }
        )
    return values


def window(samples, lo, hi):
    """End-stamped telemetry represents the interval since the preceding sample."""
    joules = mhz_s = seconds = 0.0
    used = []
    for left, right in itertools.pairwise(samples):
        dt = min(right["utc"], hi) - max(left["utc"], lo)
        if dt <= 0:
            continue
        if right["utc"] - left["utc"] > 1.1:
            raise ValueError("telemetry gap inside measured interval")
        seconds += dt
        joules += dt * right["watts"]
        mhz_s += dt * right["mhz"]
        used.append(dict(**right, begin_utc=left["utc"], overlap_s=dt))
    if abs(seconds - (hi - lo)) > 0.002:
        raise ValueError(f"incomplete telemetry window: {seconds} vs {hi - lo}")
    return {
        "mean_w": joules / seconds,
        "mean_active_mhz": mhz_s / seconds,
        "joules": joules,
        "samples": used,
    }


def parity(ids, oracle):
    assert len(ids) == len(oracle)
    mismatches = [i for i, (x, y) in enumerate(zip(ids, oracle)) if x != y]
    return {
        "equal": len(ids) - len(mismatches),
        "total": len(ids),
        "first_difference_1based": mismatches[0] + 1 if mismatches else None,
    }


def audit_a(raw):
    ref = read(DOC / "GATE6_MEASUREMENTS.json")["runs"]["q8_pp7"][0]["generated_ids"]
    nodes = [f"mini{i:02}" for i in range(1, 8)]
    powers = {k: power_samples(raw / f"power{i}.jsonl") for i, k in enumerate(nodes, 1)}
    clocks = {int(p.stem.split("-")[1]): read(p) for p in raw.glob("offsets-*.json")}
    records = [
        read(p) for p in sorted(raw.glob("gate9_q8_orig_*_*.json")) if ".perfetto." not in p.name
    ]
    assert len(records) == 18
    for rec in records:
        root = rec["ranks"][0]
        ids = root["generated_token_ids"]
        baseline = next(
            r["ranks"][0]["generated_token_ids"]
            for r in records
            if r["mode"] == "tp" and r["trial"] == rec["trial"] and r["phase"] == rec["phase"]
        )
        rec["pp7_parity"] = parity(ids, ref)
        rec["tp_parity"] = parity(ids, baseline)
        start = root["request_utc"]
        first = start + root["ttft_s"]
        last = first + root["decode_s"]
        clock = clocks[min(clocks, key=lambda x: abs(first - x))]
        for name, lo in [("request", start), ("decode", first)]:
            measurements = {
                node: window(powers[node], lo + clock[node]["offset_s"], last + clock[node]["offset_s"])
                for node in nodes
            }
            rec[name + "_gpu"] = measurements
        trace = raw / (rec["label"] + ".perfetto.json.gz")
        with gzip.open(trace) as src:
            events = json.load(src)["traceEvents"]
        bench = next(e for e in events if e["pid"] == 0 and e["args"].get("op") == "benchmark_request")
        warm = [e for e in events if e["args"].get("op") == "gpu_warm_wait" and e["ts"] >= bench["ts"]]
        rec["warm_spans_in_request"] = len(warm)
        rec["first_warm_minus_first_token_ms"] = (
            (min(e["ts"] for e in warm) - bench["ts"]) / 1000 - root["ttft_s"] * 1000 if warm else None
        )
    summary = []
    for mode in ("tp", "k4", "k5"):
        for phase in ("off", "all", "decode_only"):
            group = [r for r in records if (r["phase"], r["mode"]) == (phase, mode)]
            decode_s = sum(r["ranks"][0]["decode_s"] for r in group)
            req_j, dec_j, target_j = (
                sum(r[w][n]["joules"] for r in group for n in scope)
                for w, scope in [
                    ("request_gpu", nodes),
                    ("decode_gpu", nodes),
                    ("decode_gpu", nodes[1:]),
                ]
            )
            tokens = 63 * len(group)
            summary.append(
                {
                    "mode": mode,
                    "phase": phase,
                    "ttft_ms": mean(r["ranks"][0]["ttft_s"] for r in group) * 1000,
                    "decode_tps": tokens / decode_s,
                    "cluster_gpu_w": dec_j / decode_s,
                    "target6_gpu_w": target_j / decode_s,
                    "mean_node_gpu_w": dec_j / decode_s / 7,
                    "decode_j_per_tok": dec_j / tokens,
                    "target6_decode_j_per_tok": target_j / tokens,
                    "request_j_per_output": req_j / (64 * len(group)),
                }
            )
    write("gate9_energy.json", {"summary": summary, "wall_calibrations": clocks, "runs": records})


def study_b(raw):
    conditions = []
    trials = {}
    for sweep, r, p in [("grid", "r", "p"), ("fine", "f", "fp")]:
        if not (raw / f"{r}2.json").exists():
            continue
        for n in (2, 3):
            data = read(raw / f"{r}{n}.json")
            samples = power_samples(raw / f"{p}{n}.jsonl")
            trials[f"{sweep}_mini0{n}"] = data
            points = sorted({(s["gap_ms"], s["active"], s["rows"]) for s in data["samples"]})
            for gap, active, rows in points:
                group = [
                    s
                    for s in data["samples"]
                    if (s["gap_ms"], s["active"], s["rows"]) == (gap, active, rows) and s["trial"] >= 0
                ]
                assert len(group) == 15
                item = {
                    "sweep": sweep,
                    "node": f"mini0{n}",
                    "gap_ms": gap,
                    "active": active,
                    "rows": rows,
                    "n": len(group),
                }
                for metric in ("compute_ms", "allreduce_ms", "total_ms"):
                    x = sorted(s[metric] for s in group)
                    item[metric] = {"median": median(x), "p95": x[math.ceil(0.95 * len(x)) - 1]}
                item["power"] = window(samples, group[0]["start_utc"], group[-1]["end_utc"])
                conditions.append(item)
    thresholds = []
    for node in ("mini02", "mini03"):
        for rows in (1, 5):
            fine = {
                x["gap_ms"]: x
                for x in conditions
                if x["sweep"] == "fine" and x["node"] == node and x["rows"] == rows and not x["active"]
            }
            if fine:
                base = fine[0]["total_ms"]["median"]
                for ratio in (1.2, 1.5):
                    slow = {gap for gap, x in fine.items() if x["total_ms"]["median"] >= ratio * base}
                    sustained = [gap for gap in slow if all(k in slow for k in fine if k >= gap)]
                    thresholds.append(
                        {
                            "node": node,
                            "rows": rows,
                            "latency_ratio": ratio,
                            "first_ms": min(slow, default=None),
                            "sustained_ms": min(sustained, default=None),
                        }
                    )
    frequency = []
    for node in ("mini02", "mini03"):
        for rows in (1, 5):
            points = {
                v["gap_ms"]: v["power"]["mean_active_mhz"]
                for v in conditions
                if v["sweep"] == "fine" and v["node"] == node and v["rows"] == rows and not v["active"]
            }
            if points:
                lower = {k for k, v in points.items() if v < 0.90 * points[0]}
                sustained = [k for k in lower if all(j in lower for j in points if j >= k)]
                frequency.append(
                    {
                        "node": node,
                        "rows": rows,
                        "reference_mhz": points[0],
                        "first_10pct_drop_ms": min(lower, default=None),
                        "sustained_10pct_drop_ms": min(sustained, default=None),
                    }
                )
    write(
        "gate9_dvfs_sweep.json",
        {
            "conditions": conditions,
            "runs": trials,
            "observed_latency_thresholds": thresholds,
            "observed_frequency_thresholds": frequency,
        },
    )


def hist_metrics(pre, dec):
    top = lambda row: sorted(range(len(row)), key=lambda e: (-row[e], e))

    def gini(row):
        return sum((2 * i - len(row) - 1) * x for i, x in enumerate(sorted(row), 1)) / (
            len(row) * sum(row)
        )

    def mass(rows, ranks, k):
        return sum(sum(row[i] for i in order[:k]) for row, order in zip(rows, ranks)) / sum(
            map(sum, rows)
        )

    a, b = list(map(top, pre)), list(map(top, dec))
    return {
        "prefill_gini": mean(map(gini, pre)),
        "decode_gini": mean(map(gini, dec)),
        "prefill_top16": mass(pre, a, 16),
        "decode_top16": mass(dec, b, 16),
        "prefill_top32": mass(pre, a, 32),
        "decode_top32": mass(dec, b, 32),
        "decode_mass_on_prefill_top16": mass(dec, a, 16),
        "top16_set_overlap": mean(len(set(u[:16]) & set(v[:16])) / 16 for u, v in zip(a, b)),
    }


def analyze_c(raw):
    hist0 = read(DOC / "gate7b_real_expert_histogram.json")
    hist = {"orig": {k: hist0[k] for k in ("prefill", "decode", "run_id")}}
    runs = []
    metrics = []
    for model, modes in [
        ("q8", ["pp", "tp", "k4", "k5"]),
        ("moe", ["pp", "k3", "adaptive", "profile"]),
    ]:
        for prompt in ("orig128", "code", "math", "prose"):
            refs = {}
            for mode in modes:
                if prompt == "orig128" and mode == "profile":
                    continue
                rec = read(next(raw.glob(f"gate9_{model}_{prompt}_{mode}_*_1.json")))
                root = rec["ranks"][0]
                ids = root["generated_token_ids"]
                assert len(ids) == 128
                refs[mode] = rec
                pp = refs["pp"]["ranks"][0]
                base = refs.get("tp", refs["pp"])["ranks"][0]
                rec["pp7_parity"] = parity(ids, pp["generated_token_ids"])
                rec["target_parity"] = parity(ids, base["generated_token_ids"])
                if mode == "profile":
                    entry = {"run_id": rec["run_id"], "parity": rec["pp7_parity"]}
                    for key, count in [
                        ("prefill", len(rec["options"]["prompt_token_ids"])),
                        ("decode", 127),
                    ]:
                        layers = {
                            int(i): row
                            for rank in rec["ranks"]
                            for i, row in rank.pop(key + "_histogram").items()
                        }
                        assert set(layers) == set(range(40))
                        entry[key] = [layers[i] for i in range(40)]
                        assert all(len(row) == 256 and sum(row) == count * 8 for row in layers.values())
                    hist[prompt] = entry
                else:
                    metrics.append(
                        {
                            "model": model,
                            "prompt": prompt,
                            "mode": mode,
                            "ttft_ms": root["ttft_s"] * 1000,
                            "decode_tps": 127 / root["decode_s"],
                            "speedup_pp": pp["decode_s"] / root["decode_s"],
                            "speedup_target": base["decode_s"] / root["decode_s"],
                            "acceptance": root["accepted_tokens"] / root["drafted_tokens"]
                            if root["drafted_tokens"]
                            else None,
                            "pp7_parity": rec["pp7_parity"],
                            "target_parity": rec["target_parity"],
                        }
                    )
                runs.append(rec)
    aggregate = {
        key: [[sum(h[key][i][j] for h in hist.values()) for j in range(256)] for i in range(40)]
        for key in ("prefill", "decode")
    }
    hist["pooled"] = aggregate
    for h in hist.values():
        h.update(metrics=hist_metrics(h["prefill"], h["decode"]))
    exact = lambda v: v["equal"] == v["total"]
    spec = [r for r in metrics if r["acceptance"] is not None]
    checks = {
        "speculative_runs": len(spec),
        "all_speculative_match_own_target": all(exact(r["target_parity"]) for r in spec),
        "all_speculative_match_pp7": all(exact(r["pp7_parity"]) for r in spec),
        "all_readonly_profiles_match_pp7": all(
            exact(h["parity"]) for h in hist.values() if "parity" in h
        ),
    }
    write("gate9_multiprompt_results.json", {"checks": checks, "metrics": metrics, "runs": runs})
    write("gate9_multiprompt_moe_histograms.json", hist)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("part", choices="abc")
    p.add_argument("directory", type=Path)
    a = p.parse_args()
    {"a": audit_a, "b": study_b, "c": analyze_c}[a.part](a.directory)
