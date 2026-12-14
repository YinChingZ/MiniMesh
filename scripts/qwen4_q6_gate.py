"""Reduce Q6.1 physical evidence without replacing failed or missing trials."""

import argparse
import json
from pathlib import Path
from statistics import median

from scripts.qwen4_q2_results import jsonl
from scripts.qwen4_q4_results import measure, parity
from scripts.qwen4_q4r_audit import write


def read(path):
    return json.loads(path.read_text())


def cold_trial(bundle, run, reference, reference_pageins):
    codes = read(run / "returncodes.json")
    name = str(run.relative_to(bundle))
    if any(code != 0 for code in codes.values()):
        alarms = {}
        for node in codes:
            source = run / node / "memory.jsonl"
            if source.exists():
                alarm = next((row for row in jsonl(source) if "abort" in row), None)
                if alarm is not None:
                    alarms[node] = alarm
        return dict(source=name, status="aborted", exit_codes=codes, alarms=alarms)
    row, = measure(run)["trials"]
    load = {}
    swap = {}
    wired = {}
    for node in codes:
        samples = jsonl(run / node / "memory.jsonl")
        swap[node] = samples[-1]["swapout_bytes"] - samples[0]["swapout_bytes"]
        wired[node] = max(value["system_wired_bytes"] for value in samples) / 2**20
        source = run / node / "stage_load.json"
        if source.exists():
            load[node] = read(source)["seconds"]
    tail = jsonl(run / "mini07/steps.jsonl")
    draft_load = next((event["seconds"] for event in tail if event["task"] == "mtp_model_load"), None)
    ratio = 1 - row["ttft_seconds"] / reference
    pages = row["mini01_prefill_system_io_delta"]["pageins"]
    pagein_reduction = 1 - pages / reference_pageins
    ssr = median(event["ssr_ms"] for event in row["mtp_rounds"])
    return dict(
        source=name,
        status="pass" if ratio >= .5 and pagein_reduction >= .95 and pages < 2500
        and not any(swap.values()) and ssr <= 6.5 else "fail",
        previous_pagein_limit_met=pages < 100,
        fraction_pagein_reduction=pagein_reduction,
        ttft_seconds=row["ttft_seconds"], fraction_ttft_reduction=ratio,
        mini01_prefill_system_io_delta=row["mini01_prefill_system_io_delta"],
        swapout_bytes_by_rank=swap, peak_wired_MiB_by_rank=wired, median_ssr_ms=ssr,
        rank_model_load_seconds=load, tail_mtp_model_load_seconds=draft_load,
    )


def reduce(bundle, candidate):
    delta = bundle / "q6_v2_1_delta"
    gate = delta / "gate"
    synthetic = gate / "synthetic_full_width_tb4"
    ranks = tuple(f"mini{i:02d}" for i in range(1, 8))
    events = [row for node in ranks if (synthetic / node / "steps.jsonl").exists()
              for row in jsonl(synthetic / node / "steps.jsonl")]
    audits = [row for row in events if row["task"] == "q6_state_audit"]
    expected = {(rank, retained) for rank in range(7) for retained in (1, 2, 3)}
    synthetic_pass = (len(audits) == len(expected) and {(x["rank"], x["retained"]) for x in audits} == expected
                      and not any(row["task"] == "mtp_commit" for row in events)
                      and all(row["history_shape"] == [1, 2] for row in audits if row["rank"] == 0)
                      and all(row["conv_shape"] == [1, 9, 8192] for row in audits if row["rank"] == 1)
                      and all(code == 0 for code in read(synthetic / "returncodes.json").values()))
    stock_source = gate / "orig64_stock_comparison.json"
    stock = read(stock_source)
    stock_pass = ([row["matched"] for row in stock] == [64, 32] and all(
        row["equal_logits_blocks"] == row["logit_blocks"] and row["max_abs_diff"] == 0.0 for row in stock
    ))
    prior = bundle / "q2_baseline/real/orig64_parity_tb4"
    cross = parity(prior, gate / "orig64_audit", logits=False)
    rows = {row["name"]: row for row in jsonl(gate / "l1_joint/mini01/trials.jsonl")}
    turns = []
    for turn in (1, 2):
        left, right = rows[f"turn{turn}_cold"], rows[f"turn{turn}_tail_hit"]
        turns.append(dict(turn=turn, source="q6_v2_1_delta/gate/l1_joint/mini01/trials.jsonl",
                          cached_tokens=right["reused_tokens"],
                          no_hit_ttft_s=left["ttft_seconds"], hit_ttft_s=right["ttft_seconds"],
                          ttft_speedup=left["ttft_seconds"] / right["ttft_seconds"],
                          matching=sum(x == y for x, y in zip(left["token_ids"], right["token_ids"], strict=True)),
                          tokens=len(left["token_ids"])))
    l1_pass = all(row["matching"] == row["tokens"] == 64 and row["cached_tokens"] > 0
                  and row["ttft_speedup"] > 1 for row in turns)

    frozen = bundle / "q2_baseline/bench_orig64_tb4_vs_gige.json"
    reference = read(frozen)["results"]["tb4"]["trials"][0]
    reference_ttft = reference["ttft_seconds"]
    reference_pageins = reference["mini01_prefill_system_io_delta"]["pageins"]
    cold = {run.name: cold_trial(bundle, run, reference_ttft, reference_pageins)
            for run in sorted(gate.glob("cold_*")) if (run / "returncodes.json").exists()}
    return {
        "admit_q6_2": synthetic_pass and stock_pass and l1_pass and cold[candidate]["status"] == "pass",
        "6.1A": dict(passed=synthetic_pass, state_digests=audits, source=str(synthetic.relative_to(bundle))),
        "6.1B": dict(passed=stock_pass, source=str(stock_source.relative_to(bundle)),
                     same_shape_stock=stock, pp7_l1_cross_kernel=cross,
                     pp7_source=str(prior.relative_to(bundle))),
        "6.1C": dict(
            l1_passed=l1_pass, l1_turns=turns, cold_candidate=candidate, cold_attempts=cold,
            frozen_s2_ttft_seconds=reference_ttft, frozen_s2_system_pageins=reference_pageins,
            frozen_s2_source=str(frozen.relative_to(bundle)),
            pagein_gate=dict(minimum_fraction_reduction=.95, exclusive_maximum_pages=2500,
                             previous_exclusive_maximum_pages=100),
            measurement_scope=(
                "Startup fully materializes assigned PLE shards in memory: mini01 0..63, mini02 64..127. "
                "TTFT begins after startup. System VM page-in deltas include background activity on mini01 "
                "and are distinct from rank process major faults."
            ),
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("candidate")
    args = parser.parse_args()
    write(args.bundle / "q6_v2_1_delta/acceptance_gate_6_1.json", reduce(args.bundle, args.candidate))
