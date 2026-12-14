"""Collect and reduce the gated Q6 physical ablation, paired links and batch trials."""

import argparse
import json
from pathlib import Path
from statistics import mean, median
import sys

from scripts.qwen4_q2_fleet_run import run
from scripts.qwen4_q2_results import baseline, jsonl, percentiles
from scripts.qwen4_q4_results import measure
from scripts.qwen4_q4r_audit import write
from scripts.qwen4_q6_model_tables import distribution


def read(path):
    return json.loads(path.read_text())


def trials(template, n, *, warmup, batch=1, generate=None):
    first = template["trials"][0]
    phases = (["warmup"] if warmup else []) + ["formal"] * n
    return dict(chunk=template["chunk"], temperature=0, batch=batch, observe_system_io=True,
                trials=[dict(first, name=f'trial_{i}', phase=phase, generate=generate or first["generate"])
                        for i, phase in enumerate(phases)])


def reduce_run(folder):
    rows, timing = (report["trials"] for report in (measure(folder), baseline(folder)))
    result = []
    for row, timing_row in zip(rows, timing, strict=True):
        if row["requested_cache_phase"] != "formal":
            continue
        rounds = row["mtp_rounds"]
        batch = row["batch"]
        steps = percentiles([1000 * value for value in row["decode_seconds"]])
        energy = row["rank_memory_power"]
        mem = timing_row["rank_memory_power"]
        active_mhz = [d["decode"]["gpu_frequency_active_mean_MHz"] for d in energy.values()
                      if d["decode"]["gpu_frequency_active_mean_MHz"] is not None]
        result.append(dict(
            trial=row["trial"], ttft_s=row["ttft_seconds"],
            total_req_s=(row["end_monotonic_ns"] - row["start_monotonic_ns"]) / 1e9,
            prefill_tok_s=timing_row["prefill_tok_s_including_first_token"],
            communication_percent=100 * timing_row["prefill"]["wire_union_seconds"] / row["ttft_seconds"],
            per_request_decode_tok_s=row["decode_tok_s"], aggregate_decode_tok_s=batch * row["decode_tok_s"],
            ssr_commit_ms=median(r["ssr_ms"] for r in rounds) if rounds else None,
            accept_rate=(sum(r["accepted"] for r in rounds) /
                         sum(len(r["proposal"]) - 1 for r in rounds)) if rounds else None,
            emitted_per_round=mean(len(r["delivered"]) for r in rounds) if rounds else 1,
            latency_ms={key: steps[key] for key in ("p50", "p95", "p99")},
            decode_gpu_J_per_token=(row["decode_gpu_J_per_token"] / batch
                                    if row["decode_gpu_J_per_token"] is not None else None),
            request_gpu_J_per_token=(row["request_gpu_J_per_token"] / batch
                                     if row["request_gpu_J_per_token"] is not None else None),
            active_gpu_MHz=mean(active_mhz) if active_mhz else None,
            by_rank={node: dict(
                **details, pageins_delta=mem[node]["pageins_delta"],
                file_backed_pages_min_max=mem[node]["file_backed_pages_min_max"],
                disk_read_bytes=mem[node]["disk_read_bytes_integrated"],
            ) for node, details in energy.items()},
        ))
    return result


def summarize(rows, v1_summary):
    def all_fields(row):
        return {**{key: value for key, value in row.items() if key not in ("trial", "by_rank", "latency_ms")},
                **{f"step_{key}_ms": value for key, value in row["latency_ms"].items()}}
    metrics = [all_fields(row) for row in rows]
    out = {}
    for key in metrics[0]:
        values = [row[key] for row in metrics if row[key] is not None]
        out[key] = v1_summary(values) if values else None
    out["swapout_bytes"] = sum(rank["swapout_delta_bytes"] for row in rows for rank in row["by_rank"].values())
    out["peak_wired_MiB"] = max(rank["peak_wired_MiB"] for row in rows for rank in row["by_rank"].values())
    return out


def archived_result(delta, folder):
    """Reuse a published summary when the large raw logs were moved to mini02."""
    receipt = delta / "regression" / "q6_finish_raw_relocated.json"
    if not receipt.is_file() or folder.name not in read(receipt)["run_directories"]:
        return None
    candidates = []
    for name in ("ablation_orig64_n5.json", "light_batch_pareto.json"):
        path = delta / name
        if path.is_file():
            candidates.extend(read(path).values())
    path = delta / "paired_long_context_fieller.json"
    if path.is_file():
        for row in read(path).values():
            for pair in row["pairs"]:
                candidates.extend(pair.values())
    return next((group for group in candidates if Path(group["source"]).name == folder.name), None)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--bundle", type=Path, required=True)
    cli.add_argument("--cluster", type=Path, required=True)
    cli.add_argument("--runtime", type=Path, required=True)
    cli.add_argument("--s2", type=Path, required=True)
    cli.add_argument("--pipe2", type=Path, required=True)
    cli.add_argument("--first-port", type=int, default=31900)
    args = cli.parse_args()
    delta = args.bundle / "q6_v2_1_delta"
    if read(delta / "acceptance_gate_6_1.json")["admit_q6_2"] is not True:
        raise SystemExit("Q6.2 requires a passing physical Q6.1 gate")
    sys.path.insert(0, str(Path(__file__).resolve().parent / "gate11"))
    from gate11_analyze import paired_fieller, summary as v1_summary

    q5 = args.bundle / "q5_ple_and_batch/inputs"
    orig = read(q5 / "pipe2_orig64_tb4.json")
    next_port = args.first_port

    def acquire(name, config, *, plane="tb4", stages=args.pipe2, k=0):
        nonlocal next_port
        cfg = delta / "inputs" / f"{name}.json"
        folder = delta / "raw" / name
        if folder.exists():
            codes = read(folder / "returncodes.json")
            if read(cfg) != config or len(codes) != 7 or any(code != 0 for code in codes.values()):
                raise RuntimeError(f"Cannot reuse incomplete or different run: {name}")
        else:
            write(cfg, config)
            if not run(args.cluster, plane, stages, cfg, next_port, folder, args.runtime,
                       mtp_k=k, q4_guard=True, disk_reserve_gib=18, verify_mode="batched"):
                raise RuntimeError(f"Guarded run failed: {name}")
        next_port += 1
        cached = archived_result(delta, folder)
        rows = cached["rows"] if cached else reduce_run(folder)
        stats = cached["summary"] if cached else summarize(rows, v1_summary)
        whole_run = [jsonl(source) for source in folder.glob("mini*/memory.jsonl")]
        if stats["swapout_bytes"] or any(rows[-1]["swapout_bytes"] != rows[0]["swapout_bytes"] for rows in whole_run):
            raise RuntimeError(f"Swap-out recorded during {name}")
        return dict(source=str(folder.relative_to(args.bundle)), rows=rows, summary=stats)

    ablation = {}
    for name, stage in (("s2", args.s2), ("pipe2", args.pipe2)):
        for k in (0, 2):
            case = f"ablation_{name}_k{k}"
            ablation[case] = acquire(case, trials(orig, 5, warmup=True), stages=stage, k=k)
            write(delta / "ablation_orig64_n5.json", ablation)

    contexts = {}
    for context, n in ((4096, 5), (16384, 5), (32768, 3)):
        cfg = trials(read(q5 / f"pipe2_ctx{context}_tb4.json"), 1, warmup=False, generate=8)
        observations = []
        for pair in range(n):
            observations.append({plane: acquire(f"paired_{context}_{pair+1}_{plane}", cfg, plane=plane)
                                 for plane in ("tb4", "gige")})
        tb4, gige = [[pair[plane]["rows"][0]["ttft_s"] for pair in observations] for plane in ("tb4", "gige")]
        contexts[context] = dict(
            n=n, pairs=observations, tb4_over_gige=paired_fieller(tb4, gige),
            gige_over_tb4=paired_fieller(gige, tb4), tb4_ttft_s=distribution(tb4), gige_ttft_s=distribution(gige),
        )
        write(delta / "paired_long_context_fieller.json", contexts)

    pareto = {}
    for batch in (1, 2, 4):
        pareto[batch] = acquire(f"pareto_b{batch}", trials(orig, 3, warmup=True, batch=batch))
        write(delta / "light_batch_pareto.json", pareto)


if __name__ == "__main__":
    main()
