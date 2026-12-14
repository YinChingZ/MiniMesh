"""Export Qwen4 modeling inputs with exact provenance and explicit missing observations."""

import argparse
import json
from pathlib import Path
from statistics import mean, quantiles, stdev

from scripts.qwen4_q2_results import jsonl
from scripts.qwen4_q4_results import measure


NODES = tuple(f"mini{i:02d}" for i in range(1, 8))
DELTA = "q6_v2_1_delta"
Q2 = "q2_baseline"
Q4R = "q4_mtp_rescue"
Q5 = "q5_ple_and_batch"
MIB = 2**20


def read(path):
    return json.loads(path.read_text())


def distribution(values):
    if not values:
        return None
    return dict(n=len(values), mean=mean(values),
                sample_sd=stdev(values) if len(values) > 1 else None)


def saturation(trials):
    rounds = [row for trial in trials for row in trial["mtp_rounds"]]
    offered = sum(len(row["proposal"]) - 1 for row in rounds)
    accepted = sum(row["accepted"] for row in rounds)
    emitted = ([len(row["delivered"]) for row in rounds] if rounds else
               [1 for trial in trials for _ in trial["decode_seconds"]])
    return dict(
        n_trials=len(trials),
        verified_rounds=len(rounds),
        offered_drafts=offered,
        accepted_drafts=accepted,
        acceptance_rate=accepted / offered if offered else None,
        confirmed_per_round=distribution([row["retained"] for row in rounds] or emitted),
        emitted_per_round=distribution(emitted),
        verification_ms=distribution([row["pp_verify_ms"] for row in rounds]),
        ssr_ms=distribution([row["ssr_ms"] for row in rounds]),
        decode_gpu_J_per_token=distribution([row["decode_gpu_J_per_token"] for row in trials
                                              if row["decode_gpu_J_per_token"] is not None]),
        request_gpu_J_per_token=distribution([row["request_gpu_J_per_token"] for row in trials
                                               if row["request_gpu_J_per_token"] is not None]),
    )


def export_experts(root):
    routing = f"{Q4R}/gate/diagnostic_stock/routing.json"
    records = read(root / routing)
    unique = {}
    for length in range(1, 7):
        by_layer = {}
        for layer in range(1, 41):
            counts = [len({expert for ids in row["ids"] for expert in ids})
                      for row in records if row["L"] == length and row["layer"] == layer]
            if not counts:
                raise ValueError(f"missing routing observations for L={length} layer {layer}")
            by_layer[layer] = counts
        def describe(counts):
            cuts = quantiles(counts, n=100, method="inclusive")
            return {**distribution(counts), "p50": cuts[49], "p90": cuts[89], "p99": cuts[98]}
        unique[length] = dict(source=routing, all_layers=describe(sum(by_layer.values(), [])),
                              layers={layer: describe(counts) for layer, counts in by_layer.items()})

    sweep = f"{Q4R}/bench_orig64_k_sweep_q4r.json"
    s2 = {run["k"]: dict(source=sweep, phase="warm", **saturation(
        [row for row in run["trials"] if row["requested_cache_phase"] == "warm"]))
        for run in read(root / sweep)["runs"]}
    pipe2 = {}
    root_gate = root / DELTA / "gate"
    for run in sorted(root_gate.glob("cold_*")):
        if (run / "returncodes.json").is_file() and all(code == 0 for code in read(run / "returncodes.json").values()):
            pipe2[run.name] = dict(source=str(run.relative_to(root)), phase="first_request", k=2,
                                  **saturation(measure(run)["trials"]))
    ablation_path = root / DELTA / "ablation_orig64_n5.json"
    formal = {}
    if ablation_path.is_file():
        for name, group in read(ablation_path).items():
            source = group["source"]
            trials = [row for row in measure(root / source)["trials"]
                      if row["requested_cache_phase"] == "formal"]
            if len(trials) != 5:
                raise ValueError(f"expected five formal trials for {name}")
            formal[name] = dict(source=source, summary_source=str(ablation_path.relative_to(root)),
                                phase="formal", **saturation(trials))
    return dict(expert_union_by_L=unique, s2_by_k=s2, pipe2_k2_first_request=pipe2,
                pipe2_k2_formal_warm=formal.get("ablation_pipe2_k2"), q6_formal_ablation=formal)


def memory_run(root, relative):
    run = root / relative
    if not run.is_dir():
        return None
    stages = {}
    for node in NODES:
        file = run / node / "memory.jsonl"
        if not file.exists():
            stages[node] = None
            continue
        samples = jsonl(file)
        wired = [value["system_wired_bytes"] / MIB for value in samples if "system_wired_bytes" in value]
        swaps = [value["swapout_bytes"] for value in samples if "swapout_bytes" in value]
        pageins = [value["pageins"] for value in samples if "pageins" in value]
        backed = [value["file_backed_pages"] for value in samples if value.get("file_backed_pages") is not None]
        power_file = run / node / "macmon.jsonl"
        disk = None
        if power_file.is_file():
            power = [(value["monotonic_ns"], value["sample"]) for value in jsonl(power_file)
                     if "sample" in value]
            reads = [sample["disk_read"] * (now - previous) / 1e9 / MIB
                     for (previous, _), (now, sample) in zip(power, power[1:])
                     if sample.get("disk_read") is not None]
            if reads:
                disk = sum(reads)
        stages[node] = dict(
            vm_source=str(file.relative_to(root)),
            macmon_source=str(power_file.relative_to(root)) if power_file.exists() else None,
            peak_wired_MiB=max(wired) if wired else None,
            pageins_delta=pageins[-1] - pageins[0] if pageins else None,
            swapout_bytes=swaps[-1] - swaps[0] if swaps else None,
            file_backed_pages_min_max=[min(backed), max(backed)] if backed else None,
            ssd_read_MiB=disk,
            abort=next((value["abort"] for value in samples if "abort" in value), None),
        )
    return dict(source=relative, nodes=stages)


def export_memory(root):
    s2_manifest = f"{Q2}/env_and_sharding_q2.json"
    split_manifest = f"{Q5}/s1_pipe2_sharding_and_parity.json"
    half = read(root / split_manifest)["packed_ple_bytes_per_half"]
    s2 = {item["node"]: item["manifest"] for item in read(root / s2_manifest)["s2"]["verified_ranks"]}
    static = {}
    for node in NODES:
        path = f"{Q5}/{node}.stage-sha256.json"
        pipe2 = read(root / path)
        node_static = {}
        for name, manifest, source, resident in (
            ("s2", s2[node], s2_manifest, 0), ("pipe2", pipe2, path, half if node in NODES[:2] else 0)
        ):
            files = {name: value["size"] for name, value in manifest.items() if name.endswith(".safetensors")}
            node_static[name] = dict(source=source, weight_files_bytes=files, packed_ple_resident_bytes=resident,
                                     resident_ple_source=split_manifest if resident else None,
                                     shared_ingress_active_file=name == "pipe2" and node == NODES[0])
        static[node] = node_static

    contexts = {}
    for label in ("orig64", "4096", "16384", "32768", "65536"):
        contexts[label] = {}
        for plane in ("tb4", "gige"):
            s2_run = f"orig64_base_{plane}" if label == "orig64" else f"ctx{label}_{plane}"
            pipe_run = f"pipe2_orig64_{plane}" if label == "orig64" else f"pipe2_ctx{label}_{plane}"
            contexts[label][plane] = dict(
                s2=memory_run(root, f"{Q2}/real/{s2_run}"),
                pipe2=memory_run(root, f"{Q5}/raw/{pipe_run}"),
            )
    ablation_path = root / DELTA / "ablation_orig64_n5.json"
    paired_path = root / DELTA / "paired_long_context_fieller.json"
    formal_ablation = {name: memory_run(root, group["source"])
                       for name, group in read(ablation_path).items()} if ablation_path.is_file() else {}
    paired_contexts = {}
    if paired_path.is_file():
        for context, row in read(paired_path).items():
            paired_contexts[context] = [
                {plane: memory_run(root, run["source"]) for plane, run in pair.items()}
                for pair in row["pairs"]
            ]
    return dict(
        units="MiB, bytes and vm_stat pages",
        observation_window="Full recorded rank process, including startup; historical missing counters are null.",
        weight_bytes_definition="Physical weight file sizes. Pipe2 ingress shares an S2 file and loads only its rank tensors.",
        resident_ple_definition="Packed Metal table payload by rank, distinct from physical shared file size.",
        static_weights=static, contexts=contexts, q6_formal_ablation=formal_ablation,
        q6_paired_contexts=paired_contexts,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    root = parser.parse_args().bundle
    for name, export in (("expert_union_and_saturation", export_experts),
                         ("uma_pagecache_accounting", export_memory)):
        output = root / DELTA / f"{name}_v2_1.json"
        output.write_text(json.dumps(export(root), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
