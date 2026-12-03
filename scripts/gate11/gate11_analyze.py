"""Reduce physical Gate 11 checkpoints without creating missing observations."""
import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import re
from statistics import correlation, mean, median, stdev

from gate11_humaneval import evaluate, selfcheck
from gate11_run import CONFIGS, RAW, ROOT, T95, WORK, parity, read, save, summary
from scripts.analyze_gate9 import hist_metrics


def checkpoint(folder, pattern):
    loc = RAW / folder
    return [read(p) for p in sorted(loc.glob(pattern)) if ".attempt-" not in p.name]


def stats_by(rows):
    keys = sorted({name for row in rows for name in row["metrics"]})
    return {name: summary([r["metrics"][name] for r in rows if name in r["metrics"]]) for name in keys}


def a(out):
    all_rows = checkpoint("A", "A_*.json")
    rows = [r for r in all_rows if r["status"] == "complete"]
    results = []
    for model, mode, warm in CONFIGS:
        x = [r for r in rows if (r["model"], r["mode"], r["keepwarm"]) == (model, mode, warm)]
        results.append(dict(model=model, mode=mode, keepwarm=warm, metrics=stats_by(x),
                            trials=len(x), exact_trials=sum(r["parity"]["equal"] == 64 for r in x)))
    save(out / "gate11_headline_10trials.json",
         dict(complete=len(rows) == 90, reference={"q8": "Gate 6 PP7 reference",
                                               "moe": "first 64 IDs of Gate 9 orig128 unprofiled PP7"},
              pings=read(WORK / "gate11_tb49.json"), configurations=results,
              trials=all_rows, power_scope="seven GPU devices over first-to-last delivered token, 63 continuation tokens",
              statistical_method="arithmetic mean, sample SD, linear inclusive quartiles, two-sided Student t CI",
              run_design="each independent process launch preheats the prompt and one decode/verification step before timing"))


def readlines(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def stock(out):
    opt = [
        ("q8", "tb-relay"), ("q8", "en0-relay"), ("q4", "en03"),
    ]
    results = []
    for model, fabric in opt:
        p = RAW / "stock" / fabric
        dest = p / "checkpoint.json"
        if not dest.exists():
            continue
        data = read(dest)
        full = data.get("status") == "complete"
        group = dict(model=model, fabric=fabric, status=data["status"], run_id=data.get("run_id"),
                     mini06_free_bytes=data.get("mini06_free_bytes"), ranks=data.get("ranks", []))
        all_ranks = group["ranks"]
        if full:
            count = len(all_ranks)
            trials = []
            for i in range(1, 6):
                ranks = [r["trials"][i] for r in all_ranks]
                first = ranks[0]
                swap = [x["swap_mib"] for r, t in zip(all_ranks, ranks, strict=True)
                        for x in r["swap_samples"] if t["start_utc_ns"] <= x["utc_ns"] <= t["end_utc_ns"]]
                trials.append(dict(trial=i, ttft_ms=first["ttft_s"]*1000, decode_tps=63/first["decode_s"],
                                   peak_rss_to_date_mib=max(r["process_peak_rss_to_date_bytes"] for r in ranks)/2**20,
                                   peak_host_swap_mib=max(swap) if swap else None,
                                   parity_vs_minimesh=first["parity_vs_minimesh"]))
            group.update(timed_trials=trials, world_size=count,
                         timed_stats={k: summary([r[k] for r in trials if r[k] is not None])
                                      for k in ("ttft_ms", "decode_tps", "peak_rss_to_date_mib", "peak_host_swap_mib")})
        if "relay" in fabric:
            endpoints = {s: readlines(p / f"relay_{s}.ndjson") for s in ("left", "right")}
            marks = {r["event"]: r for r in endpoints["left"] if r["event"] != "sample"}
            phases = {}

            def phase(name, a, b):
                if a not in marks or b not in marks:
                    return
                l, r = marks[a], marks[b]
                dt = (r["mono_ns"] - l["mono_ns"]) / 1e9
                physical = {k: r["physical"][k] - l["physical"][k] for k in r["physical"]}
                phases[name] = dict(physical, from_utc_ns=l["utc_ns"], to_utc_ns=r["utc_ns"],
                                    mini03_cpu_percent=(r["process_cpu_s"]-l["process_cpu_s"])*100/dt,
                                    mini03_peak_rss_mib=r["process_peak_rss_bytes"]/2**20)
                for direction in ("bytes_loopback_to_physical", "bytes_physical_to_loopback"):
                    # The physical connection starts before forwarding threads run.
                    phases[name][direction] = r.get(direction, 0)-l.get(direction, 0)
            phase("bootstrap", "physical_connected", "mlx_init_return_rank2")
            phase("model_load", "mlx_init_return_rank2", "weights_loaded_rank2")
            for i in range(6):
                phase(f"trial{i}_fence", f"trial{i}_fence_begin", f"trial{i}_prefill_begin")
                phase(f"trial{i}_prefill", f"trial{i}_prefill_begin", f"trial{i}_first_yield")
                phase(f"trial{i}_decode", f"trial{i}_first_yield", f"trial{i}_synchronized")
                phase(f"trial{i}_steady", f"trial{i}_prefill_begin", f"trial{i}_synchronized")
            phase("final_fence", "final_fence_begin", "final_fence_return_rank2")
            chunks = [phases[f"trial{i}_steady"] for i in range(1, 6) if f"trial{i}_steady" in phases]
            numeric = ("tx_packets", "rx_packets", "tx_bytes", "rx_bytes",
                       "bytes_loopback_to_physical", "bytes_physical_to_loopback")
            totals = {k: sum(r[k] for r in chunks) for k in numeric} if chunks else {}
            group["relay"] = dict(left="mini03", right="mini04", phase_markers_complete=len(chunks) == 5 and "bootstrap" in phases,
                                  phases=phases, timed_steady_total=totals, endpoints=endpoints,
                                  timed_steady_application_payload=bool(
                                      totals.get("bytes_loopback_to_physical") or totals.get("bytes_physical_to_loopback")))
        results.append(group)
    save(out / "gate11_stock_5trials_relay.json", dict(
        complete=len(results) == 3 and all(x["status"] == "complete" and
            (not x.get("relay") or x["relay"]["phase_markers_complete"]) for x in results),
        methodology="Unmodified MLX and MLX-LM libraries. One full warm-up and five timed requests per process. "
                    "Rank 0 latency; mini03 phase marks around native initialization, rank 2 prefill/first yield/sync. "
                    "Directional packet counters are Darwin TCP_CONNECTION_INFO transport counters; application payload "
                    "counts are bytes forwarded via sendall. Kernel counts may include control packets and offload aggregation. "
                    "Trial RSS is lifetime process high-water mark. Swap is peak observed on hosts at approximately 500 ms.",
        configurations=results))


def b(out):
    folder = RAW / "B"
    rows = checkpoint("B", "B_*.json")
    by_key = {(r["mode"], r["keepwarm"]): r for r in rows if r["status"] == "complete"}
    pairs = []
    for mode in ("k4", "k5"):
        phases = ["off", "decode_only"]
        if any((mode, phase) not in by_key for phase in phases):
            continue
        off, warm = [by_key[(mode, phase)] for phase in phases]
        parts = []
        for r in (off, warm):
            path = folder / r["trace"]["name"]
            with gzip.open(path, "rt") as f:
                tr = json.load(f)
            ranks = set(e["pid"] for e in tr["traceEvents"] if e["ph"] == "X")
            assert ranks == set(range(7))
            assert [c["rank"] for c in tr["otherData"]["clocks"]] == list(range(7))
            assert all(c["samples"] > 0 for c in tr["otherData"]["clocks"])
            events = {op: {} for op in ("draft_propose", "draft_commit", "joint_verify")}
            for e in tr["traceEvents"]:
                op = e["args"].get("op")
                if op in events and (op == "joint_verify" or e["pid"] == 0):
                    events[op].setdefault(e["args"]["step"], []).append(e)
            parts.append(events)
        rounds = []
        for j, (l, r) in enumerate(zip(off["ranks"][0]["rounds"], warm["ranks"][0]["rounds"])):
            if any(l[k] != r[k] for k in ("proposed", "predictions", "emitted")):
                continue
            step = 1000+j
            times = []
            for events in parts:
                propose, = events["draft_propose"][step]
                commit, = events["draft_commit"][step]
                verify = events["joint_verify"][step]
                assert set(e["pid"] for e in verify) == set(range(1, 7))
                times.append(dict(begin_us=propose["ts"], end_us=commit["ts"]+commit["dur"],
                                  wall_ms=((commit["ts"]-propose["ts"])+commit["dur"])/1000,
                                  verification_envelope_ms=(max(e["ts"]+e["dur"] for e in verify)
                                                              - min(e["ts"] for e in verify))/1000))
            rounds.append(dict(step=step, candidates=len(l["proposed"]), emitted=l["emitted"],
                               off=times[0], warm=times[1], compression=times[0]["wall_ms"]/times[1]["wall_ms"]))
        first = next(x for x in rounds if x["candidates"] == int(mode[1:]))
        exact = parity(off["ranks"][0]["generated_token_ids"], warm["ranks"][0]["generated_token_ids"])
        pairs.append(dict(mode=mode, greedy_parity=exact, first_full_width_round=first,
                          decode_rate_ratio=warm["metrics"]["decode_tps"]/off["metrics"]["decode_tps"],
                          matched_rounds=rounds, trials=[off, warm]))
    save(out / "gate11_matched_trace_summary.json", dict(
        complete=len(pairs) == 2, pairs=pairs,
        round_definition="Draft rank 0 draft_propose start through draft_commit end for the first full-width "
                         "same protocol step with identical proposed, verified and delivered IDs. Ratio off/decode_only."))


def paired_fieller(x, y):
    assert len(x) == len(y)
    n = len(x)
    a, b = mean(x), mean(y)
    paired_cov = sum((i-a)*(j-b) for i, j in zip(x,y,strict=True))/(n-1)
    q = T95[n]**2/n
    aa = b*b-q*stdev(y)**2
    bb = -2*(a*b-q*paired_cov)
    cc = a*a-q*stdev(x)**2
    discriminant = bb*bb-4*aa*cc
    interval = None
    if aa > 0 and discriminant >= 0:
        r = math.sqrt(discriminant)
        interval = [(-bb-r)/(2*aa), (-bb+r)/(2*aa)]
    logs = [math.log(i/j) for i, j in zip(x,y,strict=True)]
    log_result = summary(logs)
    return dict(ratio_of_means=a/b, fieller_ci95=interval,
                geometric_mean_paired_ratio=math.exp(mean(logs)),
                paired_log_t_ci95=[math.exp(i) for i in log_result["ci95"]], pairs=n)


def d(out):
    all_rows = checkpoint("D", "D_*.json")
    oracle = {(x["model"], x["tokens"], x["microbatch"]): x["tb7"]["token_ids"]
              for x in read(ROOT / "docs/gate10_long_context.json")["comparisons"]
              if x["tb7"]["status"] == "complete"}
    groups = []
    for length, width in ((2048, 32), (4096, 32), (8192, 32), (16384, 32), (16384, 128)):
        for model, n in (("q8", 3), ("moe", 5)):
            rows = [r for r in all_rows if r["status"] == "complete" and
                    (r["input_tokens"], r["options"]["microbatch_size"], r["model"]) == (length, width, model)]
            fabrics = {f: sorted((r for r in rows if r["fabric"] == f), key=lambda x: x["trial"])
                       for f in ("ready7", "tb7")}
            for r in rows:
                r["parity"] = parity(r["ranks"][0]["generated_token_ids"], oracle[model,length,width])
            ratios = None
            if all([r["trial"] for r in rr] == list(range(1, n+1)) for rr in fabrics.values()):
                ratios = paired_fieller(*[[r["metrics"]["ttft_ms"] for r in fabrics[f]] for f in ("tb7", "ready7")])
            groups.append(dict(model=model, input_tokens=length, microbatch_size=width, n=n,
                               tb4_over_gige=ratios,
                               parity_exact=sum(r["parity"]["equal"] == 16 for r in rows), parity_trials=len(rows),
                               **{f: stats_by(rr) for f,rr in fabrics.items()}))
    save(out / "gate11_long_context_multitrial.json", dict(
        complete=all(g["tb4_over_gige"] is not None for g in groups),
        method="Alternating-order adjacent repeat pairs. Primary ratio is arithmetic TB4/GigE mean TTFT, "
               "using paired Fieller 95% t intervals. Paired log-ratio t intervals are also provided.",
        configurations=groups, trials=all_rows))


def key(r):
    return r["model"], r["mode"]


def sequence(row):
    return row["ranks"][0]["generated_token_ids"]


NUMBER = r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
FINAL_NUMBERS = [
    ("gsm8k_delimiter", re.compile(r"####\s*\$?\s*(" + NUMBER + r")")),
    ("boxed", re.compile(r"\\boxed\{\s*\$?\s*(" + NUMBER + r")\s*\}")),
    ("answer_phrase", re.compile(r"\b(?:final answer|the answer|answer)\s*\**\s*(?:is|=|:)\s*\**\s*\$?\s*(" + NUMBER + r")", re.I)),
    ("standalone_number", re.compile(r"(?m)^\s*\$?\s*(" + NUMBER + r")\s*\.?\s*$")),
]


def gsm_score(prompt, trial):
    from decimal import Decimal
    text = trial["decoded_to_first_eos"]
    found = None
    rule = None
    for name, pat in FINAL_NUMBERS:
        matches = list(pat.finditer(text))
        if matches:
            if name == "standalone_number" and text[matches[-1].end():].strip():
                continue
            found = matches[-1][1].replace(",", "")
            rule = name
            break
    if found is None:
        sentences = re.split(r"(?<=[.!?])(?=\s|$)", text)
        for i in range(len(sentences)-1, -1, -1):
            sentence = sentences[i].strip()
            if not re.match(r"^(?:so|therefore|thus|hence|in total|in conclusion)\b", sentence, re.I):
                continue
            if not sentence.endswith((".", "!")):
                continue
            remainder = "".join(sentences[i+1:]).strip()
            next_question = re.match(r"^(?:question\b|problem\b|q:|how\b|what\b)", remainder, re.I)
            if remainder and not next_question:
                continue
            values = {n.replace(",", "") for n in re.findall(NUMBER, sentence)}
            if len(values) == 1:
                found = values.pop()
                rule = "single_number_concluding_sentence"
                break
    gold = prompt["gold_numeric_answer"].replace(",", "")
    return dict(answer=found, gold=gold, extraction=rule,
                correct=found is not None and Decimal(found) == Decimal(gold),
                first_eos_1based=trial["first_eos_1based"],
                cap_without_eos=trial["first_eos_1based"] is None)


def c(out):
    config = read(ROOT / "configs/public_bench40.json")
    prompts = config["prompts"]
    rows = checkpoint("C", "C_*.json")
    valid = [r for r in rows if r["status"] == "complete" and "decoded_text" in r]
    first = {i: {} for i in range(40)}
    clean_controls = []
    for r in valid:
        if r["label"].endswith("_clean"):
            clean_controls.append(r)
        elif r["trial"] == 1:
            first[r["prompt_index"]][key(r)] = r
    mx = ("moe", "pp")
    pp, tp = ("q8", "pp"), ("q8", "tp")
    pairs = [
        (("q8", "k4"), tp), (("q8", "k5"), tp), (("moe", "k3"), mx),
        (("moe", "adaptive"), mx), (("moe", "profile"), mx),
    ]
    timed = {i: dict(modes) for i, modes in first.items()}
    for clean in clean_controls:
        timed[clean["prompt_index"]][key(clean)] = clean
    metrics = []
    for dataset in [*dict.fromkeys(p["dataset"] for p in prompts), "all"]:
        for model, mode in (pp, tp, ("q8", "k4"), ("q8", "k5"), mx, ("moe", "profile"),
                            ("moe", "k3"), ("moe", "adaptive")):
            subset = [row[(model, mode)] for i, row in timed.items() if (model, mode) in row and
                      (dataset == "all" or prompts[i]["dataset"] == dataset)]
            if not subset:
                continue
            baseline = pp if model == "q8" else mx
            peer = tp if model == "q8" and mode in ("k4","k5") else baseline
            metrics.append(dict(dataset=dataset, model=model, mode=mode, n=len(subset), metrics=stats_by(subset),
                speedup_vs_model_pp7=sum(timed[r["prompt_index"]][baseline]["ranks"][0]["decode_s"] for r in subset
                                         if baseline in timed[r["prompt_index"]]) /
                                     sum(r["ranks"][0]["decode_s"] for r in subset if baseline in timed[r["prompt_index"]])
                                     if any(baseline in timed[r["prompt_index"]] for r in subset) else None,
                speedup_vs_target=sum(timed[r["prompt_index"]][peer]["ranks"][0]["decode_s"] for r in subset
                                      if peer in timed[r["prompt_index"]]) /
                                  sum(r["ranks"][0]["decode_s"] for r in subset if peer in timed[r["prompt_index"]])
                                  if any(peer in timed[r["prompt_index"]] for r in subset) else None))
    profile_pairs = [(v[mx], v[("moe","profile")]) for v in first.values() if mx in v and ("moe","profile") in v]
    profile_overhead = {
        field: 100*(sum(p["ranks"][0][field] for _,p in profile_pairs) /
                    sum(u["ranks"][0][field] for u,_ in profile_pairs) - 1)
        for field in ("ttft_s", "decode_s", "elapsed_s")
    } if profile_pairs else {}
    if profile_pairs:
        profile_overhead["decode_throughput_loss"] = 100*(
            1 - sum(u["ranks"][0]["decode_s"] for u,_ in profile_pairs) /
            sum(p["ranks"][0]["decode_s"] for _,p in profile_pairs)
        )
    for primary, ref in pairs:
        for modes in first.values():
            if primary in modes and ref in modes:
                modes[primary]["within_target_parity"] = parity(sequence(modes[primary]), sequence(modes[ref]))
    spec_parities = [{"model": primary[0], "mode": primary[1],
                      "exact_prompts": sum(1 for p in first.values() if primary in p and
                                           p[primary].get("within_target_parity", {}).get("equal") == 128),
                      "compared_prompts": sum(1 for p in first.values() if primary in p and ref in p)}
                     for primary,ref in pairs]

    runtime_fields = ("ttft_s", "decode_s", "request_to_last_token_s")
    variance = []
    for primary, _ in pairs[:4]:
        item = {"model": primary[0], "mode": primary[1], "metrics": {}}
        indices = [i for i,p in enumerate(prompts) if p["category_index"] < 2]
        rgroups = {i: sorted((r for r in valid if r["prompt_index"] == i and key(r) == primary),
                             key=lambda r: r["trial"]) for i in indices}
        rgroups = {i: x for i,x in rgroups.items() if [r["trial"] for r in x] == [1,2,3]}
        if not rgroups:
            continue

        def time_for(r, field):
            head = r["ranks"][0]
            return head["ttft_s"] + head["decode_s"] if field == "request_to_last_token_s" else head[field]

        for field in runtime_fields:
            per_prompt = {i: [time_for(r,field) for r in rr] for i,rr in rgroups.items()}
            within_sd = {i: stdev(x) for i,x in per_prompt.items()}
            within_mean = {i: mean(x) for i,x in per_prompt.items()}
            cv = {i: 100*within_sd[i]/within_mean[i] for i in per_prompt}
            first_trials = [time_for(r[primary],field) for r in first.values() if primary in r]
            sample_sd = stdev(within_mean.values()) if len(within_mean) > 1 else None
            within_var = mean(x*x for x in within_sd.values())
            item["metrics"][field] = dict(
                within_prompt_mean_cv_pct=mean(cv.values()), within_prompt_cv_pct=cv,
                mean_within_prompt_variance_s2=within_var, across_prompt_sample_sd_3trial_means_s=sample_sd,
                across_prompt_sample_sd_first_trial_s=stdev(first_trials) if len(first_trials)>1 else None,
                across_prompt_sd_mom_s=math.sqrt(max(0, sample_sd**2-within_var/3)) if sample_sd is not None else None,
                per_prompt_trial_s=per_prompt, first_trial_prompts=len(first_trials))
        item["repeated_prompt_count"] = len(rgroups)
        variance.append(item)

    repeated_output_parity = [
        {"prompt_index": r["prompt_index"], "model": r["model"], "mode": r["mode"], "trial": r["trial"],
         "parity": parity(sequence(r), sequence(first[r["prompt_index"]][key(r)]))}
        for r in valid if r["trial"] > 1 and key(r) in first[r["prompt_index"]]
    ]
    comparisons = []
    for r in clean_controls:
        i = r["prompt_index"]
        logged = first[i].get(key(r))
        if logged:
            comparisons.append(dict(prompt_index=i, mode=r["mode"],
                                    timing_delta_pct={k: 100*(logged["metrics"][k]/r["metrics"][k]-1)
                                                      for k in ("ttft_ms", "decode_tps")},
                                    parity=parity(sequence(r), sequence(logged))))
    save(out / "gate11_public40_results.json", dict(
        complete=len(valid) == 464, dataset_sizes=dict(Counter(p["dataset"] for p in prompts)),
        raw_runs=rows, per_dataset_and_mode=metrics, within_target_parity=spec_parities,
        moe_profiling_overhead_pct=profile_overhead, profiled_unprofiled_pairs=len(profile_pairs),
        within_and_across_prompt_variance=variance, logit_capture_paired_audit=comparisons,
        repeat_output_parity=repeated_output_parity,
        statistics={"q8_target_timing": "For the PP7 and TP targets, main timings use the separate, "
                                          "adjacent uninstrumented measurement for every prompt. "
                                          "Diagnostic token and logit records come from the paired instrumented request.",
                    "speedup": "total comparator decode time / total candidate decode time on matched prompts",
                    "variance": "CV uses sample SD / within-prompt mean. The adjusted 8-prompt SD removes the "
                                "mean within-prompt variance / 3 from the sample variance of per-prompt means."}))

    profiled = [row[("moe","profile")] for row in first.values() if ("moe","profile") in row]
    hist = []
    for r in profiled:
        entry = {"prompt_index": r["prompt_index"], "dataset": r["dataset"], "item_id": r["item_id"], "run_id": r["run_id"],
                 "output_parity": r.get("within_target_parity")}
        for stage, size in (("prefill", r["input_tokens"]), ("decode", 127)):
            layers = {int(i): values for lane in r["ranks"]
                      for i, values in lane.get(stage + "_histogram", {}).items()}
            assert set(layers) == set(range(40))
            assert all(len(v) == 256 and sum(v) == size*8 and min(v) >= 0 for v in layers.values())
            entry[stage] = [layers[i] for i in range(40)]
        entry["metrics"] = hist_metrics(entry["prefill"], entry["decode"])
        hist.append(entry)
    pooled = {}
    if hist:
        for stage in ("prefill", "decode"):
            pooled[stage] = [[sum(x[stage][i][j] for x in hist) for j in range(256)] for i in range(40)]
        pooled["metrics"] = hist_metrics(pooled["prefill"], pooled["decode"])
    save(out / "gate11_public40_moe_histograms.json", dict(
        complete=len(hist) == 40, per_prompt=hist, pooled=pooled,
        method="Native switch_mlp actual top-8 dispatches, 40 layers by 256 experts. "
               "Pool by layer/expert before ranking. Gini averages layers. Coverage weights dispatch counts."))

    qrows = []
    sandbox = selfcheck() if any(p["dataset"] == "HumanEval" and pp in first[i] and tp in first[i]
                                for i,p in enumerate(prompts)) else None
    for i, modes in first.items():
        if pp not in modes or tp not in modes:
            continue
        p = prompts[i]
        a, b = modes[pp], modes[tp]
        par = parity(sequence(a), sequence(b))
        q = {"prompt_index": i, "dataset": p["dataset"], "item_id": p["item_id"], "parity": par}
        if pos := par["first_difference_1based"]:
            q["first_divergence"] = {
                name: dict(zip(("top1_id", "top2_id", "margin"), r["ranks"][-1]["top2_logit_records"][pos-1], strict=True))
                for name,r in (("pp7",a), ("tp",b))
            }
        if p["dataset"] == "GSM8K":
            q["numeric_answer"] = {name: gsm_score(p, r) for name,r in (("pp7",a), ("tp",b))}
        if p["dataset"] == "HumanEval":
            q["functional_score"] = {
                name: evaluate(p, r["decoded_to_first_eos"], r["first_eos_1based"] is not None)
                for name,r in (("pp7",a), ("tp",b))
            }
        qrows.append(q)
    divs = [r for r in qrows if "first_divergence" in r]
    qsum = dict(exact_prompts=sum(r["parity"]["equal"] == 128 for r in qrows), prompts=len(qrows),
                exact_token_positions=sum(r["parity"]["equal"] for r in qrows), positions=128*len(qrows),
                first_divergence_margins={m: summary([r["first_divergence"][m]["margin"] for r in divs])
                                          for m in ("pp7","tp")} if divs else {},
                gsm8k={m: dict(counts=Counter(str(r["numeric_answer"][m]["correct"]) for r in qrows if "numeric_answer" in r),
                                cap_without_eos=sum(r["numeric_answer"][m]["cap_without_eos"] for r in qrows if "numeric_answer" in r),
                                extracted=sum(r["numeric_answer"][m]["answer"] is not None for r in qrows if "numeric_answer" in r),
                                unresolved_at_cap=sum(r["numeric_answer"][m]["cap_without_eos"] and
                                                      r["numeric_answer"][m]["answer"] is None
                                                      for r in qrows if "numeric_answer" in r))
                       for m in ("pp7","tp")},
                humaneval={m: Counter(r["functional_score"][m]["status"] for r in qrows if "functional_score" in r)
                           for m in ("pp7","tp")})
    save(out / "gate11_cross_topology_quality.json", dict(
        complete=len(qrows) == 40, results=qrows, summary=qsum, sandbox=sandbox,
        interpretation="First-divergence margins are evaluated on the common generated prefix. "
                       "Positional matches include coincidental agreement after divergence. "
                       "HumanEval decodes only through first EOS or the fixed 128-token cap."))


def integrate_samples(samples, windows):
    from bisect import bisect_right
    end_times = [x["utc"] for x in samples]
    watt_seconds = active_seconds = active_mhz_seconds = covered = expected = 0.
    for start, end in windows:
        expected += end-start
        left = max(1, bisect_right(end_times, start))
        for i in range(left, len(samples)):
            a, b = samples[i-1], samples[i]
            if a["utc"] >= end:
                break
            weight = min(end, b["utc"])-max(start, a["utc"])
            if weight <= 0:
                continue
            covered += weight
            watt_seconds += b["watts"]*weight
            active = b["active_ratio"]*weight
            active_seconds += active
            active_mhz_seconds += b["mhz"]*active
    if not covered or abs(expected-covered) > .003:
        raise ValueError(f"incomplete telemetry window: {expected=} {covered=}")
    return dict(active_mhz=active_mhz_seconds/active_seconds if active_seconds else None,
                active_residency_pct=100*active_seconds/covered, gpu_power_w=watt_seconds/covered,
                covered_s=covered)


def midranks(values):
    ranks = {}
    sorted_pairs = sorted((x,i) for i,x in enumerate(values))
    start = 0
    while start < len(sorted_pairs):
        stop = start+1
        while stop < len(sorted_pairs) and sorted_pairs[stop][0] == sorted_pairs[start][0]:
            stop += 1
        for _, i in sorted_pairs[start:stop]:
            ranks[i] = (start+1+stop)/2
        start = stop
    return [ranks[i] for i in range(len(sorted_pairs))]


def correlations(x,y):
    if len(x) < 2 or len(set(x)) < 2 or len(set(y)) < 2:
        return dict(n=len(x), pearson=None, spearman=None)
    return dict(n=len(x), pearson=correlation(x,y), spearman=correlation(midranks(x),midranks(y)))


def e(out):
    folder = RAW / "E"
    doc = read(folder / "full/checkpoint.json")
    samples = read(folder / "full/device_samples.json")
    result = {"complete": doc["status"] == "complete", "raw_runs": doc,
              "raw_device_samples": samples, "observer_calibration": read(folder / "observer_calibration.json"),
              "interval_probe": read(folder / "interval_probe.json")}
    result["effective_interval_ms"] = {
        node: summary([(b["utc"]-a["utc"])*1000 for a,b in zip(rows,rows[1:])]) for node,rows in samples.items()
    }
    conditions = []
    for node, lane in doc["lanes"].items():
        raw = [x for x in lane["samples"] if x["trial"] >= 0]
        for gap, active, rows in sorted({(x["gap_ms"], x["active"], x["rows"]) for x in raw}):
            group = [x for x in raw if (x["gap_ms"], x["active"], x["rows"]) == (gap, active, rows)]
            point = dict(node=node, gap_ms=gap, active=active, rows=rows, n=len(group))
            for metric in ("total_ms", "compute_ms", "allreduce_ms", "actual_idle_ms"):
                values = sorted(x[metric] for x in group)
                point[metric] = {"median": median(values), "p95": values[math.ceil(.95*len(values))-1]}
            point["cycle_metrics"] = integrate_samples(samples[node], [(x["start_utc"],x["end_utc"]) for x in group])
            point["forward_window_metrics"] = integrate_samples(
                samples[node], [(x["forward_start_utc"],x["end_utc"]) for x in group])
            conditions.append(point)
    corrs = []
    for node, rows, active in sorted({(x["node"], x["rows"], x["active"]) for x in conditions}):
        points = [x for x in conditions if (x["node"],x["rows"],x["active"]) == (node,rows,active)]
        zero = next(x for x in points if x["gap_ms"] == 0)
        for scope in ("cycle_metrics", "forward_window_metrics"):
            freq0 = zero[scope]["active_mhz"]
            med0 = zero["total_ms"]["median"]
            if freq0 is None:
                continue
            xy = [{"gap_ms": x["gap_ms"], "frequency_drop_mhz": freq0-x[scope]["active_mhz"],
                   "latency_inflation_pct": 100*(x["total_ms"]["median"]/med0-1)}
                  for x in points if x[scope]["active_mhz"] is not None]
            corrs.append(dict(node=node, rows=rows, active=active, scope=scope, frequency_baseline_mhz=freq0,
                              latency_baseline_ms=med0, points=xy, **correlations(
                                  [r["frequency_drop_mhz"] for r in xy], [r["latency_inflation_pct"] for r in xy])))
    result.update(conditions=conditions, correlations=corrs,
                  method="End-stamped hardware-counter samples apportioned by overlap. Active MHz weighted by "
                         "estimated GPU-active seconds. Correlations use the 12 designed gap medians, "
                         "computed separately by lane, T and keep-warm state. 100 ms-class windows do not localize "
                         "a sub-window hardware clock transition.")
    save(out / "gate11_dvfs_freq_sweep.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("parts", nargs="+", choices=["A", "stock", "B", "C", "D", "E"])
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for part in args.parts:
        {"A": a, "stock": stock, "B": b, "C": c, "D": d, "E": e}[part](args.out)
