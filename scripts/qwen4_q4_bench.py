"""Run the gated Repo B Q4 TB4/GigE benchmark matrix."""

import argparse
from importlib import import_module
import json
from pathlib import Path
import sys
from types import ModuleType

from scripts.qwen4_q2_fleet_run import run
from scripts.qwen4_q4_results import measure, summarize


def write(path, values):
    path.write_text(json.dumps(values, indent=2) + "\n")


def prompts(root, tokenizer_path, paper):
    package = ModuleType("qwen4_bench_tokenizer")
    package.__path__ = [str(tokenizer_path.resolve())]
    sys.modules[package.__name__] = package
    module = import_module(f"{package.__name__}.tokenization_qwen4")
    tokenizer = module.Qwen4Tokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    archived = json.loads((root / "gate/orig64.json").read_text())
    original = archived["trials"][0]["ids"]
    domains = [dict(name="orig", ids=original, generate=128, reasoning_effort="off")]
    for name, row in json.loads(paper.read_text()).items():
        ids = tokenizer.apply_chat_template([dict(role="user", content=row["text"])],
                                            tokenize=True, add_generation_prompt=True,
                                            reasoning_effort="off")
        domains.append(dict(name=name, ids=ids, generate=128, reasoning_effort="off"))
    domains.append(dict(archived["trials"][1], name="orig_high", generate=128))
    return dict(domains=domains, original=dict(domains[0], generate=64))


def warm_trials(cases, repetitions):
    return [dict(case, phase="warmup" if i == 0 else "warm",
                 repetition=i) for case in cases for i in range(repetitions + 1)]


def compare_tokens(groups, reference):
    expected = {row["name"]: row["token_ids"] for row in reference}
    for trial in groups:
        pairs = list(zip(trial["token_ids"], expected[trial["name"]], strict=True))
        trial["pp7_matched"] = sum(a == b for a, b in pairs)
        trial["first_pp7_divergence_1_based"] = next(
            (i for i, (left, right) in enumerate(pairs, 1) if left != right), None,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--stages", type=Path, required=True)
    parser.add_argument("--cluster", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--paper-prompts", type=Path, default=Path("configs/paper_prompts.json"))
    parser.add_argument("--port-base", type=int, default=48900)
    args = parser.parse_args()
    root = args.output
    audit = json.loads((root / "mtp_parity_and_ssr_audit.json").read_text())
    if not audit["preflight_pass"] or not all(audit[key]["pass"] for key in ("4.1", "4.2", "4.3")):
        raise SystemExit("Q4 correctness gate failed. Formal trials were not started.")
    inputs = prompts(root, args.tokenizer, args.paper_prompts)
    port = args.port_base

    def group(name, cases, repetitions, k, plane):
        nonlocal port
        config = root / "inputs" / f"{name}.json"
        config.parent.mkdir(exist_ok=True)
        raw = root / "raw" / name
        write(config, {"temperature": 0, "observe_ple": True,
                       "trials": warm_trials(cases, repetitions)})
        if not run(args.cluster, plane, args.stages, config, port, raw, args.runtime,
                   mtp_k=k, q4_guard=True, verify_mode="serial"):
            raise RuntimeError(f"Q4 group aborted: {name}. See per-rank raw logs in {raw}")
        port += 1
        power_dir = root / "macmon_power" / name
        power_dir.mkdir(parents=True)
        for node in sorted(raw.glob("mini??")):
            (power_dir / f"{node.name}.jsonl").hardlink_to(node / "macmon.jsonl")
        data = measure(raw)
        data.update(k=k, plane=plane)
        return data

    def formal(data):
        return [row for row in data["trials"] if row["requested_cache_phase"] == "warm"]

    def summary(data):
        data["formal_summary"] = summarize(formal(data))
        return data["formal_summary"]

    sweep = []
    for k in range(6):
        data = group(f"a_tb4_k{k}", [inputs["original"]], 3, k, "tb4")
        compare_tokens(formal(data), formal(sweep[0]) if sweep else formal(data))
        summary(data)
        sweep.append(data)
        write(root / "bench_orig64_k_sweep.json", {"status": "running", "runs": sweep})
    base = sweep[0]["formal_summary"]["decode_tok_s"]["median"]
    for data in sweep:
        report = data["formal_summary"]
        report["speedup"] = report["decode_tok_s"]["median"] / base
    k_star = max(
        (d["k"] for d in sweep[1:] if all(t["pp7_matched"] == 64 for t in formal(d))),
        key=lambda k: sweep[k]["formal_summary"]["decode_tok_s"]["median"],
    )
    write(root / "bench_orig64_k_sweep.json", {"status": "measured", "k_star": k_star, "runs": sweep})

    paper = []
    for k in dict.fromkeys((0, k_star, 3)):
        data = group(f"b_tb4_k{k}", inputs["domains"], 1, k, "tb4")
        compare_tokens(formal(data), formal(paper[0]) if paper else formal(data))
        for trial in formal(data):
            trial["summary"] = summarize([trial])
            ref = next(x for x in formal(paper[0] if paper else data) if x["name"] == trial["name"])
            trial["summary"]["speedup"] = trial["decode_tok_s"] / ref["decode_tok_s"]
        paper.append(data)
        write(root / "bench_paper4_128tok.json", {"status": "running", "k_star": k_star, "runs": paper})
    write(root / "bench_paper4_128tok.json", {"status": "measured", "k_star": k_star, "runs": paper})

    network = []
    for plane in ("gige", "tb4"):
        data = group(f"c_{plane}_k{k_star}", [inputs["original"]], 3, k_star, plane)
        compare_tokens(formal(data), formal(sweep[0]))
        summary(data)
        network.append(data)
    write(root / "bench_mtp_tb4_vs_gige.json", {
        "status": "measured", "k_star": k_star, "runs": list(reversed(network)),
    })


if __name__ == "__main__":
    main()
