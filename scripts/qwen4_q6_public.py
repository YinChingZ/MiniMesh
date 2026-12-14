"""Prepare and summarize the paired Qwen4 public benchmark."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from minimesh.studio.qwen4_prompt import load_tokenizer
from scripts.gate11.gate11_humaneval import evaluate, selfcheck
from scripts.qwen4_q2_results import jsonl
from scripts.qwen4_q4_results import measure
from scripts.qwen4_q4r_audit import cases_for, compare, write


DATASETS = ("HumanEval", "GSM8K", "MT-Bench", "CNN/DailyMail")


def read(path):
    return json.loads(path.read_text())


def prepare(index, tokenizer_dir, output):
    tokenizer = load_tokenizer(tokenizer_dir)
    prompts = read(index)["prompts"]
    groups = {name: [row for row in prompts if row["dataset"] == name] for name in DATASETS}
    if len(prompts) != 16 or any(len(rows) != 4 for rows in groups.values()):
        raise ValueError("expected exactly four prompts per dataset")

    def trial(prompt, phase):
        body = prompt["text"]
        if prompt["dataset"] == "HumanEval":
            message = "Continue this Python function by writing its body only.\n\n" + body
        else:
            message = body
        ids = tokenizer.apply_chat_template([dict(role="user", content=message)],
                                            tokenize=True, add_generation_prompt=True,
                                            reasoning_effort="off")
        if prompt["dataset"] == "HumanEval":
            ids.extend(tokenizer.encode(body, add_special_tokens=False))
        return dict(name=f'{prompt["dataset"]}:{prompt["item_id"]}', ids=ids, generate=128,
                    phase=phase, dataset=prompt["dataset"], item_id=prompt["item_id"],
                    reasoning_effort="off")

    rows = [trial(prompts[-1], "warmup"), *(trial(row, "warm") for row in prompts)]
    write(output, dict(trials=rows, temperature=0, chunk=4096, observe_system_io=True,
                       prompt_source="configs/public_bench16.json"))


def summarize(base_run, spec_run, config, reference, index, human_tests, tokenizer_dir):
    from scripts.qwen4_q6_model_tables import saturation

    inputs = {row["name"]: row for row in read(config)["trials"] if row["phase"] == "warm"}
    base, spec = [
        {row["name"]: row for row in measure(run)["trials"] if row["requested_cache_phase"] == "warm"}
        for run in (base_run, spec_run)
    ]
    if base.keys() != spec.keys() or spec.keys() != inputs.keys() or len(inputs) != 16:
        raise ValueError("the two configurations must measure the same 16 prompts")
    cases = cases_for(spec_run, config, formal_only=True)
    stock = {row["trial"]: row for row in compare(spec_run, cases, read(reference), check_logits=False)}
    if stock.keys() != spec.keys():
        raise ValueError("missing same-shape stock replay")
    rows = {}
    for name in inputs:
        left, right = base[name], spec[name]
        matches = sum(a == b for a, b in zip(left["token_ids"], right["token_ids"], strict=True))
        if len(left["token_ids"]) != 128:
            raise ValueError(f"incorrect generation budget at {name}")
        rows[name] = dict(dataset=inputs[name]["dataset"], item_id=inputs[name]["item_id"],
                          same_shape=stock[name], cross_kernel_matched=matches)

    summaries = {}
    for dataset in (*DATASETS, "All 16"):
        names = [name for name in inputs if dataset in ("All 16", inputs[name]["dataset"])]
        configs = []
        for reports in (base, spec):
            trials = [reports[name] for name in names]
            metrics = {}
            for key in ("decode_tok_s", "ttft_seconds"):
                values = [row[key] for row in trials]
                metrics[key] = dict(mean=mean(values), across_prompt_sample_sd=stdev(values))
            configs.append(dict(**metrics, **saturation(trials),
                                swapout_bytes_by_rank={node: sum(row["rank_memory_power"][node]["swapout_delta_bytes"]
                                                               for row in trials)
                                                       for node in trials[0]["rank_memory_power"]},
                                peak_wired_MiB_by_rank={node: max(row["rank_memory_power"][node]["peak_wired_MiB"]
                                                                for row in trials)
                                                       for node in trials[0]["rank_memory_power"]}))
        times = [sum(sum(reports[name]["decode_seconds"]) for name in names) for reports in (base, spec)]
        summaries[dataset] = dict(n=len(names), k0=configs[0], k2=configs[1], decode_seconds=times,
                                  aggregate_decode_speedup=times[0] / times[1],
                                  mean_acceptance_rate=mean(
                                      sum(round_["accepted"] for round_ in spec[name]["mtp_rounds"]) /
                                      sum(len(round_["proposal"]) - 1 for round_ in spec[name]["mtp_rounds"])
                                      for name in names
                                  ),
                                  stock_exact_prompts=sum(rows[name]["same_shape"]["matched"] == 128 for name in names),
                                  cross_kernel_matched=sum(rows[name]["cross_kernel_matched"] for name in names))

    tokenizer = load_tokenizer(tokenizer_dir)
    eos = set(read(tokenizer_dir / "generation_config.json")["eos_token_id"])
    tests = {row["task_id"]: row for row in map(json.loads, human_tests.read_text().splitlines())}
    controls = selfcheck()
    outcomes = {}
    for prompt in read(index)["prompts"]:
        if prompt["dataset"] != "HumanEval":
            continue
        test = tests[prompt["item_id"]]
        if test["prompt"] != prompt["text"]:
            raise ValueError(f'HumanEval fixture prompt differs for {prompt["item_id"]}')
        name = f'HumanEval:{prompt["item_id"]}'
        outcomes[name] = {}
        for mode, reports in (("k0", base), ("k2", spec)):
            ids = reports[name]["token_ids"]
            first_eos = next((i for i, token in enumerate(ids) if token in eos), len(ids))
            completion = tokenizer.decode(ids[:first_eos], clean_up_tokenization_spaces=False)
            outcome = evaluate(dict(text=prompt["text"], entry_point=test["entry_point"], test=test["test"]),
                               completion, first_eos != len(ids))
            outcomes[name][mode] = outcome
        outcomes[name]["pass_fail_equal"] = len({item["status"] == "pass"
                                                 for item in outcomes[name].values()}) == 1
    whole_run_swapout = {}
    for mode, run in (("k0", base_run), ("k2", spec_run)):
        nodes = {}
        for source in sorted(run.glob("mini*/memory.jsonl")):
            samples = jsonl(source)
            nodes[source.parent.name] = samples[-1]["swapout_bytes"] - samples[0]["swapout_bytes"]
        if len(nodes) != 7:
            raise ValueError(f"missing fleet memory telemetry for {mode}")
        whole_run_swapout[mode] = nodes
    return dict(
        same_shape_stock_pass=all(row["matched"] == row["tokens"] == 128 and
                                  row["matching_stock_decisions"] == row["rounds"] for row in stock.values()),
        whole_run_swapout_bytes_by_rank=whole_run_swapout,
        zero_swapout=all(value == 0 for nodes in whole_run_swapout.values() for value in nodes.values()),
        summary=summaries, prompts=rows, humaneval=dict(controls=controls, cases=outcomes, passed={
            mode: sum(row[mode]["status"] == "pass" for row in outcomes.values()) for mode in ("k0", "k2")
        }),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for name, fields in (
        ("prepare", ("index", "tokenizer", "output")),
        ("summarize", ("base", "spec", "config", "reference", "index", "human_tests", "tokenizer", "output")),
    ):
        command = commands.add_parser(name)
        for field in fields:
            command.add_argument(field, type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.index, args.tokenizer, args.output)
    else:
        write(args.output, summarize(args.base, args.spec, args.config, args.reference,
                                     args.index, args.human_tests, args.tokenizer))


if __name__ == "__main__":
    main()
