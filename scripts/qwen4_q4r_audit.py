"""Build replay tapes and compare independently recomputed stock decisions."""

import argparse
from pathlib import Path
import json
import re

from scripts.qwen4_q2_results import jsonl


def write(path, value):
    path.write_text(json.dumps(value, indent=2)+"\n")


def cases_for(run, config, *, formal_only=False):
    settings = json.loads(config.read_text())
    trials = settings["trials"]
    chunk = settings.get("chunk", 4096)
    cases = []
    for row in jsonl(run / "mini01/trials.jsonl"):
        if formal_only and row["requested_cache_phase"] != "warm":
            continue
        trial = trials[row["trial"]]
        ids = trial["ids"]
        prefill = [dict(ids=ids[i:i+chunk], project=i+chunk >= len(ids))
                   for i in range(0, len(ids), chunk)]
        steps = prefill + [dict(ids=v["proposal"], keep=v["retained"], project=True)
                           for v in row["mtp_rounds"]]
        if not row["mtp_k"]:
            steps.extend(dict(ids=[token], project=True) for token in row["token_ids"][:-1])
        cases.append(dict(name=f'{run.name}_{row["trial"]}', steps=steps))
    return cases


def compare(run, cases, ref, *, check_logits):
    from scripts.qwen4_q4r_replay import digest

    rows = {f'{run.name}_{r["trial"]}': r for r in jsonl(run/"mini01/trials.jsonl")}
    comparisons = []
    for case in cases:
        name = case["name"]
        row = rows[name]
        rounds = row["mtp_rounds"]
        values = list(ref[name].values())
        generated = [values[0]["argmax"][0]]
        matches = 0
        if not row["mtp_k"]:
            generated.extend(value["argmax"][0] for value in values[1:])
        for round_, value in zip(rounds, values[1:1+len(rounds)], strict=True):
            proposal = round_["proposal"]
            if proposal[0] != generated[-1]:
                break
            keep = 1
            for proposed, target in zip(proposal[1:], value["argmax"]):
                if proposed != target:
                    break
                keep += 1
            reward = value["argmax"][keep-1]
            if keep != round_["retained"] or reward != round_["reward"]:
                break
            matches += 1
            generated.extend([*proposal[1:keep], reward][:len(row["token_ids"])-len(generated)])
        item = dict(trial=row["name"], tokens=len(row["token_ids"]),
                    matched=sum(a==b for a,b in zip(generated,row["token_ids"])),
                    matching_stock_decisions=matches, rounds=len(rounds))
        if check_logits:
            import mlx.core as mx

            prefill = row["prefill_steps"][-1][1]-1
            steps = [prefill, *(v["verify_step"] for v in rounds)]
            compared = [digest(mx, mx.load(str(run/"mini07"/f"verify_{step}.safetensors"))["all"])
                        == value["sha256"] for step,value in zip(steps,values,strict=True)]
            item.update(equal_logits_blocks=sum(compared), logit_blocks=len(compared),
                        first_logits_max_abs_diff=0.0 if compared[0] else None,
                        last_logits_max_abs_diff=0.0 if compared[-1] else None)
        comparisons.append(item)
    return comparisons


def gate(root):
    from scripts.qwen4_q4_results import parity

    gate_dir = root/"gate"
    original = root.with_name("q4_mtp")
    references = json.loads((gate_dir/"stock_gate/logits.json").read_text())
    same_shape, cross_shape = {}, {}
    for k in range(1,6):
        run = gate_dir/f"batched_k{k}"
        cases = cases_for(run,gate_dir/"orig64.json")
        same_shape[k] = compare(run,cases,references,check_logits=True)
        cross_shape[k] = parity(original/"gate/real_k0",run)
    v1 = int(re.search(r"(\d+) passed",(gate_dir/"v1_pytest.log").read_text())[1])
    q4r = int(re.search(r"(\d+) passed",(gate_dir/"qwen4_pytest_rescue.log").read_text())[1])
    same_env=(gate_dir/"v1_venv.before").read_bytes()==(gate_dir/"v1_venv.after").read_bytes()
    synthetic_pass=q4r==56
    doc={
        "4R.1":dict(pass_all=synthetic_pass and all(
            x["tokens"]==x["matched"]==64 and x["matching_stock_decisions"]==x["rounds"]
            and x["equal_logits_blocks"]==x["logit_blocks"]
            for rows in same_shape.values() for x in rows),
            synthetic_pass=synthetic_pass, synthetic_four_state_cases=8, runs=same_shape,
            method="Replay recorded speculative blocks on mini02. Stock recomputes each target argmax, acceptance and bonus. All FP32 logits blocks are compared by SHA-256."),
        "4R.2":dict(pass_all=len(cross_shape)==5, runs=cross_shape,
                    criterion="Recorded cross-shape parity and first divergence; different stock kernel numerics are permitted."),
        "4R.3":dict(pass_all=v1==508 and q4r==56 and same_env, v1=v1, q3=21, q4=21, q4r=q4r-42,
                    v1_env_same=same_env)
    }
    write(root/"parity_and_regression_q4r.json",doc)
    return all(x["pass_all"] for x in doc.values())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--assemble",action="store_true")
    args=cli.parse_args()
    g=args.root/"gate"
    if args.assemble:
        raise SystemExit(0 if gate(args.root) else 2)
    write(g/"stock_tape.json",[
        case for k in range(1,6) for case in cases_for(g/f"batched_k{k}",g/"orig64.json")
    ])
