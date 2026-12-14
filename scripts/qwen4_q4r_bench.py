"""Run the guarded Q4-R benchmark matrix after both stock parity gates."""

import argparse
import json
from pathlib import Path

from scripts.qwen4_q2_fleet_run import run
from scripts.qwen4_q4_bench import prompts, warm_trials
from scripts.qwen4_q4r_audit import cases_for, write
from scripts.qwen4_q4_results import measure, summarize
from scripts.qwen4_q2_results import jsonl


def formal(group):
    return [r for r in group["trials"] if r["requested_cache_phase"] == "warm"]


def match(rows, baseline):
    lookup = {r["name"]:r["token_ids"] for r in baseline}
    for row in rows:
        pairs = list(zip(row["token_ids"],lookup[row["name"]],strict=True))
        row["pp7_matched"] = sum(a==b for a,b in pairs)
        row["first_pp7_divergence_1_based"] = next((i for i,(a,b) in enumerate(pairs,1) if a!=b),None)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--stages",type=Path,required=True)
    cli.add_argument("--tokenizer",type=Path,required=True)
    args=cli.parse_args()
    root=args.output
    old=root.with_name("q4_mtp")
    gate=json.loads((root/"parity_and_regression_q4r.json").read_text())
    if not all(gate[k]["pass_all"] for k in ("4R.1","4R.2","4R.3")):
        raise SystemExit("Q4-R parity gate failed")
    inputs=prompts(root,args.tokenizer,Path("configs/paper_prompts.json"))
    runtime=root/"runtime"
    ports=iter(range(49200,49300))
    (root/"inputs").mkdir(exist_ok=True)

    def group(name, config, k, plane="tb4", *, reduce=True):
        source=root/"inputs"/f"{name}.json"
        target=root/"raw"/name
        write(source,config)
        if not run(Path("configs/cluster_tb7.json"),plane,args.stages,source,next(ports),
                   target,runtime,mtp_k=k,q4_guard=True,verify_mode="batched"):
            raise RuntimeError(f"formal Q4-R group aborted: {name}")
        power=root/"macmon_power"/name
        power.mkdir(parents=True)
        for node in sorted(target.glob("mini??")):
            (power/f"{node.name}.jsonl").hardlink_to(node/"macmon.jsonl")
        if reduce:
            return dict(measure(target),plane=plane,k=k)
        return target

    baseline=json.loads((old/"bench_orig64_k_sweep.json").read_text())["runs"]
    sweep=[]
    path=root/"bench_orig64_k_sweep_q4r.json"
    for k in range(6):
        data=group(f"rescue_a_k{k}",dict(trials=warm_trials([inputs["original"]],3),temperature=0,
                                        observe_ple=True),k)
        trials=formal(data)
        match(trials,formal(sweep[0]) if sweep else trials)
        metrics=summarize(trials)
        tps=metrics["decode_tok_s"]["median"]
        serial=baseline[k]["formal_summary"]["decode_tok_s"]["median"]
        metrics.update(speedup=tps/(sweep[0]["formal_summary"]["decode_tok_s"]["median"] if sweep else tps),
                       serial_tps=serial, rescue_over_serial=tps/serial)
        data["formal_summary"]=metrics
        sweep.append(data)
        write(path,dict(status="running",runs=sweep))
    k_star=max(range(1,6),key=lambda k:sweep[k]["formal_summary"]["decode_tok_s"]["median"])
    write(path,dict(status="measured",k_star=k_star,runs=sweep))

    paper=[]
    tapes=[]
    path=root/"bench_paper4_128tok_q4r.json"
    for k in dict.fromkeys((0,k_star) if k_star in (1,3) else (0,k_star,1)):
        name=f"rescue_b_k{k}"
        data=group(name,dict(trials=warm_trials(inputs["domains"],1),temperature=0,observe_ple=True),k)
        rows=formal(data)
        match(rows,formal(paper[0]) if paper else rows)
        for row in rows:
            base=next(x for x in (formal(paper[0]) if paper else rows) if x["name"]==row["name"])
            row["summary"]=summarize([row])
            row["speedup"]=row["decode_tok_s"]/base["decode_tok_s"]
            if row["name"]=="orig_high":
                ids=row["token_ids"]
                row["generated_think_tokens"]=ids.index(248069) if 248069 in ids else len(ids)
        paper.append(data)
        if k:
            tapes.extend(cases_for(Path(data["raw_path"]),root/"inputs"/f"{name}.json",formal_only=True))
        write(path,dict(status="awaiting_stock_replay",k_star=k_star,runs=paper))
    write(root/"gate/paper_stock_tape.json",tapes)

    networks=[]
    for plane in ("tb4","gige"):
        data=group(f"rescue_c_{plane}_k{k_star}",dict(trials=warm_trials([inputs["original"]],3),
                                                     temperature=0,observe_ple=True),k_star,plane)
        match(formal(data),formal(sweep[0]))
        data["formal_summary"]=summarize(formal(data))
        networks.append(data)
    multiturn=json.loads((old/"gate/multiturn.json").read_text())
    l1=group(f"rescue_l1_k{k_star}",multiturn,k_star,reduce=False)
    rows=jsonl(l1/"mini01/trials.jsonl")
    lookup={r["name"]:r for r in rows}
    l1_results=[]
    for warm in (row for row in rows if row["name"].endswith("_tail_hit")):
        cold=lookup[warm["name"].replace("_tail_hit","_cold")]
        aligned=list(zip(cold["token_ids"],warm["token_ids"],strict=True))
        l1_results.append(dict(trial=warm["name"],reused_tokens=warm["reused_tokens"],
                               tokens=len(aligned),matched=sum(a==b for a,b in aligned),
                               cold_ttft_seconds=cold["ttft_seconds"],warm_ttft_seconds=warm["ttft_seconds"]))
    write(root/"bench_tb4_vs_gige_and_l1_q4r.json",
          dict(status="measured",k_star=k_star,runs=networks,l1=l1_results))


if __name__=="__main__":
    main()
