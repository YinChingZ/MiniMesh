"""Run a seven-node one-hop TP2 x PP3 trial or a common-prefix diagnostic replay."""
import argparse
import gzip
import json
import shutil
from pathlib import Path

from minimesh.runtime.launcher import run_case
from scripts.run_gate3_cluster import ROOT, MODELS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("base", "k3", "k4", "k5", "replay", "reference"))
    parser.add_argument("trial", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline-trial", type=int, default=1, help="non-speculative trial in this output directory")
    parser.add_argument("--oracle-file", default="/tmp/minimesh-gate8c-pp7-oracle.f32")
    parser.add_argument("--gate", choices=("8c", "8d"), default="8c")
    parser.add_argument("--gpu-keepwarm-phase", choices=("off", "all", "decode_only"),
                        help="override the historical Gate 8C/8D target GPU policy")
    args = parser.parse_args()
    prefix = f"gate{args.gate}_q8_direct"
    args.output.mkdir(exist_ok=True, parents=True)
    historical = json.loads((ROOT / "docs/GATE6_MEASUREMENTS.json").read_text())["runs"]["q8_pp7"][0]
    ref = json.loads((ROOT / "docs/GATE5_MEASUREMENTS.json").read_text())["models"]["q8"]
    assert len(ref["prompt_ids"]) == 509 and ref["reference_ids"] == historical["generated_ids"]
    options = dict(model_engine="mlx_lm", prompt_token_ids=ref["prompt_ids"], decode_tokens=64,
                   microbatch_size=64, prefill_last_only=True, one_hop_ring=True,
                   layer_ranges=[[0, 21], [21, 42], [42, 64]], warmup_spec_rounds=1)
    fleet = json.loads((ROOT/"configs/cluster_tb7.json").read_text())
    by_name = {n["alias"]: i for i, n in enumerate(fleet["nodes"])}
    addresses = [None] * len(by_name)
    for edge in fleet["links"]:
        ranks = sorted(by_name[v["node"]] for v in edge)
        if ranks[0] % 2 and ranks[1] == ranks[0] + 1:
            for end in edge:
                addresses[by_name[end["node"]]] = end["address"].split("/")[0]
    if any(ip is None for ip in addresses[1:]):
        raise ValueError("target pair missing a physical link")
    options["tp_addresses"] = addresses
    if args.gpu_keepwarm_phase is not None:
        options["gpu_keepwarm_phase"] = args.gpu_keepwarm_phase
    elif args.gate == "8d":
        options["tp_warm_wait"] = True
    case = "qwen35_tp_ring"
    if args.mode.startswith("k"):
        options.update(draft_model_dir=str(MODELS/"small"), draft_depth=int(args.mode[1:]),
                       joint_verify=True, ring_joint=True)
        baseline = json.loads((args.output/f"{prefix}_base_t{args.baseline_trial}.json").read_text())["ranks"][0]["generated_token_ids"]
    if args.mode == "replay":
        options.update(teacher_ids=ref["reference_ids"], oracle_file=args.oracle_file)
    if args.mode == "reference":
        case = "pp_overlap_bf16"
        options.update(layer_ranges=historical["ranges"], tail_logit_file=args.oracle_file, warmup_spec_rounds=0)
    label = f"{prefix}_{args.mode}_t{args.trial}"
    trace = ROOT/"traces"/(label+".perfetto.json")
    packed = Path(str(trace)+".gz")
    dest = args.output/(label+".json")
    if any(p.exists() for p in (dest, trace, packed)):
        raise FileExistsError(label)
    result = run_case(case, 7, {f"mini{i:02}":str(MODELS/"q8") for i in range(1, 8)}, mode="cluster",
                      fleet_config=ROOT/"configs/cluster_tb7.json", trace_path=trace, options=options,
                      heartbeat_timeout=120, workload_timeout=3600)
    ranks = [v["result"] for v in result]
    for rank, fragment in enumerate(result):
        for e in fragment["snapshot"]["events"]:
            if e["name"] in ("net_send", "net_recv"):
                delta = (rank - e["args"]["peer"]) % len(ranks)
                if delta not in (1, len(ranks)-1):
                    raise RuntimeError(f"nonadjacent peer in {e}")
    with trace.open("rb") as src, gzip.open(packed,"wb",compresslevel=4) as dst:
        shutil.copyfileobj(src,dst)
    trace.unlink()
    ids = ranks[0]["generated_token_ids"]
    cross = [i+1 for i,(a,b) in enumerate(zip(ids,ref["reference_ids"],strict=True)) if a != b]
    record = dict(mode=args.mode,trial=args.trial,run_id=result[0]["run_id"],source_sha256=result[0]["source_sha256"],
                  ranks=ranks,options=options,cross_agreement=len(ids)-len(cross),cross_first=next(iter(cross),None),
                  trace=str(packed.relative_to(ROOT)))
    if args.mode.startswith("k"):
        record["same_topology_agreement"] = sum(a==b for a,b in zip(ids,baseline,strict=True))
    dest.write_text(json.dumps(record,separators=(",",":")))
    if args.mode.startswith("k") and record["same_topology_agreement"] != 64:
        raise RuntimeError(f"same-topology mismatch: {record['same_topology_agreement']}/64")
    if (args.mode == "reference" or args.gate == "8d") and cross:
        raise RuntimeError(f"{label} did not reproduce Gate 6")
    print(label, "TTFT",ranks[0]["ttft_s"],"decode",63/ranks[0]["decode_s"], "cross",record["cross_agreement"],
          "same",record.get("same_topology_agreement"), flush=True)


if __name__ == "__main__":
    main()
