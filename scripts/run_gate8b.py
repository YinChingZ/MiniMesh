"""Run one calibrated Gate 8B trial. Keep per-rank measurements and the compressed trace."""
import os
import argparse
import gzip
import json
import shutil
import subprocess
from pathlib import Path

from minimesh.runtime.launcher import run_case
from scripts.run_gate3_cluster import ROOT, MODELS, CASEBOOK, TASK, load_tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pp", "uniform", "shadow", "k3", "k4", "adaptive"))
    parser.add_argument("fabric", choices=("ready7", "tb7", "hybrid7"))
    parser.add_argument("trial", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seven-streams", action="store_true")
    parser.add_argument("--long", action="store_true")
    parser.add_argument("--warmup-spec-rounds", type=int, default=0)
    args = parser.parse_args()
    ep = args.mode in ("uniform", "shadow")
    spec = args.mode in ("k3", "k4", "adaptive")
    if args.seven_streams and not ep:
        parser.error("seven streams require EP")
    baseline = json.loads((ROOT/"docs/GATE7B_MEASUREMENTS.json").read_text())
    tokenizer = load_tokenizer(MODELS/"moe_q4_pp7")
    prompt = tokenizer.encode(CASEBOOK + "\n\n" + TASK)
    assert prompt == baseline["prompt_ids"] and len(prompt) == 509
    if args.long:
        tail = tokenizer.encode("\n\n" + TASK, add_special_tokens=False)
        prompt = tokenizer.encode((CASEBOOK + "\n\n") * 6)[:2048-len(tail)] + tail
        assert len(prompt) == 2048
    streams = 7 if args.seven_streams else 1
    directory = {"shadow": "moe_q4_ep7_shadow", "uniform": "moe_q4_ep7"}.get(
        args.mode, "moe_q4_pp6" if spec else "moe_q4_pp7")
    gate = "gate8c" if args.warmup_spec_rounds else "gate8b"
    label = f"{gate}_{args.mode}_{args.fabric}_{len(prompt)}_{streams}s_t{args.trial}"
    args.output.mkdir(exist_ok=True, parents=True)
    trace = ROOT/"traces"/(label + ".perfetto.json")
    dest = args.output/(label + ".json")
    packed = Path(str(trace) + ".gz")
    if dest.exists() or packed.exists():
        raise FileExistsError(label)
    options = dict(prompt_token_ids=prompt, decode_tokens=64, microbatch_size=32, model_engine="mlx_lm",
                   prefill_last_only=True, profile_forwards=ep, record_gaps=not ep and not spec,
                   ep_single_request=not args.seven_streams)
    if args.warmup_spec_rounds:
        if not spec or args.fabric != "tb7":
            parser.error("Gate 8C warmup requires a TB4 speculative trial")
        options["warmup_spec_rounds"] = args.warmup_spec_rounds
    paths = {f"mini{i:02}": str(MODELS/directory) for i in range(1, 8)}
    if not ep:
        meta = json.loads((MODELS/directory/"pp_stage.json").read_text())
        options["layer_ranges"] = meta["layer_ranges"]
    if spec:
        options.update(joint_verify=True, ring_joint=True, draft_model_dir=str(MODELS/"small"),
                       draft_depth={"k3": 3, "k4": 4, "adaptive": 5}[args.mode])
        if args.mode == "adaptive":
            options.update(min_draft_k=1, max_draft_k=5, draft_conf_threshold=0.60)
    case = "ep_qwen35_moe" if ep else ("speculative" if spec else "pp_overlap_bf16")
    fragments = run_case(case, 7, paths, mode="cluster", fleet_config=ROOT/f"configs/cluster_{args.fabric}.json",
                         options=options, trace_path=trace, heartbeat_timeout=120, workload_timeout=3600)
    ranks = [f["result"] for f in fragments]
    record = dict(warmup_spec_rounds=args.warmup_spec_rounds, mode=args.mode, fabric=args.fabric, trial=args.trial, streams=streams, prompt_ids=prompt,
                  run_id=fragments[0]["run_id"], source_sha256=fragments[0]["source_sha256"],
                  ranks=ranks, clock_samples=[f["snapshot"]["samples"] for f in fragments])
    disk = subprocess.check_output(["ssh", "-o", "BatchMode=yes", os.environ.get("MINIMESH_DISK_CHECK_HOST", "mini06"), f"df -k {os.environ.get('MINIMESH_MODELS_DIR', '$HOME/models')}"], text=True)
    record["mini06_free_bytes"] = int(disk.splitlines()[-1].split()[3]) * 1024
    with trace.open("rb") as src, gzip.open(packed, "wb", compresslevel=4) as dst:
        shutil.copyfileobj(src, dst)
    trace.unlink()
    record["trace"] = str(packed.relative_to(ROOT))
    dest.write_text(json.dumps(record, separators=(",", ":")))
    if not args.long:
        oracle = next(r["generated_ids"] for r in baseline["runs"] if r["mode"] == "overlap")
        for rank in ranks[:streams]:
            if rank["generated_token_ids"] != oracle:
                raise RuntimeError(f"{label}: rank {rank['rank']} differs from Gate 7B")
    if spec:
        rounds = ranks[0]["verification_rounds"]
        for f in fragments:
            events = f["snapshot"]["events"]
            for op in ("joint_verify", "joint_commit"):
                if sum(e["args"].get("op") == op for e in events) != ((rounds + args.warmup_spec_rounds) if f["rank"] else 0):
                    raise RuntimeError(f"{label}: rank {f['rank']} has unexpected {op} count")
            for e in events:
                if args.warmup_spec_rounds and e["name"] in ("net_send", "net_recv"):
                    distance = (e["args"]["peer"] - f["rank"]) % len(fragments)
                    if distance not in (1, len(fragments) - 1):
                        raise RuntimeError(f"{label}: {e['name']} used a nonadjacent peer")
                if e["name"] == "net_send" and e["args"]["msg_type"] in ("TREE_PROPOSAL", "PP_ACTIVATION", "PP_LOGITS"):
                    if e["args"]["peer"] != (f["rank"] + 1) % len(fragments):
                        raise RuntimeError(f"{label}: inference frame left the one-hop ring")
    print(label, "complete", ranks[0]["ttft_s"], ranks[0]["decode_s"], flush=True)


if __name__ == "__main__":
    main()
