"""Run one physical Gate 7B trial with live fleet admission and calibrated traces."""
import os
import argparse
import gzip
import json
import shutil
import subprocess
from pathlib import Path

from minimesh.runtime.launcher import run_case
from minimesh.bench.report import summarize
from scripts.run_gate3_cluster import ROOT, MODELS, CASEBOOK, TASK, load_tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("uniform", "shadow", "blocking", "overlap"))
    parser.add_argument("trial", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--single-request", action="store_true", help="only rank zero originates EP tokens")
    parser.add_argument("--long", action="store_true")
    args = parser.parse_args()
    ep = args.mode in ("uniform", "shadow")
    directory = {"uniform": "moe_q4_ep7", "shadow": "moe_q4_ep7_shadow"}.get(args.mode, "moe_q4_pp7")
    tokenizer = load_tokenizer(MODELS / ("moe_q4_ep7" if ep else directory))
    prompt = tokenizer.encode(CASEBOOK + "\n\n" + TASK)
    reference = json.loads((ROOT / "docs/GATE5_MEASUREMENTS.json").read_text())["models"]["q4"]["prompt_ids"]
    if prompt != reference or len(prompt) != 509:
        raise ValueError("Gate 4 token IDs differ")
    if args.long:
        tail = tokenizer.encode("\n\n" + TASK, add_special_tokens=False)
        prompt = tokenizer.encode((CASEBOOK + "\n\n") * 3)[:1024-len(tail)] + tail
    label = f"gate7b_{args.mode}_{'1024_' if args.long else ''}t{args.trial}"
    if args.single_request:
        if not ep:
            parser.error("PP already serves a single request")
        label = label.replace("_t", "_single_t")
    case = "ep_qwen35_moe" if ep else ("pp_blocking" if args.mode == "blocking" else "pp_overlap_bf16")
    args.output.mkdir(exist_ok=True, parents=True)
    trace = args.output / (label + ".perfetto.json")
    dest = args.output / (label + ".json")
    if dest.exists() or trace.exists():
        raise FileExistsError(label)
    options = dict(prompt_token_ids=prompt, decode_tokens=1 if args.long else 64, microbatch_size=32,
                   model_engine="mlx_lm", prefill_last_only=True, profile_forwards=ep, record_gaps=not ep,
                   ep_single_request=args.single_request)
    if not ep:
        options["layer_ranges"] = json.loads((MODELS/directory/"pp_stage.json").read_text())["layer_ranges"]
    fragments = run_case(case, 7, {f"mini{i:02}": str(MODELS / directory) for i in range(1, 8)},
                         mode="cluster", fleet_config=ROOT/"configs/cluster_ready7.json", options=options,
                         trace_path=trace, heartbeat_timeout=120, workload_timeout=3600)
    record = {k: fragments[0][k] for k in ("source_sha256", "run_id")}
    record.update(mode=args.mode, trial=args.trial, prompt_ids=prompt, chunk=32, streams=7 if ep and not args.single_request else 1)
    if not ep:
        summary = summarize(case, fragments, options, 7)
        record["pipeline"] = {k: summary[k] for k in ("wire_bytes", "compute_pct", "comm_pct", "codec_pct")}
    disk = subprocess.check_output(["ssh", "-o", "BatchMode=yes", os.environ.get("MINIMESH_DISK_CHECK_HOST", "mini06"), f"df -k {os.environ.get('MINIMESH_MODELS_DIR', '$HOME/models')}"], text=True)
    record["mini06_free_bytes"] = int(disk.splitlines()[-1].split()[3]) * 1024
    record["ranks"] = [f["result"] for f in fragments]
    dest.write_text(json.dumps(record, separators=(",", ":")))
    with trace.open("rb") as src, gzip.open(str(trace)+".gz", "wb", compresslevel=4) as out:
        shutil.copyfileobj(src, out)
    trace.unlink()
    print(label, "complete", flush=True)


if __name__ == "__main__":
    main()
