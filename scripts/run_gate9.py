"""Run one warmed physical seven-rank paper trial and retain its aligned trace."""

import argparse
import gzip
import json
import shutil
from pathlib import Path

from minimesh.runtime.launcher import run_case
from scripts.run_gate3_cluster import MODELS, ROOT, load_tokenizer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["q8", "moe"])
    p.add_argument("mode", choices=["pp", "profile", "tp", "k3", "k4", "k5", "adaptive"])
    p.add_argument("prompt", choices=["orig", "orig128", "code", "math", "prose"])
    p.add_argument("trial", type=int)
    p.add_argument("output", type=Path)
    p.add_argument("--gpu-keepwarm-phase", choices=["off", "all", "decode_only"], default="off")
    a = p.parse_args()
    supported = {"q8": {"pp", "tp", "k4", "k5"}, "moe": {"pp", "profile", "k3", "adaptive"}}
    if a.mode not in supported[a.model]:
        p.error(f"{a.mode} is not a paper configuration for {a.model}")
    if a.gpu_keepwarm_phase != "off" and (a.model != "q8" or a.mode == "pp"):
        p.error("GPU keep-warm requires a dense TP target")
    pp = a.mode in ("pp", "profile")
    spec = not pp and a.mode != "tp"
    dense = a.model == "q8"
    directory = MODELS / ("q8" if dense else ("moe_q4_pp6" if spec else "moe_q4_pp7"))
    if a.prompt in ("orig", "orig128"):
        prompt = json.loads((ROOT / "docs/GATE5_MEASUREMENTS.json").read_text())["models"]["q8"][
            "prompt_ids"
        ]
        n = 64 if a.prompt == "orig" else 128
    else:
        entry = json.loads((ROOT / "configs/paper_prompts.json").read_text())[a.prompt]
        prompt = load_tokenizer(directory).encode(entry["text"])
        assert prompt == entry["input_ids"]
        n = 128
    fleet = json.loads((ROOT / "configs/cluster_tb7.json").read_text())
    names = [node["alias"] for node in fleet["nodes"]]
    opts = {
        "prompt_token_ids": prompt,
        "decode_tokens": n,
        "microbatch_size": 64 if dense else 32,
        "prefill_last_only": True,
        "model_engine": "mlx_lm",
        "one_hop_ring": True,
    }
    if dense and not pp:
        opts.update(
            layer_ranges=[[0, 21], [21, 42], [42, 64]],
            warmup_spec_rounds=1,
            gpu_keepwarm_phase=a.gpu_keepwarm_phase,
        )
        addresses = [None] * len(names)
        for edge in fleet["links"]:
            pair = sorted(names.index(e["node"]) for e in edge)
            if pair[0] % 2 and pair[1] == pair[0] + 1:
                for e in edge:
                    addresses[names.index(e["node"])] = e["address"].split("/")[0]
        opts["tp_addresses"] = addresses
    elif dense:
        opts["layer_ranges"] = json.loads((ROOT / "docs/GATE6_MEASUREMENTS.json").read_text())["runs"][
            "q8_pp7"
        ][0]["ranges"]
    else:
        opts["layer_ranges"] = json.loads((directory / "pp_stage.json").read_text())["layer_ranges"]
    if spec:
        opts.update(
            joint_verify=True,
            ring_joint=True,
            draft_model_dir=str(MODELS / "small"),
            draft_depth=5 if a.mode == "adaptive" else int(a.mode[1:]),
            warmup_spec_rounds=1,
        )
        if a.mode == "adaptive":
            opts.update(min_draft_k=1, max_draft_k=5, draft_conf_threshold=0.60)
    if pp:
        opts.update(warmup_pp=True, profile_router=a.mode == "profile")
    label = f"gate9_{a.model}_{a.prompt}_{a.mode}_{a.gpu_keepwarm_phase}_{a.trial}"
    a.output.mkdir(exist_ok=True, parents=True)
    dest = a.output / (label + ".json")
    trace = a.output / (label + ".perfetto.json")
    if dest.exists():
        raise FileExistsError(dest)
    case = "pp_overlap_bf16" if pp else ("qwen35_tp_ring" if dense else "speculative")
    fragments = run_case(
        case,
        7,
        dict.fromkeys(names, str(directory)),
        mode="cluster",
        fleet_config=ROOT / "configs/cluster_tb7.json",
        options=opts,
        trace_path=trace,
        heartbeat_timeout=120,
        workload_timeout=600,
    )
    with trace.open("rb") as src, gzip.open(str(trace) + ".gz", "wb", compresslevel=3) as dst:
        shutil.copyfileobj(src, dst)
    trace.unlink()
    ranks = [f["result"] for f in fragments]
    record = {
        "label": label,
        "model": a.model,
        "mode": a.mode,
        "prompt": a.prompt,
        "trial": a.trial,
        "phase": a.gpu_keepwarm_phase,
        "options": opts,
        "ranks": ranks,
        "run_id": fragments[0]["run_id"],
        "source_sha256": fragments[0]["source_sha256"],
    }
    dest.write_text(json.dumps(record, separators=(",", ":")))
    print(label, ranks[0]["ttft_s"], (n - 1) / ranks[0]["decode_s"], flush=True)


if __name__ == "__main__":
    main()
