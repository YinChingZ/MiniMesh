"""Run checkpointed Gate 10 measurements on the physical fleet, one job at a time."""
import os

import argparse
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

from minimesh.bench.workloads import prepare_workload
from minimesh.core.backend import get_backend
from minimesh.core.memory_governor import UnsafeShardPlan
from minimesh.runtime.launcher import run_case
from scripts.run_gate3_cluster import (
    CASEBOOK,
    MODELS,
    ROOT,
    TASK,
    load_tokenizer,
    profiles_for,
)


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
    tmp.replace(path)


def disk_free():
    result = subprocess.check_output(
        [
            "ssh",
            "-F",
            "/dev/null",
            "-o",
            "BatchMode=yes",
            "-o",
            "ServerAliveInterval=15",
            os.environ.get("MINIMESH_DISK_CHECK_HOST", "mini06"),
            f"df -k {os.environ.get('MINIMESH_DISK_CHECK_PATH', '$HOME')}",
        ],
        text=True,
    )
    free = int(result.splitlines()[-1].split()[3]) * 1024
    if free < 10 * 1024**3:
        raise RuntimeError(f"mini06 free space {free} B below guard")
    return free


def measure(out, label, model, mode, ids, outputs, fabric="tb7", width=None, **meta):
    dest = out / (label + ".json")
    if dest.exists():
        return
    free = disk_free()
    dense = model == "q8"
    pp = mode in ("pp", "profile")
    spec = mode not in ("tp", "pp", "profile")
    directory = MODELS / ("q8" if dense else ("moe_q4_pp6" if spec else "moe_q4_pp7"))
    fleet = ROOT / f"configs/cluster_{fabric}.json"
    nodes = [n["alias"] for n in read(fleet)["nodes"]]
    mapping = dict.fromkeys(nodes, str(directory))
    opts = {
        "prompt_token_ids": ids,
        "decode_tokens": outputs,
        "microbatch_size": width or (64 if dense else 32),
        "prefill_last_only": True,
        "model_engine": "mlx_lm",
        "one_hop_ring": True,
        "timeout": 180.0,
    }
    if dense and not pp:
        opts.update(
            layer_ranges=[[0, 21], [21, 42], [42, 64]],
            warmup_spec_rounds=1,
            gpu_keepwarm_phase="decode_only",
        )
        addresses = [None] * len(nodes)
        for edge in read(fleet)["links"]:
            ranks = sorted(nodes.index(e["node"]) for e in edge)
            if ranks[0] % 2 and ranks[1] == ranks[0] + 1:
                for end in edge:
                    addresses[nodes.index(end["node"])] = end["address"].split("/")[0]
        opts["tp_addresses"] = addresses
    elif dense:
        opts["layer_ranges"] = read(ROOT / "docs/GATE6_MEASUREMENTS.json")["runs"][
            "q8_pp7"
        ][0]["ranges"]
    else:
        opts["layer_ranges"] = read(directory / "pp_stage.json")["layer_ranges"]
    if meta.get("part") == "C" and spec:
        opts["profile_draft_steps"] = True
    if pp:
        opts.update(warmup_pp=True, profile_router=mode == "profile")
    if spec:
        opts.update(
            joint_verify=True,
            ring_joint=True,
            draft_model_dir=str(MODELS / meta.get("draft", "small")),
            draft_depth=5 if mode == "adaptive" else int(mode[1:]),
            warmup_spec_rounds=1,
        )
        if mode == "adaptive":
            opts.update(min_draft_k=1, max_draft_k=5, draft_conf_threshold=0.60)
    case = "pp_overlap_bf16" if pp else ("qwen35_tp_ring" if dense else "speculative")
    record = dict(
        label=label,
        model=model,
        mode=mode,
        fabric=fabric,
        input_tokens=len(ids),
        output_tokens=outputs,
        options=opts,
        mini06_free_bytes=free,
        **meta,
    )
    print("START", label, flush=True)
    if meta.get("part") in ("B", "C"):
        profiles = profiles_for(len(nodes), mapping, fleet)
        record["profiles"] = [p.as_dict() for p in profiles]
        net = SimpleNamespace(backend=get_backend("mlx"), world_size=len(nodes), rank=0)
        try:
            plan = prepare_workload(
                net, dict(opts, model_dir=str(directory)), case, profiles
            ).plan
        except UnsafeShardPlan as exc:
            save(dest, dict(record, status="memory_blocked", reason=str(exc)))
            print("BLOCKED", label, str(exc), flush=True)
            return
        record["preflight"] = plan.as_dict()
    trace = out / (label + ".perfetto.json")
    try:
        frags = run_case(
            case,
            len(nodes),
            mapping,
            mode="cluster",
            fleet_config=fleet,
            options=opts,
            trace_path=trace,
            heartbeat_timeout=180,
            workload_timeout=1800,
        )
    except RuntimeError as exc:
        reason = str(exc)
        if (
            meta.get("part") != "B"
            or "memory/model admission failed" not in reason
            or "UnsafeShardPlan" not in reason
        ):
            raise
        # The worker probes again. A changed live budget may reject an initially admitted plan.
        save(
            dest,
            dict(record, status="memory_blocked", reason=reason, rejected_by="worker"),
        )
        print("BLOCKED", label, reason, flush=True)
        return
    ranks = [f["result"] for f in frags]
    assert len(ranks[0]["generated_token_ids"]) == outputs
    save(
        dest,
        dict(
            record,
            status="complete",
            ranks=ranks,
            source_sha256=frags[0]["source_sha256"],
            run_id=frags[0]["run_id"],
        ),
    )
    trace.unlink()
    print("DONE", label, (outputs - 1) / ranks[0]["decode_s"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=["A", "B", "C"])
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.part == "A":
        for i, p in enumerate(read(ROOT / "configs/public_bench16.json")["prompts"]):
            for model, modes in (
                ("q8", ("pp", "tp", "k4", "k5")),
                ("moe", ("profile", "k3", "adaptive")),
            ):
                for mode in modes:
                    measure(
                        out,
                        f"A_{i:02}_{model}_{mode}",
                        model,
                        mode,
                        p["input_ids"],
                        128,
                        part="A",
                        prompt_index=i,
                        item_id=p["item_id"],
                        dataset=p["dataset"],
                    )
    elif args.part == "B":
        tok = load_tokenizer(MODELS / "q8")
        tail = tok.encode("\n\n" + TASK, add_special_tokens=False)
        prefix = tok.encode((CASEBOOK + "\n\n") * 45)
        for n in [2048, 4096, 8192, 16384]:
            ids = prefix[: n - len(tail)] + tail
            assert len(ids) == n
            for model in ["moe", "q8"]:
                for w in [32] if n == 2048 else [32, 64, 128]:
                    for fabric in ["ready7", "tb7"]:
                        measure(
                            out,
                            f"B_{model}_{n}_{w}_{fabric}",
                            model,
                            "pp",
                            ids,
                            16,
                            fabric,
                            width=w,
                            part="B",
                        )
    else:
        ids = read(ROOT / "docs/GATE5_MEASUREMENTS.json")["models"]["q8"]["prompt_ids"]
        assert len(ids) == 509
        from scripts.gate10_draft_check import audit

        check_file = out / "draft_audit.json"
        if not check_file.exists():
            save(check_file, audit())
        check = read(check_file)
        for t in (1, 2):
            for mode in ("tp", "k4"):
                measure(
                    out,
                    f"C_{t}_small_{mode}",
                    "q8",
                    mode,
                    ids,
                    64,
                    part="C",
                    draft="small",
                    trial=t,
                )
            for plan in check["plans"]:
                if check["exact_tokenizer_files"] and plan["admitted"]:
                    depth = plan["k"]
                    measure(
                        out,
                        f"C_{t}_xmid_k{depth}",
                        "q8",
                        f"k{depth}",
                        ids,
                        64,
                        part="C",
                        draft="xmid",
                        trial=t,
                    )


if __name__ == "__main__":
    main()
