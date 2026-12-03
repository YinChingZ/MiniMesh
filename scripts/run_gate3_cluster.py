#!/usr/bin/env python3
"""Run the first physical q4/q8 comparisons with live header-only admission."""
import os

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import shlex
import subprocess
from types import SimpleNamespace
import traceback

from mlx_lm.utils import load_tokenizer

from minimesh.bench.report import summarize
from minimesh.bench.workloads import prepare_workload
from minimesh.core.backend import get_backend
from minimesh.core.memory_governor import NodeProfile, UnsafeShardPlan
from minimesh.runtime.launcher import _nodes, run_case


ROOT = Path(os.environ.get("MINIMESH_ROOT", Path(__file__).resolve().parents[1]))
MODELS = Path(os.environ.get("MINIMESH_MODELS_DIR", Path.home() / "models"))
FLEET = ROOT / "configs/cluster_ready5.json"
STEPS = 64
MICROBATCH = 64

CASEBOOK = """You are the incident lead for Cairn Transit, a regional railway operator.
At 08:00 on Tuesday, a maintenance team discovered that one of three independent
power feeds to an interlocking cabinet had failed. The cabinet remained operational
because either of the other two feeds can support the entire load. A second feed
shows a steadily increasing temperature but its protection has not tripped.
The third feed has been tested under load. A technician can substitute a temporary
supply, but access is through a work zone and takes twenty-five minutes after
dispatch. Dispatching a technician does not change signal operation.

The morning timetable has four trains approaching the junction. Two carry
passengers and are already within the area. A freight train has not departed,
and a second freight train can be held at a siding outside the area. The first
passenger train could stop at a staffed platform before entering the junction.
The second passenger train has already passed that platform but can safely stop
at a signal. Neither service is permitted to proceed past an unsafe signal, and
the control centre cannot use a telephone instruction to override that rule.
A dispatcher and an electrical engineer can work in parallel. The control centre
can reduce traffic independently of the technician's progress.

The handover log distinguishes forecasts from confirmed measurements. The warm
feed was inspected twice, ten minutes apart, using the same instrument. The
instrument readings confirm the rising trend but cannot establish the remaining
service life. The backup feed's most recent load test covered the same peak
demand expected today. Engineers have no evidence of a common fault affecting
all feeds, but they cannot exclude one while the repair is in progress.
A late passenger arrival has no safety consequence. Restoring normal capacity
saves fifteen minutes for each held train, so there is a business incentive to
restore it promptly once the electrical engineer confirms readiness.

Use only the facts provided. Distinguish observed facts, inferences and
decisions. Do not invent a time to failure or assume the temporary supply is
already connected. Keep passenger handling and technical restoration separate.
Present the main action first, followed by a short reason. Where a decision
depends on a condition, state who confirms that condition and what changes
once it is met."""

TASK = """Write the first control-room instruction and explain what would make
it safe to resume the normal timetable. Use direct, operational language.
Begin with the operational instruction, then the rationale."""


def read_profile(node):
    pycode = ("import json; from minimesh.core.memory_governor import MemoryGovernor; "
              "print(json.dumps(MemoryGovernor().probe().as_dict()))")
    remote = shlex.join(["env", f"PYTHONPATH={ROOT}", "PYTHONDONTWRITEBYTECODE=1", node.python, "-B", "-c", pycode])
    cmd = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3",
           "-o", "StrictHostKeyChecking=yes", "-o", "UpdateHostKeys=no", node.alias, remote]
    result = subprocess.run(cmd, text=True, capture_output=True, check=True, timeout=20)
    return NodeProfile.from_dict(json.loads(result.stdout))


def profiles_for(size, model, fleet=FLEET):
    nodes, _ = _nodes("cluster", size, model, fleet)
    if [node.alias for node in nodes] != [f"mini{i:02}" for i in range(1, size+1)]:
        raise ValueError("fleet configuration does not select Gate 3 nodes in the required order")
    with ThreadPoolExecutor(size) as pool:
        return list(pool.map(read_profile, nodes))


def execute(label, case, model, size, prompt_ids, traces, *, steps=STEPS, microbatch_size=MICROBATCH,
            gate=3, layer_ranges=None, joint_depth=None, fleet=FLEET, confidence=None):
    options = dict(model_engine="mlx_lm", prompt_token_ids=prompt_ids, decode_tokens=steps,
                   microbatch_size=microbatch_size, prefill_last_only=True, timeout=120.0)
    if layer_ranges is not None:
        options["layer_ranges"] = layer_ranges
    if gate == 3 and size == 5:
        # mini04 accepts other peers, but the .205 -> .204 application accept stalls.
        # Dial this pair in the working direction without changing model rank ownership.
        options["tcp_dial_order"] = [0, 1, 2, 4, 3]
    if case == "speculative":
        options.update(draft_model_dir=str(MODELS/"small"), draft_depth=4)
    if joint_depth is not None:
        options.update(joint_verify=True, draft_depth=joint_depth)
    if confidence is not None:
        options.update(min_draft_k=confidence.min_k, max_draft_k=confidence.max_k,
                       draft_conf_threshold=confidence.threshold)
    # Explicit mapping takes precedence over the ready5 default checkpoint.
    # All ranks audit the target descriptor; rank zero loads the separate draft.
    model_map = {f"mini{i:02}": str(MODELS/model) for i in range(1, size+1)}
    profiles = profiles_for(size, model_map, fleet)
    backend = SimpleNamespace(backend=get_backend("mlx"), world_size=size)
    config = {**options, "model_dir": str(MODELS/model)}
    record = {"label": label, "case": case, "model": model, "world_size": size,
              "prompt_tokens": len(prompt_ids), "decode_tokens": steps, "microbatch_size": microbatch_size,
              "profiles": [p.as_dict() for p in profiles]}
    try:
        plan = prepare_workload(backend, config, case, profiles).plan
    except UnsafeShardPlan as error:
        record.update(status="memory_blocked", error=str(error))
        # A header-only unconstrained model documents the requested byte counts.
        padded = [replace(p, physical_bytes=64*2**30, wired_limit_bytes=64*2**30,
                          available_bytes=None, pressure="normal") for p in profiles]
        try:
            estimate = prepare_workload(backend, config, case, padded).plan.as_dict()
            for row, original in zip(estimate["ranks"], profiles, strict=True):
                row["live_safe_bytes"] = original.safe_bytes
            record["unconstrained_estimate"] = estimate
        except UnsafeShardPlan as estimate_error:
            record["estimate_error"] = str(estimate_error)
        print(label, "memory_blocked", error, flush=True)
        return record
    record["preflight"] = plan.as_dict()
    print(label, "preflight admitted", [(r.total_bytes, r.safe_bytes) for r in plan.ranks], flush=True)
    if gate >= 4:
        options["layer_ranges"] = plan.layer_ranges
    trace = traces / f"gate{gate}_{label}.perfetto.json"
    if trace.exists() or trace.is_symlink():
        raise FileExistsError(trace)
    fragments = run_case(case, size, model_map, mode="cluster", fleet_config=fleet,
                         options=options, trace_path=trace, startup_timeout=240, workload_timeout=1200)
    summary = summarize(case, fragments, options, size)
    leader = int(case == "speculative")
    prefill_s = summary["ranks"][leader]["result"]["prefill_s"]
    lead = summary["ranks"][0]["result"]
    record.update(status="complete", trace=str(trace), summary=summary, prefill_tps=len(prompt_ids)/prefill_s,
                  tokens=lead["generated_token_ids"], acceptance=(
                      lead["accepted_tokens"]/lead["drafted_tokens"] if lead.get("drafted_tokens") else None))
    print(label, "complete", summary["ttft_ms"], record["prefill_tps"], summary["decode_tps"], flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--microbatch-size", type=int, default=MICROBATCH)
    parser.add_argument("--case", action="append",
                        choices=["q4_blocking", "q4_adaptive", "q4_neural",
                                 "q8_blocking", "q8_adaptive", "q8_neural", "q4_long_prefill"])
    args = parser.parse_args()
    if args.microbatch_size < 1:
        parser.error("microbatch size must be positive")
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    cases = [
        (f"{model}_{label}", case, model, size)
        for model, size in (("q4", 3), ("q8", 5))
        for label, case in (("blocking", "pp_blocking"), ("adaptive", "pp_adaptive"), ("neural", "speculative"))
    ]
    if args.case and "q4_long_prefill" in args.case:
        cases.append(("q4_long_prefill", "pp_blocking", "q4", 3))
    results = []
    for label, case, model, size in cases:
        if args.case and label not in args.case:
            continue
        tokenizer = load_tokenizer(MODELS/model)
        text = CASEBOOK + "\n\n" + TASK
        long = label == "q4_long_prefill"
        if long:
            context = tokenizer.encode((CASEBOOK + "\n\n") * 6)
            tail = tokenizer.encode("\n\n" + TASK, add_special_tokens=False)
            ids = context[:2048-len(tail)] + tail
        else:
            ids = tokenizer.encode(text)
        if args.microbatch_size != MICROBATCH:
            label += f"_mb{args.microbatch_size}"
        try:
            result = execute(label, case, model, size, ids, ROOT/"traces", steps=1 if long else STEPS,
                             microbatch_size=args.microbatch_size)
            if result["status"] == "complete":
                result["text"] = tokenizer.decode(result["tokens"])
        except Exception:
            result = dict(label=label, case=case, model=model, world_size=size, status="error",
                          error=traceback.format_exc())
            print(result["error"], flush=True)
        results.append(result)
        mode = "x" if len(results) == 1 else "w"
        with args.output.open(mode) as file:
            json.dump(results, file, indent=2)
            file.write("\n")
    return int(any(result["status"] == "error" for result in results))


if __name__ == "__main__":
    raise SystemExit(main())
