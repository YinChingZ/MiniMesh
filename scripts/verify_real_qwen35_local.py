#!/usr/bin/env python3
"""Compare local three-rank Metal inference with the unsharded mlx-lm decoder."""
import os

import argparse
import json
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
import traceback

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
import numpy as np

from minimesh.runtime.launcher import run_case


STEPS = 16
MICROBATCH = 16
PROMPT = (
    "Continue this alternating sequence. Write only the pattern, separated by spaces.\n"
    + "A B " * 26
    + "A"
)
CASES = ("pp_blocking", "pp_adaptive", "speculative")


def native_oracle(checkpoint):
    model, tokenizer = load(str(checkpoint))
    model.eval()
    prompt = tokenizer.encode(PROMPT)
    if len(prompt) <= 64:
        raise ValueError("the fixed prompt must exercise a 128 KiB adaptive frame and a tail")
    cache = make_prompt_cache(model)
    ids, rows = [], []
    tokens = mx.array([prompt], dtype=mx.int32)
    for _ in range(STEPS):
        row = model(tokens, cache=cache)[0, -1].astype(mx.float32)
        mx.eval(row)
        rows.append(np.array(row))
        token = int(mx.argmax(row).item())
        ids.append(token)
        tokens = mx.array([[token]], dtype=mx.int32)
    oracle = np.stack(rows)
    if not np.isfinite(oracle).all():
        raise ValueError("native decoder produced nonfinite logits")
    return prompt, ids, oracle


def top_logits(rows):
    tops = []
    for row in rows:
        ids = np.argsort(-row, kind="stable")[:5]
        tops.append([{"token_id": int(token), "logit": float(row[token])} for token in ids])
    return tops


def wire_observations(trace):
    events = json.loads(trace.read_text())["traceEvents"]
    sends = [e for e in events if e["name"] == "net_send"
             and e.get("args", {}).get("msg_type") == "PP_ACTIVATION"]
    compute = [e for e in events if e["name"] == "compute"
               and e.get("args", {}).get("op") == "pipeline_stage"]
    overlap = sum(any(e["pid"] == c["pid"] and e["ts"] < c["ts"] + c["dur"]
                      and c["ts"] < e["ts"] + e["dur"] for c in compute) for e in sends)
    kinds = sorted({e.get("args", {}).get("layer_type") for e in events
                    if e.get("args", {}).get("op") == "mlx_lm_layer"})
    kinds = sorted(set(kinds).union(kind for event in compute for kind in event["args"].get("layer_types", ())))
    prune_ranks = sorted({e["pid"] for e in events if e["name"] == "kv_prune"})
    return sorted({e["args"]["mode"] for e in sends}), overlap, kinds, prune_ranks


def verify_case(case, checkpoint, output, scratch, prompt, expected, oracle, precision, neural_draft):
    logits_file = scratch / f"{case}.f32"
    trace = output / f"{case}.perfetto.json"
    options = {"model_engine": "mlx_lm", "prompt_token_ids": prompt, "decode_tokens": STEPS,
               "microbatch_size": 64 if case == "pp_adaptive" else MICROBATCH, "logits_output": str(logits_file),
               "native_precision": precision}
    if case == "speculative" and neural_draft:
        options["draft_model_dir"] = str(checkpoint)
    fragments = run_case(case, 3, checkpoint, mode="sim", backend="mlx", trace_path=trace, options=options)
    rank_zero = fragments[0]["result"]
    ids = rank_zero["generated_token_ids"]
    values = np.fromfile(logits_file, dtype="<f4")
    if values.size != oracle.size:
        raise ValueError(f"{case} captured {values.size} logits, expected {oracle.size}")
    if not np.isfinite(values).all():
        raise ValueError(f"{case} captured nonfinite logits")
    rows = values.reshape(oracle.shape)
    per_step = np.max(np.abs(rows - oracle), axis=1)
    wire_modes, overlap, kinds, prune_ranks = wire_observations(trace)
    mismatches = [i for i, (value, ref) in enumerate(zip(ids, expected, strict=True)) if value != ref]
    accepted, drafted = rank_zero["accepted_tokens"], rank_zero["drafted_tokens"]
    result = dict(generated_token_ids=ids, token_match=not mismatches, mismatched_steps=mismatches,
                  emitted_tokens_match_logits=ids == np.argmax(rows, axis=1).tolist(),
                  max_abs_logit_diff=float(per_step.max()), per_step_max_abs_logit_diff=per_step.tolist(),
                  top_logits=top_logits(rows), wire_modes=wire_modes, overlapping_activation_sends=overlap,
                  attention_types=kinds, prune_ranks=prune_ranks,
                  accepted_tokens=accepted, drafted_tokens=drafted,
                  rejected_candidates=(drafted-accepted if drafted is not None else None),
                  rounds=rank_zero["rounds"], draft_cache_tokens=rank_zero.get("draft_cache_tokens"),
                  draft_rollback_checks=rank_zero.get("draft_rollback_checks"),
                  prefetch_hits=rank_zero.get("prefetch_hits"), prefetch_misses=rank_zero.get("prefetch_misses"),
                  prefetch_worker_errors=rank_zero.get("prefetch_worker_errors"),
                  peak_rss_bytes=[
                      f["result"]["peak_rss_bytes"] for f in fragments],
                  trace=str(trace), run_id=fragments[0]["run_id"],
                  source_sha256=fragments[0]["source_sha256"])
    conditions = [result["token_match"], result["emitted_tokens_match_logits"],
                  set(kinds) == {"full_attention", "linear_attention"}]
    if case == "pp_blocking":
        conditions.append(wire_modes == (["BF16"] if precision == "native" else ["FP16"]))
    elif case == "pp_adaptive":
        conditions.extend(["INT8" in wire_modes, overlap > 0])
    else:
        conditions.extend([accepted > 0, prune_ranks == [1, 2],
                           rank_zero["prefetch_worker_errors"] == 0])
        if neural_draft:
            conditions.extend([accepted / drafted >= .8,
                               result["draft_cache_tokens"] == len(prompt) + STEPS,
                               result["draft_rollback_checks"] > 0,
                               result["prefetch_hits"] + result["prefetch_misses"] > 0])
        else:
            conditions.append(drafted > accepted)
    result["passed"] = all(conditions)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path(os.environ.get("MINIMESH_MODELS_DIR", Path.home() / "models")) / "small")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--native-precision", choices=("native", "float16"), default="native")
    parser.add_argument("--neural-draft", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = args.model_dir.resolve()
    prompt, expected, oracle = native_oracle(checkpoint)
    report = dict(model=str(checkpoint), prompt=PROMPT, prompt_token_ids=prompt,
                  native_token_ids=expected, native_top_logits=top_logits(oracle),
                  native_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, cases={})
    with TemporaryDirectory(prefix="minimesh-qwen35-oracle-") as scratch:
        for case in CASES:
            try:
                result = verify_case(case, checkpoint, output, Path(scratch), prompt, expected, oracle,
                                     args.native_precision, args.neural_draft)
            except Exception:
                result = dict(passed=False, error=traceback.format_exc())
            report["cases"][case] = result
            print(case, json.dumps({k: v for k, v in result.items()
                                    if k not in {"rounds", "top_logits"}}), flush=True)
    (output / "oracle.json").write_text(json.dumps(report, indent=2) + "\n")
    return 0 if all(case["passed"] for case in report["cases"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
