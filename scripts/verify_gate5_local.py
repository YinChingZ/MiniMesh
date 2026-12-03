"""Compare one small draft plus two localhost target stages with native greedy decoding."""
import os
import argparse
import json
from pathlib import Path

from minimesh.runtime.launcher import run_case
from scripts.verify_real_qwen35_local import STEPS, native_oracle


def verify(model, trace):
    prompt, expected, _ = native_oracle(model)
    options = dict(model_engine="mlx_lm", draft_model_dir=str(model), prefill_last_only=True,
                   prompt_token_ids=prompt, decode_tokens=STEPS, draft_depth=4, microbatch_size=64)
    fragments = run_case("speculative", 3, model, mode="sim", backend="mlx", trace_path=trace,
                         options=options)
    result = fragments[0]["result"]
    rounds = result["verification_rounds"]
    for rank, fragment in enumerate(fragments):
        events = fragment["snapshot"]["events"]
        commits = [e["dur"] / 1000 for e in events if e["name"] == "kv_prune"]
        calls = [e for e in events if e["args"].get("op") == "joint_verify"]
        extra = [e for e in events if e["args"].get("op") == "pipeline_stage" and e["args"]["step"] != 100]
        if len(calls) != (rounds if rank else 0) or extra:
            raise RuntimeError(f"rank {rank} executed an unexpected number of target forwards")
        if len(commits) != rounds or max(commits) >= 2:
            raise RuntimeError(f"rank {rank} did not meet the 2 ms commit bound: {commits}")
    actual = result["generated_token_ids"]
    if actual != expected:
        raise RuntimeError(f"greedy oracle mismatch: expected {expected}, got {actual}")
    print(json.dumps(dict(native_ids=expected, generated_ids=actual, rounds=rounds, trace=str(trace))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=Path(os.environ.get("MINIMESH_MODELS_DIR", Path.home() / "models")) / "small")
    p.add_argument("--trace", type=Path, required=True)
    args = p.parse_args()
    verify(args.model.resolve(), args.trace.resolve())
