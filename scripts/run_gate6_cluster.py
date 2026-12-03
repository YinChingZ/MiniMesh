"""Run the physical Gate 6 matrix with Gate 4 prompt and token oracles."""
import argparse
import json
from pathlib import Path

from mlx_lm.utils import load_tokenizer

from minimesh.engine.speculative_tree import DraftConfidence
from scripts.run_gate3_cluster import CASEBOOK, TASK, MODELS, ROOT, execute


CASES = {
    "q8_pp7": ("q8", 7, None, None),
    "q8_tau050": ("q8", 7, 6, DraftConfidence(0.50, 1, 6)),
    "q8_tau065": ("q8", 7, 6, DraftConfidence(0.65, 1, 6)),
    "q8_fixed4": ("q8", 7, 4, None),
    "q4_tau060": ("q4", 3, 5, DraftConfidence(0.60, 1, 5)),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--traces", type=Path, default=ROOT / "traces")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    args.traces.mkdir(exist_ok=True, parents=True)
    reference = json.loads((ROOT / "docs/GATE5_MEASUREMENTS.json").read_text())["models"]
    q8_ranges = None
    for label in args.case or CASES:
        model, world, k, policy = CASES[label]
        prompt = load_tokenizer(MODELS / model).encode(CASEBOOK + "\n\n" + TASK)
        oracle = reference[model]
        if prompt != oracle["prompt_ids"] or len(prompt) != 509 or len(oracle["reference_ids"]) != 64:
            raise ValueError("Gate 4 prompt or reference length mismatch")
        trace = args.traces / f"gate6_{label}.perfetto.json"
        dest = args.output / f"{label}.json"
        if dest.exists() or trace.exists():
            raise FileExistsError(f"existing evidence for {label}")
        # Hold the speculative target partitions constant across the q8 sweep.
        ranges = q8_ranges if k and model == "q8" else None
        result = execute(label, "speculative" if k else "pp_overlap_bf16", model, world,
                         prompt, args.traces, gate=6, joint_depth=k, layer_ranges=ranges,
                         fleet=ROOT / "configs/cluster_ready7.json", confidence=policy)
        if result["status"] == "complete":
            if model == "q8" and k:
                q8_ranges = result["preflight"]["layer_ranges"]
            ids = result["tokens"]
            result["agreement"] = sum(a == b for a, b in zip(ids, oracle["reference_ids"], strict=True))
        dest.write_text(json.dumps(result, indent=2) + "\n")
        if result.get("agreement") != 64:
            raise RuntimeError(f"{label}: {result['status']}, agreement={result.get('agreement')}")
        print(label, "64/64", flush=True)


if __name__ == "__main__":
    main()
