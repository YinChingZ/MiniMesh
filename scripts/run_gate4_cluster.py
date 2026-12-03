"""Controlled physical PP ablation using the Gate 3 prompt, admission and telemetry."""
import argparse
import json
from pathlib import Path

from mlx_lm.utils import load_tokenizer
from scripts.run_gate3_cluster import CASEBOOK, TASK, MODELS, ROOT, execute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new results directory")
    parser.add_argument("--model", choices=("q4", "q8"), required=True)
    parser.add_argument("--repeat", type=int, help="positive repetition number for fresh trace names")
    parser.add_argument("--reference", type=Path, help="reuse the layer cut of a previous blocking.json")
    args = parser.parse_args()
    if args.repeat is not None and args.repeat <= 0:
        parser.error("repeat must be positive")
    args.output.mkdir(exist_ok=False, parents=True)
    model = args.model
    size = 3 if model == "q4" else 5
    tokenizer = load_tokenizer(MODELS / model)
    prompt = tokenizer.encode(CASEBOOK + "\n\n" + TASK)
    ranges = None
    if args.reference:
        reference = json.loads(args.reference.read_text())
        if reference["model"] != model or reference["world_size"] != size:
            parser.error("reference must match model and fleet size")
        ranges = reference["summary"]["ranks"][0]["result"]["layer_ranges"]
    cases = [("blocking", "pp_blocking"), ("overlap_bf16", "pp_overlap_bf16"),
             ("adaptive_int8", "pp_adaptive_int8")]
    if model == "q4":
        cases.append(("long_prefill", "pp_blocking"))
    for label, case in cases:
        ids, steps = prompt, 64
        if label == "long_prefill":
            tail = tokenizer.encode("\n\n" + TASK, add_special_tokens=False)
            ids = tokenizer.encode((CASEBOOK + "\n\n") * 6)[:2048 - len(tail)] + tail
            steps = 1
        trace_label = f"{model}_{label}"
        if args.repeat is not None:
            trace_label += f"_r{args.repeat}"
        result = execute(trace_label, case, model, size, ids, ROOT / "traces", steps=steps,
                         layer_ranges=ranges if steps > 1 else None, gate=4)
        with (args.output / (label + ".json")).open("x") as file:
            json.dump(result, file, indent=2)
        if result["status"] != "complete":
            raise SystemExit(f"{label}: {result['status']}")
        ranges = result["summary"]["ranks"][0]["result"]["layer_ranges"]


if __name__ == "__main__":
    main()
