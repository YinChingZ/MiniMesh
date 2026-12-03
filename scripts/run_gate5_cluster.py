"""Run a governed physical joint-chain sweep against a saved Gate 4 BF16 oracle."""
import argparse
import json
from pathlib import Path

from mlx_lm.utils import load_tokenizer
from scripts.run_gate3_cluster import CASEBOOK, TASK, MODELS, ROOT, execute


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=("q4", "q8"), required=True)
    p.add_argument("--reference", type=Path, required=True, help="Gate 4 final overlap_bf16.json")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--microbatch-size", type=int, default=64)
    p.add_argument("--depth", type=int, choices=(3, 4, 6), nargs="+", default=(3, 4, 6))
    p.add_argument("--suffix", default="")
    args = p.parse_args()
    ref = json.loads(args.reference.read_text())
    size = 3 if args.model == "q4" else 5
    prompt = load_tokenizer(MODELS / args.model).encode(CASEBOOK + "\n\n" + TASK)
    if (ref["case"] != "pp_overlap_bf16" or ref["model"] != args.model or ref["world_size"] != size
            or ref["summary"]["ranks"][0]["result"]["prompt_token_ids"] != prompt or len(ref["tokens"]) != 64):
        p.error("reference must match the Gate 4 target, fleet, prompt and 64-token output")
    args.output.mkdir(parents=True, exist_ok=True)
    passed = True
    ranges = None
    for k in args.depth:
        label = f"{args.model}_k{k}{args.suffix}"
        dest = args.output / (label + ".json")
        with dest.open("x") as record:
            result = execute(label, "speculative", args.model, size, prompt, ROOT / "traces", gate=5,
                             layer_ranges=ranges, microbatch_size=args.microbatch_size, joint_depth=k)
            if result["status"] == "complete":
                ranges = result["preflight"]["layer_ranges"]
                result["agreement"] = sum(a == b for a, b in zip(result["tokens"], ref["tokens"], strict=True))
                print(label, "token agreement", result["agreement"], flush=True)
            passed &= result.get("agreement") == 64
            json.dump(result, record, indent=2)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
