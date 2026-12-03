"""Run the Pack 5 ablations with independent worker processes and calibrated traces."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from minimesh.bench.report import CASES, render_report, summarize
from minimesh.bench.synthetic import build_synthetic_checkpoint
from minimesh.profiler.tracer import export_trace
from minimesh.runtime.launcher import eligible_aliases, run_case
from minimesh.transport.base import MAX_WORLD_SIZE, validate_world


def run_matrix(*, mode, world_size, model_dir, fleet_config, output_root, options):
    if world_size is None:
        world_size = MAX_WORLD_SIZE if mode == "sim" else len(eligible_aliases(fleet_config))
    validate_world(world_size)
    if any(options[key] < 1 for key in ("prompt_length", "decode_tokens", "microbatch_size", "moe_tokens_per_rank")):
        raise ValueError("token counts and the microbatch size must be positive")
    output = Path(output_root).resolve()
    output.mkdir(parents=True, exist_ok=True)
    traces = output / "traces"
    report = output / "docs" / "BENCHMARK_REPORT.md"
    generated_checkpoint = mode == "sim" and model_dir is None
    summaries = []
    links = []
    placements = {}
    # Finish and validate every case before replacing an earlier report or its traces.
    with TemporaryDirectory(prefix=".minimesh-matrix-", dir=output) as temp:
        work = Path(temp)
        if generated_checkpoint:
            model_dir = build_synthetic_checkpoint(work / "qwen2")
        for case in CASES:
            name = f"{mode}_pack5_{case}.json"
            run_options = {**options, **placements.get(case, {})}
            records = run_case(case, world_size, model_dir, mode=mode, fleet_config=fleet_config,
                               options=run_options, trace_path=work / name)
            summary = summarize(case, records, run_options, world_size)
            layout = summary["ranks"][0]["result"]
            if case == "pp_blocking":
                placements["pp_adaptive"] = {"layer_ranges": layout["layer_ranges"]}
            elif case == "ep_uniform":
                placements["ep_shadow"] = {"primary_by_expert": layout["primary_by_expert"]}
            for key, expected in placements.get(case, {}).items():
                if layout[key] != expected:
                    raise RuntimeError(f"{case} changed the baseline {key}")
            summary.update(mode=mode, backend="numpy" if mode == "sim" else "mlx",
                           generated_checkpoint=generated_checkpoint)
            summaries.append(summary)
            links.append(os.path.relpath(traces / name, report.parent))
            export_trace(work / name, [r["snapshot"] for r in records], measurements=summary)
        if len({s["source_sha256"] for s in summaries}) != 1:
            raise RuntimeError("MiniMesh source changed between benchmark cases; rerun the matrix")
        uniform, shadow = summaries[-2:]
        for primary, replica in zip(uniform["ranks"], shadow["ranks"], strict=True):
            for field in ("output_shape", "output_dtype", "output_digest"):
                if primary["result"][field] != replica["result"][field]:
                    raise RuntimeError(f"expert placements disagree on {field} at rank {primary['rank']}")
        markdown = render_report(summaries, mode=mode, trace_links=links, options=options,
                                 world_size=world_size, generated_checkpoint=generated_checkpoint)
        (work / report.name).write_text(markdown, encoding="utf-8")
        traces.mkdir(parents=True, exist_ok=True)
        report.parent.mkdir(parents=True, exist_ok=True)
        for link in links:
            name = Path(link).name
            os.replace(work / name, traces / name)
        os.replace(work / report.name, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("sim", "cluster"), required=True)
    parser.add_argument("--world-size", type=int,
                        help="number of ranks (defaults to full-scale simulation or the eligible fleet)")
    parser.add_argument("--fleet-config", default="configs/cluster_detected.json")
    parser.add_argument("--model-engine", choices=("minimesh", "mlx_lm"), default="minimesh",
                        help="decoder layer implementation for the generation workloads")
    parser.add_argument("--model-dir", help="local Qwen checkpoint directory on each worker; "
                        "simulation builds a deterministic fixture when omitted")
    parser.add_argument("--output-root", type=Path, default=Path.cwd(), help="parent directory for docs/ and traces/")
    parser.add_argument("--prompt-length", type=int, default=256)
    parser.add_argument("--microbatch-size", type=int, default=128)
    parser.add_argument("--decode-tokens", type=int, default=10)
    parser.add_argument("--moe-tokens-per-rank", type=int, default=32)
    parser.add_argument("--moe-hidden-width", type=int, default=32)
    parser.add_argument("--ep-routing", choices=("dynamic", "agreed"), default="dynamic")
    parser.add_argument("--seed", type=int, default=5)
    args = parser.parse_args(argv)
    options = {key: getattr(args, key) for key in
               ("prompt_length", "microbatch_size", "decode_tokens", "moe_tokens_per_rank",
                "moe_hidden_width", "ep_routing", "seed", "model_engine")}
    path = run_matrix(mode=args.mode, world_size=args.world_size, model_dir=args.model_dir,
                      fleet_config=args.fleet_config, output_root=args.output_root, options=options)
    print(path.read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
