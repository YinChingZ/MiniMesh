"""Generate greedy Qwen4 reference tokens with one resident stage at a time."""

import argparse
import gc
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

from minimesh.core.backend import MLXBackend, Qwen4Stage
from scripts.qwen4_q2_rank import start_guard
from scripts.slice_qwen4_pipeline import S2, plan_stages


def verify_weights(source, lock):
    for item in lock["files"]:
        if not item["path"].endswith(".safetensors"):
            continue
        shard = source / item["path"]
        if shard.stat().st_size != item["size"]:
            raise ValueError(f"size mismatch: {shard}")
        with shard.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != item["lfs"]["oid"]:
                raise ValueError(f"checksum mismatch: {shard}")


def run(source, output, trial_config, depths):
    from mlx_vlm.models.qwen4_exp.ple_storage import build_quantized_ple_manifest

    output.mkdir(parents=True, exist_ok=False)
    ranges, stages = plan_stages(source, depths)
    ple = output / "ple-store.json"
    build_quantized_ple_manifest(source, ple)
    backend = MLXBackend()
    stop, guard = start_guard(backend, output / "memory.jsonl")
    try:
        with (output / "stage_events.jsonl").open("w", buffering=1) as events, (
            output / "trials.jsonl"
        ).open("w", buffering=1) as trials:
            for trial_id, trial in enumerate(trial_config["trials"]):
                history = list(trial["ids"])
                if not history or trial["generate"] <= 0:
                    raise ValueError("oracle requires tokens to prefill and generate")
                caches = [None for _ in stages]
                offset = 0

                def forward(ids, project):
                    nonlocal offset
                    hidden = None
                    for rank, stage in enumerate(stages):
                        start = perf_counter()
                        active = {row["name"]: row["filename"] for row in stage["active"]}
                        runtime = Qwen4Stage(source, rank, ranges, weight_map=active,
                                             ple_manifest=ple if "ple" in stage else None)
                        if caches[rank] is None:
                            caches[rank] = runtime.fresh_state()
                        loaded = perf_counter()
                        hidden = runtime.forward([ids], hidden, caches[rank], offset, project=project)
                        finished = perf_counter()
                        del runtime
                        collected = gc.collect()
                        remaining = backend.release_allocator()
                        print(json.dumps(dict(
                            trial=trial_id, rank=rank, offset=offset, tokens=len(ids),
                            load_seconds=loaded-start, compute_seconds=finished-loaded,
                            remaining_bytes=remaining, gc_collected=collected,
                            mlx_peak_bytes=backend.peak_allocator_bytes(),
                        )), file=events)
                    offset += len(ids)
                    return hidden

                chunk = int(trial_config.get("chunk", 4096))
                if chunk < 1:
                    raise ValueError("chunk must be positive")
                for start in range(0, len(history), chunk):
                    first = forward(history[start:start+chunk], start+chunk >= len(history))
                last = first
                generated = []
                for token_index in range(trial["generate"]):
                    token = backend.greedy_token(last)
                    generated.append(token)
                    if token_index + 1 < trial["generate"]:
                        last = forward([token], True)
                print(json.dumps(dict(trial=trial_id, name=trial.get("name"),
                                      token_ids=generated)), file=trials)
                backend.save_decode_logits(output / f"logits_{trial_id}.safetensors", first, last)
    finally:
        stop.set()
        guard.join(timeout=3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--trials", required=True, type=Path)
    parser.add_argument("--hf-lock", required=True, type=Path)
    parser.add_argument("--depths", nargs="+", type=int, default=S2)
    args = parser.parse_args()
    verify_weights(args.source, json.loads(args.hf_lock.read_text()))
    run(args.source, args.output, json.loads(args.trials.read_text()), args.depths)


if __name__ == "__main__":
    main()
