"""Stock MLX/MLX-LM baseline driver with phase markers and incremental trials."""
import os
import argparse
import json
import re
import resource
import socket
import subprocess
import threading
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm.generate import generate_step, generation_stream
from mlx_lm.utils import sharded_load


def replace_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False) + "\n")
    tmp.replace(path)


def mark(path, phase):
    if path:
        with socket.socket(socket.AF_UNIX) as s:
            s.settimeout(5)
            s.connect(path)
            s.sendall((phase + "\n").encode())
            if s.recv(8) != b"OK\n":
                raise RuntimeError(f"relay marker failed for {phase}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["q8", "q4"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--marker")
    args = parser.parse_args()
    world = mx.distributed.init(strict=True, backend="ring")
    rank = world.rank()
    marker = args.marker if rank == 2 else None
    mark(marker, "mlx_init_return_rank2")
    print("ready", rank, world.size(), flush=True)
    stop = threading.Event()
    samples = []

    def sample_swap():
        while not stop.is_set():
            started = time.time_ns()
            s = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
            match = re.search(r"used =\s*([0-9.]+)([KMG])", s)
            if match:
                used = float(match[1]) * {"K": 1/1024, "M": 1, "G": 1024}[match[2]]
                peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                samples.append({"utc_ns": started, "swap_mib": used, "process_peak_rss_bytes": peak})
            stop.wait(.5)

    sampler = threading.Thread(target=sample_swap, daemon=True)
    sampler.start()
    root = Path(os.environ.get("MINIMESH_ROOT", Path(__file__).resolve().parents[2]))
    models_dir = Path(os.environ.get("MINIMESH_MODELS_DIR", Path.home() / "models"))
    reference = json.loads((root / "docs/GATE5_MEASUREMENTS.json").read_text())["models"][args.model]
    model, _ = sharded_load(str(models_dir / args.model), pipeline_group=world)
    mark(marker, "weights_loaded_rank2")
    prompt = mx.array(reference["prompt_ids"])
    results = []
    path = args.folder / f"rank{rank}.json"
    try:
        for i in range(6):
            # Fence traffic is independently bracketed by markers on the relay node.
            mark(marker, f"trial{i}_fence_begin")
            mx.eval(mx.distributed.all_sum(mx.array(1), stream=mx.cpu))
            mark(marker, f"trial{i}_prefill_begin")
            start_utc = time.time_ns()
            start = time.perf_counter_ns()
            ids = []
            for token, _ in generate_step(prompt, model, max_tokens=64, prefill_step_size=64):
                stamp = time.perf_counter_ns()
                ids.append(int(token))
                if len(ids) == 1:
                    first = stamp
                    mark(marker, f"trial{i}_first_yield")
                last = stamp
            mx.synchronize(generation_stream)
            end_utc = time.time_ns()
            mark(marker, f"trial{i}_synchronized")
            assert len(ids) == 64
            usage = resource.getrusage(resource.RUSAGE_SELF)
            result = {"trial": i, "warmup": not i, "ids": ids,
                      "ttft_s": (first-start)/1e9, "decode_s": (last-first)/1e9,
                      "parity_vs_minimesh": sum(x == y for x,y in zip(ids, reference["reference_ids"], strict=True)),
                      "start_utc_ns": start_utc, "end_utc_ns": end_utc,
                      "process_peak_rss_to_date_bytes": usage.ru_maxrss}
            results.append(result)
            replace_json(path, {"rank": rank, "world": world.size(), "trials": results, "swap_samples": list(samples)})
        mark(marker, "final_fence_begin")
        mx.eval(mx.distributed.all_sum(mx.array(1), stream=mx.cpu))
        mark(marker, "final_fence_return_rank2")
    finally:
        stop.set()
        sampler.join(timeout=3)
        if results:
            replace_json(path, {"rank": rank, "world": world.size(), "trials": results, "swap_samples": samples})


if __name__ == "__main__":
    main()
