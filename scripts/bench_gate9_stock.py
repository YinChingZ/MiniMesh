"""Warmed stock mlx_lm pipeline baseline. Run under mlx.launch on every host."""
import os

import argparse
import json
import re
import resource
import subprocess
import threading
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm.generate import generate_step, generation_stream
from mlx_lm.utils import sharded_load


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=("q8", "q4", "probe"))
    p.add_argument("fabric")
    args = p.parse_args()
    world = mx.distributed.init(strict=True, backend="ring")
    rank = world.rank()
    print("ready", rank, world.size(), flush=True)
    if args.model == "probe":
        total = mx.distributed.all_sum(mx.array(rank + 1), stream=mx.cpu).item()
        assert total == world.size() * (world.size() + 1) // 2
        return
    swaps = []
    stop = threading.Event()

    def sample():
        while True:
            raw = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
            m = re.search(r"used =\s*([0-9.]+)M", raw)
            if m:
                swaps.append(float(m[1]))
            if stop.wait(0.5):
                break

    t = threading.Thread(target=sample, daemon=True)
    t.start()
    root = Path(os.environ.get("MINIMESH_ROOT", Path(__file__).resolve().parents[1]))
    models_dir = Path(os.environ.get("MINIMESH_MODELS_DIR", Path.home() / "models"))
    reference = json.loads((root / "docs/GATE5_MEASUREMENTS.json").read_text())["models"][args.model]
    model, _ = sharded_load(str(models_dir / args.model), pipeline_group=world)
    prompt = mx.array(reference["prompt_ids"])
    results = []
    for n in [2, 64, 64]:
        mx.eval(mx.distributed.all_sum(mx.array(1), stream=mx.cpu))
        start = time.perf_counter()
        ids = []
        for token, _ in generate_step(prompt, model, max_tokens=n, prefill_step_size=64):
            ids.append(int(token))
            if len(ids) == 1:
                first = time.perf_counter()
            last = time.perf_counter()
        mx.synchronize(generation_stream)
        assert len(ids) == n
        if n == 64:
            results.append(
                {
                    "ids": ids,
                    "ttft_s": first - start,
                    "decode_s": last - first,
                    "parity": sum(x == y for x, y in zip(ids, reference["reference_ids"], strict=True)),
                }
            )
    stop.set()
    t.join()
    result = {
        "rank": rank,
        "world": world.size(),
        "trials": results,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "peak_host_swap_mib": max(swaps),
    }
    Path(f"/tmp/g9stock-{args.model}-{args.fabric}-{rank}.json").write_text(json.dumps(result))
    mx.eval(mx.distributed.all_sum(mx.array(1), stream=mx.cpu))


if __name__ == "__main__":
    main()
