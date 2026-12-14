"""Run a Qwen4 rank with system Wired, swap, and MLX telemetry."""

import argparse
from collections import deque
from contextlib import ExitStack
import ctypes
from functools import cache
import json
import os
from pathlib import Path
import plistlib
from resource import RUSAGE_SELF, getrusage
from shutil import disk_usage
import signal
import subprocess
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter, perf_counter_ns, sleep, time_ns

from minimesh.core.backend import MLXBackend, Qwen4Stage
from minimesh.engine.qwen4_pipeline import Qwen4Pipeline, ring_transport
from minimesh.profiler.tracer import Tracer

WIRED_LIMIT_BYTES = 12000 * 2**20
SWAP_BURST_BYTES = 64 * 2**20


class VMStatistics64(ctypes.Structure):
    # Layout from mach/vm_statistics.h, including unused fields for alignment.
    _fields_ = [
        ("free", ctypes.c_uint32), ("active", ctypes.c_uint32),
        ("inactive", ctypes.c_uint32), ("wired", ctypes.c_uint32),
        ("zero_fill", ctypes.c_uint64), ("reactivations", ctypes.c_uint64),
        ("pageins", ctypes.c_uint64), ("pageouts", ctypes.c_uint64),
        ("faults", ctypes.c_uint64), ("cow", ctypes.c_uint64), ("lookups", ctypes.c_uint64),
        ("hits", ctypes.c_uint64), ("purges", ctypes.c_uint64),
        ("purgeable", ctypes.c_uint32), ("speculative", ctypes.c_uint32),
        ("decompressions", ctypes.c_uint64), ("compressions", ctypes.c_uint64),
        ("swapins", ctypes.c_uint64), ("swapouts", ctypes.c_uint64),
        ("compressor", ctypes.c_uint32), ("throttled", ctypes.c_uint32),
        ("file_backed", ctypes.c_uint32), ("anonymous", ctypes.c_uint32),
        ("uncompressed_in_compressor", ctypes.c_uint64),
    ]


@cache
def vm_sampler():
    system = ctypes.CDLL(None)
    system.mach_host_self.restype = ctypes.c_uint32
    sample = system.host_statistics64
    sample.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(VMStatistics64),
                       ctypes.POINTER(ctypes.c_uint32)]
    sample.restype = ctypes.c_int
    return sample, system.mach_host_self(), os.sysconf("SC_PAGE_SIZE")


def vm_sample():
    # Sample the same counters as vm_stat without launching a process in TTFT.
    sample, host, page_size = vm_sampler()
    stats = VMStatistics64()
    expected = ctypes.sizeof(stats) // ctypes.sizeof(ctypes.c_uint32)
    count = ctypes.c_uint32(expected)
    result = sample(host, 4, ctypes.byref(stats), ctypes.byref(count))  # HOST_VM_INFO64
    if result != 0 or count.value != expected:
        raise RuntimeError(f"host VM counters unavailable ({result}, {count.value})")
    return {
        "system_wired_bytes": stats.wired * page_size,
        "swapin_bytes": stats.swapins * page_size,
        "swapout_bytes": stats.swapouts * page_size,
        "pageins": stats.pageins,
        "page_size": page_size,
        "file_backed_pages": stats.file_backed,
        "active_pages": stats.active,
        "inactive_pages": stats.inactive,
        "speculative_pages": stats.speculative,
    }


def start_guard(backend, logfile, *, strict_swap=False, disk_reserve=None):
    limit = subprocess.check_output(["/usr/sbin/sysctl", "-n", "iogpu.wired_limit_mb"], text=True).strip()
    if limit != "12800":
        raise RuntimeError(f"unexpected Wired ceiling {limit}")
    done = Event()
    ready = Event()

    def sample():
        previous = None
        recent_swap = deque()
        swapout_streak = 0
        with logfile.open("w", buffering=1) as out:
            while not done.is_set():
                try:
                    sample = vm_sample()
                    sample.update(epoch_ns=time_ns(), monotonic_ns=perf_counter_ns(),
                                  mlx_peak_bytes=backend.peak_allocator_bytes())
                    if disk_reserve is not None:
                        sample["disk_free_bytes"] = disk_usage(logfile.parent).free
                    if previous is not None:
                        sample["swap_interval_bytes"] = sum(sample[k] - previous[k]
                                                           for k in ("swapin_bytes", "swapout_bytes"))
                        swapout_streak = (swapout_streak + 1
                                          if sample["swapout_bytes"] > previous["swapout_bytes"] else 0)
                    total_swap = sample["swapin_bytes"] + sample["swapout_bytes"]
                    stamp = sample["monotonic_ns"]
                    recent_swap.append((stamp, total_swap))
                    while len(recent_swap) > 1 and recent_swap[1][0] <= stamp - 2*10**9:
                        recent_swap.popleft()
                    sample["swap_window_bytes"] = total_swap - recent_swap[0][1]
                    if sample["system_wired_bytes"] >= WIRED_LIMIT_BYTES:
                        sample["abort"] = "wired_limit"
                    elif sample["mlx_peak_bytes"] is None:
                        sample["abort"] = "mlx_telemetry_unavailable"
                    elif sample["mlx_peak_bytes"] >= WIRED_LIMIT_BYTES:
                        sample["abort"] = "mlx_peak_limit"
                    elif disk_reserve is not None and sample["disk_free_bytes"] < disk_reserve:
                        sample["abort"] = "disk_reserve"
                    elif strict_swap and swapout_streak >= 2:
                        sample["abort"] = "sustained_swapout"
                    elif sample["swap_window_bytes"] >= SWAP_BURST_BYTES:
                        sample["abort"] = "swap_burst"
                    print(json.dumps(sample), file=out)
                    if "abort" in sample:
                        os.fsync(out.fileno())
                        os._exit(75)
                    previous = sample
                except Exception as error:
                    print(json.dumps(dict(epoch_ns=time_ns(), abort="monitor_failed", error=str(error))), file=out)
                    os.fsync(out.fileno())
                    os._exit(75)
                ready.set()
                done.wait(0.2)

    thread = Thread(target=sample, daemon=True)
    thread.start()
    if not ready.wait(5):
        raise TimeoutError("memory guard failed to start")
    return done, thread


def start_power(binary, directory):
    raw_path = directory / "macmon.jsonl"
    stderr = (directory / "macmon.stderr").open("w")
    try:
        proc = subprocess.Popen([str(binary), "pipe", "-i", "200"], stdout=subprocess.PIPE,
                                stderr=stderr, text=True, bufsize=1)
    finally:
        stderr.close()
    first = Event()
    stopping = Event()

    def samples():
        with raw_path.open("w", buffering=1) as out:
            for line in proc.stdout:
                sample = json.loads(line)
                if not isinstance(sample.get("gpu_power"), (int, float)) or "gpu_freq_mhz" not in sample:
                    break
                print(json.dumps(dict(monotonic_ns=perf_counter_ns(), sample=sample)), file=out)
                first.set()
            if not stopping.is_set():
                print(json.dumps(dict(monotonic_ns=perf_counter_ns(), abort="macmon_stream_closed")), file=out)
                os.fsync(out.fileno())
                os._exit(76)

    thread = Thread(target=samples, daemon=True)
    thread.start()
    if not first.wait(5):
        stopping.set()
        proc.terminate()
        proc.wait(timeout=3)
        raise TimeoutError("macmon did not return a sample")
    return proc, stopping, thread


def cold_ple_manifest(stage, scratch):
    source = json.loads((stage / "ple-store.json").read_text())
    if source["source_root"] != "." or source["layout"] != "safetensors_ranges":
        raise ValueError("cold-cache measurement requires rank-local PLE extents")
    files = {value["file"] for shard in source["shards"] for value in shard.values()
             if isinstance(value, dict)}
    clone = ctypes.CDLL(None, use_errno=True).clonefile
    clone.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    for name in sorted(files):
        if Path(name).name != name:
            raise ValueError("PLE storage path escapes the stage directory")
        if clone(os.fsencode(stage / name), os.fsencode(scratch / name), 0) != 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error), name)
    manifest = scratch / "ple-store.json"
    manifest.write_text(json.dumps(source))
    return manifest


def ple_residency(stage):
    """Inspect resident VM pages without reading PLE tensor data."""
    libc = ctypes.CDLL(None, use_errno=True)
    page_size = os.sysconf("SC_PAGE_SIZE")
    native = next(layer.ple.ple_embedding.ngram_embedding for layer in stage.layers if "ple" in layer)
    resident = total = 0
    for _, _, fields in native._shards:
        for array in fields.values():
            start = array.ctypes.data
            base = start - start % page_size
            length = start - base + array.nbytes
            entries = (length + page_size - 1) // page_size
            flags = (ctypes.c_ubyte * entries)()
            if libc.mincore(ctypes.c_void_p(base), ctypes.c_size_t(length), flags) != 0:
                error = ctypes.get_errno()
                raise OSError(error, os.strerror(error))
            total += entries
            resident += sum(bool(value & 1) for value in flags)
    return {"resident_mapping_pages": resident, "mapping_pages": total, "page_size_bytes": page_size}


def prefill_io_sample(*, before=False):
    vm = None if before else vm_sample()
    raw = subprocess.check_output(
        ["/usr/sbin/ioreg", "-a", "-r", "-c", "IOBlockStorageDriver", "-l", "-w", "0"],
        timeout=3,
    )
    drivers = plistlib.loads(raw)
    counters = [entry["Statistics"]["Bytes (Read)"] for entry in drivers
                if "Bytes (Read)" in entry.get("Statistics", {})]
    if before:
        vm = vm_sample()
    return {"pageins": vm["pageins"], "rank_major_faults": getrusage(RUSAGE_SELF).ru_majflt,
            "disk_read_bytes": sum(counters) if counters else None}


def run_trials(pipeline, config, directory):
    backend = pipeline.net.backend
    chunk = int(config.get("chunk", 4096))
    batch = int(config.get("batch", 1))
    if chunk < 1 or batch < 1 or batch != 1 and pipeline.mtp_k:
        raise ValueError("invalid Qwen4 trial chunk or batch")
    step = 0

    def greedy(logits):
        if pipeline.mtp_k:
            return [logits]
        return [backend.greedy_token(logits[i:i + 1]) for i in range(batch)]

    def execute(op, **kwargs):
        nonlocal step
        output = pipeline.execute(step, dict(op=op, **kwargs))
        step += 1
        return output

    def prefill(prompt, project):
        nonlocal step
        pending = deque()
        first_step = step
        for start in range(0, len(prompt), chunk):
            end = start + chunk
            pending.append(pipeline.submit(step, dict(
                op="forward", ids=[prompt[start:end]] * batch, project=project and end >= len(prompt),
            )))
            step += 1
            if len(pending) == 2:
                pipeline.collect(pending.popleft())
        result = pipeline.collect(pending.popleft())
        return result, [first_step, step]

    committed = []
    use_initial = config.get("use_initial_state", False)
    if use_initial and (pipeline.offset or pipeline.prefix is not None):
        raise ValueError("the initial trial requires a fresh pipeline")
    with (directory / "trials.jsonl").open("w", buffering=1) as out:
        if config.get("settle_system_io"):
            # Finish startup and observe an idle I/O interval before the first request.
            # This phase performs no model operations and is excluded from TTFT.
            previous = vm_sample()["pageins"]
            observations = []
            for _ in range(20):
                sleep(1)
                current = vm_sample()["pageins"]
                observations.append(current - previous)
                if len(observations) >= 2 and max(observations[-2:]) <= 25:
                    break
                previous = current
            (directory / "startup_pageins.json").write_text(json.dumps(observations) + "\n")
        for number, trial in enumerate(config["trials"]):
            prompt = trial["ids"]
            new = int(trial["generate"])
            if not prompt or new < 1:
                raise ValueError("trials require input and output tokens")
            prefix = trial.get("save_prefix", 0)
            restore = trial.get("restore_prefix", 0)
            if min(prefix, restore) < 0 or max(prefix, restore) >= len(prompt) or prefix and prefix < restore:
                raise ValueError("the requested prefix must leave a nonempty suffix")
            if prefix % chunk or restore % chunk:
                raise ValueError("Qwen4 prefix snapshots require a complete prefill chunk boundary")
            if restore and prompt[:restore] != committed:
                raise ValueError("requested tokens do not match the saved prefix")
            initial_pages = (ple_residency(pipeline.stage)
                             if config.get("cold_ple") or config.get("observe_ple") else None)
            io_before = (prefill_io_sample(before=True)
                         if config.get("cold_ple") or config.get("observe_system_io") else None)
            start = perf_counter()
            wall_start = time_ns()
            mono_start = perf_counter_ns()
            if number or restore or not use_initial:
                execute("restore" if restore else "reset")
            prefill_steps = []
            if prefix:
                if prefix > restore:
                    _, prefix_steps = prefill(prompt[restore:prefix], False)
                    prefill_steps.append(prefix_steps)
                execute("save")
                committed = prompt[:prefix]
            logits, suffix_steps = prefill(prompt[prefix or restore:], True)
            prefill_steps.append(suffix_steps)
            current = greedy(logits)
            token = current[0]
            batch_tokens = [[value] for value in current]
            tokens = batch_tokens[0]
            first_token = perf_counter()
            io_after = prefill_io_sample() if io_before is not None else None
            prefill_io = None if io_after is None else {
                key: io_after[key] - value if value is not None and io_after[key] is not None else None
                for key, value in io_before.items()
            }
            first_logits = logits
            all_logits = [logits] if config.get("save_all_logits") else None
            decode_seconds = []
            rounds = []
            decode_mono_start = perf_counter_ns()
            proposal = None
            proposal_step = None
            while len(tokens) < new and pipeline.mtp_k:
                decode_start = perf_counter()
                remaining = new - len(tokens)
                if proposal is None:
                    proposal_step = step
                    proposal = pipeline.propose(step, token, min(pipeline.mtp_k, remaining))
                    step += 1
                proposed = perf_counter()
                verify_step = step
                if pipeline.fast_mtp:
                    retained, following = pipeline.verify_fast(step, proposal, remaining)
                    token = following[0]
                    step += 1
                    verified = done = perf_counter()
                    commit_step = None
                else:
                    retained, token = pipeline.verify(step, proposal)
                    step += 1
                    verified = perf_counter()
                    execute("mtp_commit", retained=retained)
                    commit_step = step - 1
                    done = perf_counter()
                    following = None
                delivered = [*proposal[1:retained], token][:remaining]
                tokens.extend(delivered)
                rounds.append(dict(proposal_step=proposal_step, verify_step=verify_step, commit_step=commit_step,
                                   proposal=proposal, accepted=retained - 1, retained=retained,
                                   delivered=delivered, reward=token,
                                   proposal_seconds=proposed-decode_start,
                                   verify_seconds=verified-proposed, commit_seconds=done-verified))
                decode_seconds.append(done - decode_start)
                proposal, proposal_step = following, verify_step
            for _ in range(new - len(tokens)):
                decode_start = perf_counter()
                logits = execute("forward", ids=[[value] for value in current], project=True)
                current = greedy(logits)
                for sequence, value in zip(batch_tokens, current, strict=True):
                    sequence.append(value)
                if all_logits is not None:
                    all_logits.append(logits)
                decode_seconds.append(perf_counter() - decode_start)
            print(json.dumps(dict(trial=number, name=trial.get("name"), prompt_tokens=len(prompt),
                                  token_ids=tokens, reused_tokens=restore, ttft_seconds=first_token-start,
                                  batch=batch, batch_token_ids=batch_tokens,
                                  start_epoch_ns=wall_start, end_epoch_ns=time_ns(),
                                  start_monotonic_ns=mono_start, end_monotonic_ns=perf_counter_ns(),
                                  prefill_steps=prefill_steps, decode_seconds=decode_seconds,
                                  mtp_k=pipeline.mtp_k, mtp_rounds=rounds,
                                  decode_start_monotonic_ns=decode_mono_start,
                                  ple_page_residency_before=initial_pages,
                                  requested_cache_phase=trial.get("phase"),
                                  mini01_prefill_system_io_delta=prefill_io)), file=out)
            if config.get("save_logits") and not pipeline.mtp_k:
                backend.save_decode_logits(directory / f"logits_{number}.safetensors", first_logits, logits, all_logits)
        execute("stop")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, type=Path)
    parser.add_argument("--cluster", required=True, type=Path)
    parser.add_argument("--plane", required=True, choices=("tb4", "gige"))
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--trials", type=Path)
    parser.add_argument("--macmon", type=Path)
    parser.add_argument("--mtp-k", type=int, choices=range(1, 6), default=0)
    parser.add_argument("--mtp-verify-mode", choices=("batched", "serial"), default="batched")
    parser.add_argument("--audit-logits", action="store_true")
    parser.add_argument("--q4-guard", action="store_true")
    parser.add_argument("--disk-reserve-gib", type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "rank.pid").write_text(f"{os.getpid()}\n")

    def terminate(_signum, _frame):
        raise SystemExit(143)

    signal.signal(signal.SIGTERM, terminate)
    backend = MLXBackend()
    reserve = None if args.disk_reserve_gib is None else args.disk_reserve_gib * 2**30
    guard, monitor = start_guard(backend, args.output / "memory.jsonl",
                                 strict_swap=args.q4_guard, disk_reserve=reserve)
    power = None
    resources = ExitStack()
    try:
        if args.macmon:
            power = start_power(args.macmon.resolve(), args.output)
        trials = json.loads(args.trials.read_text()) if args.trials else None
        manifest = None
        if trials and trials.get("cold_ple"):
            clone_dir = resources.enter_context(TemporaryDirectory(dir=args.stage.parent))
            manifest = cold_ple_manifest(args.stage, Path(clone_dir))
        stage_config = json.loads((args.stage / "pp_stage.json").read_text())
        if stage_config.get("pipe2"):
            Qwen4Stage.configure_resident_runtime(backend, stage_config["rank"])
        started = perf_counter()
        stage = Qwen4Stage(args.stage, ple_manifest=manifest)
        if stage_config.get("pipe2"):
            (args.output / "stage_load.json").write_text(json.dumps(dict(
                seconds=perf_counter()-started, ready_epoch_ns=time_ns(),
                system_io_counters=prefill_io_sample(),
            )) + "\n")
        cluster = json.loads(args.cluster.read_text())
        with (args.output / "steps.jsonl").open("w", buffering=1) as out:
            def record(event):
                print(json.dumps({"epoch_ns": time_ns(), **event}), file=out)
            tracer = Tracer(stage.rank)
            try:
                with ring_transport(stage.rank, cluster, args.port, stage.backend, args.plane, tracer) as net:
                    tracer.calibrate(net, ring=True, samples=9, timeout=90)
                    def audit(step, logits):
                        stage.backend.save_decode_logits(args.output / f"verify_{step}.safetensors",
                                                         logits[:, :1], logits[:, -1:], [logits])

                    pipeline = Qwen4Pipeline(stage, net, record, mtp_k=args.mtp_k,
                                             verify_mode=args.mtp_verify_mode,
                                             audit=audit if args.audit_logits else None)
                    if stage.rank == 0:
                        run_trials(pipeline, trials, args.output)
                    else:
                        pipeline.serve()
            finally:
                (args.output / "transport_trace.json").write_text(json.dumps(tracer.snapshot()))
    finally:
        resources.close()
        guard.set()
        monitor.join(timeout=3)
        if power is not None:
            process, stopping, thread = power
            stopping.set()
            process.terminate()
            process.wait(timeout=3)
            thread.join(timeout=3)


if __name__ == "__main__":
    main()
