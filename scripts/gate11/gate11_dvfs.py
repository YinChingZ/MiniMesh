"""Calibrate telemetry, test observer load, and run the physical Gate 11 pair."""
import concurrent.futures
from contextlib import ExitStack
from datetime import datetime
import json
import shlex
import subprocess
from statistics import median
import time

from gate11_run import ORIG, PYTHON, RAW, ROOT, SSH, Telemetry, disk_free, macmon_path, read, save

PAIR = ["mini02", "mini03"]
GAPS = [0, 4, 5, 6, 7, 8, 10, 25, 100, 300, 500, 850]
OUT = RAW / "E"


def probes():
    results = {}
    for interval in (1, 50, 100, 200, 500):
        def sample(node):
            macmon = macmon_path(node)
            opts = [macmon, "pipe", "-i", str(interval), "-s", "10"]
            data = subprocess.check_output(SSH + [node, shlex.join(opts)], timeout=16, text=True)
            rows = [json.loads(line) for line in data.splitlines()]
            times = [datetime.fromisoformat(r["timestamp"]).timestamp() for r in rows]
            deltas_ms = [(b-a)*1000 for a, b in zip(times, times[1:])]
            if len(rows) != 10:
                raise ValueError(f"missing macmon samples at {interval} ms on {node}")
            help_txt = subprocess.check_output(SSH+[node, f"{macmon} pipe --help"], timeout=10, text=True)
            version = subprocess.check_output(SSH+[node, f"{macmon} --version"], timeout=10, text=True).strip()
            return dict(delta_ms=deltas_ms, median_ms=median(deltas_ms), help=help_txt, version=version)
        with concurrent.futures.ThreadPoolExecutor() as pool:
            results[str(interval)] = dict(zip(PAIR, pool.map(sample, PAIR), strict=True))
        save(OUT / "interval_probe.json", results)
    return results


def terminate(processes):
    for p in processes:
        if p.poll() is None:
            p.terminate()
    for p in processes:
        try:
            p.wait(timeout=6)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def pair_run(name, gaps, count, interval):
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    dest = folder / "checkpoint.json"
    if dest.exists() and read(dest)["status"] == "complete":
        return read(dest)
    disk = disk_free()
    utc = time.time_ns()
    remote = f"/tmp/gate11-pair-{utc}"
    prefix = f"env PYTHONPATH={ROOT} MINIMESH_BACKEND=mlx PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1"
    coordinator_prompt = folder / "prompt.json"
    save(coordinator_prompt, ORIG)

    def deploy(node):
        subprocess.run(SSH + [node, f"mkdir -m 700 -p {remote}/scripts {remote}/configs"], check=True, timeout=10)
        for src, target in ((ROOT / "scripts/bench_gate8c_pair.py", "scripts"),
                            (ROOT / "configs/cluster_tb7.json", "configs"), (coordinator_prompt, ".")):
            subprocess.run(["scp", "-q", str(src), f"{node}:{remote}/{target}/"], check=True, timeout=12)

    with concurrent.futures.ThreadPoolExecutor() as pool:
        list(pool.map(deploy, PAIR))
    print("START DVFS", name, flush=True)
    status = dict(status="starting", interval_ms=interval, gaps=gaps, repeats=count, mini06_free_bytes=disk,
                  remote_directory=remote)
    save(dest, status)
    with ExitStack() as stack:
        telemetry = Telemetry(folder / "power", PAIR, interval).start(stack) if interval else None
        processes = []
        stack.callback(terminate, processes)
        for rank, node in enumerate(PAIR):
            args = [PYTHON, "-Bu", f"{remote}/scripts/bench_gate8c_pair.py",
                    "--dvfs-sweep", "--checkpoint", "--idle-ms", *map(str, gaps),
                    "--repeats", str(count), "--rank", str(rank), "--port", str(45671 + utc % 1000),
                    "--prompt", f"{remote}/prompt.json", "--output", f"{remote}/result"]
            log = stack.enter_context((folder / f"lane{rank}.log").open("wb"))
            processes.append(subprocess.Popen(SSH+[node, f"exec {prefix} {shlex.join(args)}"], stdout=log, stderr=subprocess.STDOUT))
        deadline = time.monotonic()+620
        returncodes = []
        for process in processes:
            try:
                returncodes.append(process.wait(timeout=max(1, deadline-time.monotonic())))
            except subprocess.TimeoutExpired:
                returncodes.append(None)
        time.sleep(1.2 if interval else 0)
        if telemetry:
            rows = dict(telemetry.readings())
            save(folder / "device_samples.json", rows)
    results = {}
    for node in PAIR:
        for item in ("result.json", "checkpoint.json"):
            path = folder / f"{node}_{item}"
            rc = subprocess.run(["scp", "-q", f"{node}:{remote}/result/{item}", str(path)],
                                capture_output=True, timeout=15).returncode
            if rc == 0:
                results[node] = read(path)
                break
    full = returncodes == [0, 0] and len(results) == 2 and all(
        len(r["samples"]) == len(gaps)*4*(count+3) for r in results.values())
    status.update(status="complete" if full else "failed", worker_returncodes=returncodes, lanes=results)
    save(dest, status)
    print("DONE DVFS", name, full, flush=True)
    return status


def groups(result):
    out = {}
    for node, lane in result["lanes"].items():
        for row in lane["samples"]:
            if row["trial"] < 0:
                continue
            group = node, row["gap_ms"], row["rows"], row["active"]
            out.setdefault(group, []).append(row["total_ms"])
    return {key: median(values) for key, values in out.items()}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    probes()
    pilot_gaps = [0, 25, 100]
    controls = []
    chosen = 500
    for interval in (100, 200, 500):
        off_before = pair_run(f"pilot_{interval}_control_before", pilot_gaps, 10, None)
        on = pair_run(f"pilot_{interval}_sampled", pilot_gaps, 10, interval)
        off_after = pair_run(f"pilot_{interval}_control_after", pilot_gaps, 10, None)
        stable = False
        differences = []
        if all(p["status"] == "complete" for p in (off_before, on, off_after)):
            mids = [groups(p) for p in (off_before, on, off_after)]
            for key in mids[0]:
                ref = (mids[0][key]+mids[2][key])/2
                differences.append(dict(node=key[0], gap_ms=key[1], rows=key[2], active=key[3],
                                        control_ms=ref, sampled_ms=mids[1][key],
                                        relative_delta=mids[1][key]/ref-1))
            shifts = [abs(r["relative_delta"]) for r in differences]
            stable = median(shifts) <= .05 and max(shifts) <= .10
        controls.append(dict(interval_ms=interval, stable=stable, differences=differences))
        save(OUT / "observer_calibration.json",
             dict(criteria="median |relative delta| <= 5%, maximum <= 10%, comparing two unmonitored control runs",
                  candidates=controls, selected_ms=interval if stable else None))
        if stable:
            chosen = interval
            break
    result = pair_run("full", GAPS, 30, chosen)
    if result["status"] != "complete":
        raise RuntimeError("Gate 11 DVFS pair incomplete")


if __name__ == "__main__":
    main()
