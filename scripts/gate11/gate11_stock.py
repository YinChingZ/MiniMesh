"""Run the stock three- and seven-host baselines using the pinned local checkpoints."""
import os
from contextlib import ExitStack
import concurrent.futures
import json
from pathlib import Path
import shlex
import subprocess
import time

from gate11_run import disk_free, NODES, PYTHON, RAW, ROOT, SCRIPT_DIR, SSH, read, save

BIN = Path(PYTHON).parent
RUNS = [("q8", "tb-relay", 45340), ("q8", "en0-relay", 45370), ("q4", "en03", 45400)]


def ssh(node, text, **kw):
    return subprocess.run(SSH + [node, text], check=True, **kw)


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def job(model, fabric, port):
    disk = disk_free()
    out = RAW / "stock" / fabric
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "checkpoint.json"
    if dest.exists():
        if read(dest)["status"] == "complete":
            return True
        out.rename(out.with_name(f"{out.name}.attempt-{time.time_ns()}"))
        out.mkdir()
    run_id = f"{int(time.time())}-{port}"
    remote = f"/tmp/gate11-stock-{run_id}"
    marker = f"/tmp/g11r-{run_id}.sock"
    hostfile = out / "hosts.json"
    hosts = read(ROOT / "docs/gate9_external_baseline.json")["hosts"][fabric]
    save(hostfile, hosts)
    nodes = NODES[:len(hosts)]
    stage = [SCRIPT_DIR / "gate11_stock_worker.py"]
    save(dest, {"status": "starting", "run_id": run_id, "mini06_free_bytes": disk})
    print("START stock", model, fabric, flush=True)

    def deploy(node):
        ssh(node, f"mkdir -m 700 {remote}", timeout=8)
        files = stage
        if "relay" in fabric and node in ("mini03", "mini04"):
            files = [*files, SCRIPT_DIR / "gate11_relay.py", ROOT / "scripts/gate9_ring_relay.py"]
        subprocess.run(["scp", "-q", *map(str, files), f"{node}:{remote}/"], check=True, timeout=20)

    def collect(node):
        rank = nodes.index(node)
        return subprocess.run(["scp", "-q", f"{node}:{remote}/rank{rank}.json", str(out)], timeout=10,
                              capture_output=True).returncode

    with concurrent.futures.ThreadPoolExecutor() as pool:
        list(pool.map(deploy, nodes))
    relays = {}
    rc = None
    with ExitStack() as stack:
        if "relay" in fabric:
            physical_ip = os.environ.get("MINIMESH_RELAY_IP") or ("172.30.3.1" if fabric == "tb-relay" else os.environ.get("MINIMESH_CTRL_SUBNET_PREFIX", "192.0.2.10") + "3")
            for node, side in (("mini03", "left"), ("mini04", "right")):
                cmd = shlex.join([PYTHON, "-Bu", f"{remote}/gate11_relay.py", side, physical_ip, str(port+3), marker])
                log = stack.enter_context((out / f"relay_{side}.ndjson").open("wb"))
                err = stack.enter_context((out / f"relay_{side}.stderr").open("wb"))
                proc = subprocess.Popen(SSH + [node, f"exec {cmd}"], stdout=log, stderr=err)
                relays[side] = proc
                stack.callback(stop, proc)
        command = [str(BIN / "mlx.launch"), "--python", PYTHON, "--cwd", remote, "--backend", "ring",
                   "--hostfile", str(hostfile), "--starting-port", str(port),
                   "--env", "HF_HUB_OFFLINE=1", "--env", "PYTHONDONTWRITEBYTECODE=1",
                   f"{remote}/gate11_stock_worker.py", model, remote]
        if relays:
            command += ["--marker", marker]
        log = stack.enter_context((out / "stock.log").open("wb"))
        proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT)
        stack.callback(stop, proc)
        try:
            rc = proc.wait(timeout=550)
        except subprocess.TimeoutExpired:
            stop(proc)
        for p in relays.values():
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                stop(p)
    with concurrent.futures.ThreadPoolExecutor() as pool:
        retrieval = list(pool.map(collect, nodes))
    ranks = [read(out / f"rank{i}.json") for i in range(len(nodes)) if (out / f"rank{i}.json").exists()]
    ok = rc == 0 and retrieval == [0]*len(nodes) and all(len(r["trials"]) == 6 for r in ranks)
    save(dest, {"status": "complete" if ok else "failed", "returncode": rc, "mini06_free_bytes": disk,
                "run_id": run_id, "retrieval": retrieval, "ranks": ranks})
    print("DONE stock", model, fabric, ok, flush=True)
    return ok


if __name__ == "__main__":
    for model, fabric, port in RUNS:
        for attempt_port in (port, port + 220):
            try:
                if job(model, fabric, attempt_port):
                    break
            except Exception as exc:
                print("ERROR stock", model, fabric, type(exc).__name__, str(exc), flush=True)
                if "below guard" in str(exc):
                    raise
