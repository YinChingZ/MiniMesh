"""Retain mini06 free-space observations and stop the master if the guard trips."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

master = int(sys.argv[1])
raw = Path(__file__).resolve().parent / "gate11_raw"
raw.mkdir(exist_ok=True)
threshold = 10 * 1024**3


def stop_master():
    listing = subprocess.check_output(["ps", "-axo", "pid=,ppid="], text=True)
    relations = [tuple(map(int, line.split())) for line in listing.splitlines()]
    descendants = {master}
    old_count = 0
    while old_count != len(descendants):
        old_count = len(descendants)
        descendants.update(pid for pid, parent in relations if parent in descendants)
    for pid in sorted(descendants - {master}, reverse=True):
        try:
            os.kill(pid, signal.SIGINT)
        except ProcessLookupError:
            pass
    os.kill(master, signal.SIGTERM)


with (raw / "mini06_disk.ndjson").open("a", buffering=1) as audit:
    while True:
        try:
            os.kill(master, 0)
        except ProcessLookupError:
            break
        try:
            value = subprocess.check_output(
                ["ssh", "-F", "/dev/null", "-o", "BatchMode=yes",
                 "-o", "ConnectTimeout=4", os.environ.get("MINIMESH_DISK_CHECK_HOST", "mini06"), f"df -k {os.environ.get('MINIMESH_DISK_CHECK_PATH', '$HOME')}"],
                text=True, timeout=8,
            )
            free = int(value.splitlines()[-1].split()[3]) * 1024
            audit.write(json.dumps({"utc_ns": time.time_ns(), "free_bytes": free}) + "\n")
        except (subprocess.SubprocessError, ValueError, IndexError) as exc:
            audit.write(json.dumps({"utc_ns": time.time_ns(), "error": str(exc)}) + "\n")
        else:
            if free < threshold:
                (raw / "DISK_GUARD").write_text(str(free) + "\n")
                stop_master()
                break
        time.sleep(5)
