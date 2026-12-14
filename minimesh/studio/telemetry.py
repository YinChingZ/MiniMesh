"""Read macmon and interface counters off the inference path, once per node."""
import json
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from .presets import ROOT


def command(node, module, *args):
    argv = [node["python312_path"], "-Bu", "-m", module, *args]
    if node["alias"] == "mini01":
        return argv
    root = os.environ.get("MINIMESH_STUDIO_RANK_ROOT", str(ROOT))
    return ["ssh", "-T", "-F", "/dev/null", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
            "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=2",
            node["ssh_host"], f"cd {shlex.quote(root)} && exec {shlex.join(argv)}"]


def host_samples(interfaces):
    paths = ("/opt/homebrew/bin/macmon", "/tmp/g9-macmon", "/tmp/g8d-macmon")
    binary = next((p for p in paths if os.access(p, os.X_OK)), None)
    from minimesh.core.memory_governor import probe_local_memory
    slow = {}
    proc = None
    try:
        if binary:
            proc = subprocess.Popen([binary, "pipe", "-i", "1000"], stdout=subprocess.PIPE, text=True)
        tick = 0
        while True:
            raw = json.loads(proc.stdout.readline()) if proc else {}
            if tick % 5 == 0:
                ports = {}
                for name, address in interfaces:
                    output = subprocess.check_output(["/sbin/ifconfig", name], text=True, timeout=2)
                    ports[name] = "status: active" in output and f"inet {address} " in output
                vm = subprocess.check_output(["/usr/bin/vm_stat"], text=True, timeout=2)
                import re
                wired = re.search(r"Pages wired down:\s*(\d+)", vm)
                pages = re.search(r"page size of (\d+) bytes", vm)
                swap = re.search(r"Swapouts:\s*(\d+)", vm)
                slow = dict(swap_out_bytes=int(swap[1])*int(pages[1]) if swap and pages else None,
                            interfaces=ports, wired_bytes=int(wired[1])*int(pages[1]) if wired and pages else None,
                            **probe_local_memory().as_dict())
            yield dict(**slow, disk_free_bytes=shutil.disk_usage(os.environ.get("MINIMESH_DISK_CHECK_PATH", Path.home())).free,
                       gpu_w=raw.get("gpu_power"), gpu_mhz=raw.get("gpu_freq_mhz"),
                       gpu_mem_bytes=raw.get("gpu_mem_in_use"), sampled=time.time())
            tick += 1
            if not proc:
                time.sleep(1)
    finally:
        if proc:
            proc.terminate()
            proc.wait()


class Monitor:
    def __init__(self, fleet):
        self.fleet = fleet
        self.latest = {}  # alias -> (coordinator monotonic arrival, host sample)
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.processes = set()
        for node in fleet["nodes"]:
            threading.Thread(target=self.watch, args=(node,), daemon=True).start()

    def watch(self, node):
        ports = [(p["interface"], p["address"].split("/")[0]) for link in self.fleet["links"]
                 for p in link if p["node"] == node["alias"]]
        while not self.stop.is_set():
            try:
                with subprocess.Popen(command(node, __name__, json.dumps(ports)), cwd=ROOT, text=True,
                                      stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
                    with self.lock:
                        self.processes.add(proc)
                        if self.stop.is_set():
                            proc.terminate()
                    try:
                        for line in proc.stdout:
                            row = json.loads(line)
                            with self.lock:
                                self.latest[node["alias"]] = (time.monotonic(), row)
                    finally:
                        with self.lock:
                            self.processes.discard(proc)
            except (OSError, ValueError):
                pass
            self.stop.wait(3)

    def snapshot(self):
        with self.lock:
            # Remote wall clocks can drift in either direction. Only receipt of a
            # new frame renews this lease, independent of clock adjustments.
            now = time.monotonic()
            return {k: dict(v) for k, (arrival, v) in self.latest.items() if now - arrival < 5}

    def close(self):
        self.stop.set()
        with self.lock:
            for proc in self.processes:
                proc.terminate()


if __name__ == "__main__":
    for sample in host_samples(json.loads(sys.argv[1])):
        print(json.dumps(sample), flush=True)
