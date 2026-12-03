#!/usr/bin/env python3
"""Measure the real TCP transport over the MiniMesh Ethernet interfaces."""
import os

import argparse
from collections import deque
import json
from pathlib import Path
import select
import shlex
import socket
import statistics
import subprocess
import sys
import time

from minimesh.core.backend import get_backend
from minimesh.core.memory_governor import MemoryGovernor
from minimesh.core.protocol import FrameHeader, MsgType, QuantMode
from minimesh.transport.tcp_async import TCPTransport


PYTHON = os.environ.get("MINIMESH_PYTHON", sys.executable)
CHECKOUT = os.environ.get("MINIMESH_ROOT", str(Path(__file__).resolve().parents[1]))
CTRL_PREFIX = os.environ.get("MINIMESH_CTRL_SUBNET_PREFIX", "192.0.2.10")
CTRL_SOURCE_IP = os.environ.get("MINIMESH_CTRL_SOURCE_IP", f"{CTRL_PREFIX}1")
SIZES = (8, 64, 512)
MODES = (QuantMode.BF16, QuantMode.FP16, QuantMode.INT8)
COUNT, WARMUP, TRIALS, TIMEOUT = 12, 3, 3, 20
RESERVATION = 256 * 2**20


def admit():
    profile = MemoryGovernor().probe()
    if profile.pressure == "critical" or profile.safe_bytes < RESERVATION:
        raise MemoryError(f"{profile.hostname}: link probe needs {RESERVATION} B, safe={profile.safe_bytes}")
    return profile


def exchange(net, sizes=SIZES, modes=MODES):
    be = net.backend
    signal = be.zeros((1,), "uint8")
    results = []
    rtt = []
    for step in range(20):
        if net.rank == 0:
            start = time.perf_counter()
            net.send(signal, 1, step, QuantMode.RAW).result(TIMEOUT)
            net.recv(1, step).result(TIMEOUT)
            if step >= 3:
                rtt.append((time.perf_counter() - start) * 1000)
        else:
            net.recv(0, step).result(TIMEOUT)
            net.send(signal, 0, step, QuantMode.RAW).result(TIMEOUT)
    for direction in range(2):
        for size in sizes:
            for mode in modes:
                shape = (size * 1024 // (2 * 1024), 1024)
                dtype = "float16" if mode == QuantMode.FP16 else "bfloat16"
                value = be.cast(be.zeros(shape) + 0.25, dtype)
                be.eval(value)
                receiver = 1 - direction
                flow = (direction * len(sizes) + sizes.index(size)) * len(modes) + modes.index(mode)
                base = 100 + flow * 100
                header = FrameHeader.from_layout(MsgType.DATA, direction, base, shape, dtype, mode)
                timings = []
                for trial, count in enumerate((WARMUP, *([COUNT] * TRIALS))):
                    tag = base + trial * 20
                    if net.rank == direction:
                        net.recv(receiver, tag).result(TIMEOUT)
                        start = time.perf_counter()
                        pending = deque()
                        for i in range(count):
                            if len(pending) == 2:
                                pending.popleft().result(TIMEOUT)
                            pending.append(net.send(value, receiver, tag + i + 1, mode))
                        for sent in pending:
                            sent.result(TIMEOUT)
                        net.recv(receiver, tag + count + 1).result(TIMEOUT)
                        timings.append(time.perf_counter() - start)
                    else:
                        net.send(signal, direction, tag, QuantMode.RAW).result(TIMEOUT)
                        for i in range(count):
                            received = net.recv(direction, tag + i + 1).result(TIMEOUT)
                            if received.shape != shape or be.dtype(received) != dtype:
                                raise RuntimeError("link probe received unexpected shape or dtype")
                            if i == 0 and not .2475 <= received[0, 0].item() <= .2525:
                                raise RuntimeError("link probe received unexpected values")
                        net.send(signal, direction, tag + count + 1, QuantMode.RAW).result(TIMEOUT)
                if net.rank == direction:
                    elapsed = statistics.median(timings[1:])
                    results.append(dict(direction="out" if direction == 0 else "in", size_kib=size,
                                        mode=mode.name, warmup_seconds=timings[0], timed_trials_s=timings[1:],
                                        wire_mbps=8*header.wire_size*COUNT/elapsed/1e6,
                                        logical_mbps=8*size*1024*COUNT/elapsed/1e6))
    return {"rtt_ms": statistics.median(rtt) if rtt else None, "rows": results}


def readline(stream):
    if not select.select([stream], [], [], 30)[0]:
        raise TimeoutError("link peer did not report readiness")
    return json.loads(stream.readline())


def run_peer(alias, local_ip, peer_ip):
    profile = admit()
    remote = shlex.join(["env", f"PYTHONPATH={CHECKOUT}", "PYTHONDONTWRITEBYTECODE=1", PYTHON,
                         "-B", "-u", f"{CHECKOUT}/scripts/bench_gate3_links.py", "--listen", peer_ip])
    command = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3",
               "-o", "StrictHostKeyChecking=yes", "-o", "UpdateHostKeys=no", alias, remote]
    with socket.create_server((local_ip, 0)) as listener:
        worker = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        try:
            ready = readline(worker.stdout)
            if ready["safe_bytes"] < RESERVATION:
                raise MemoryError(f"{alias}: remote link reservation was not admitted")
            endpoints = [listener.getsockname(), (peer_ip, ready["port"])]
            worker.stdin.write(json.dumps(endpoints) + "\n")
            worker.stdin.flush()
            with TCPTransport(0, endpoints, listener=listener, backend=get_backend("mlx"),
                              connect_timeout=TIMEOUT) as net:
                report = exchange(net)
            output, _ = worker.communicate(timeout=TIMEOUT)
            if worker.returncode:
                raise RuntimeError(f"{alias}: link worker exited {worker.returncode}")
            report["rows"].extend(json.loads(output)["rows"])
            return {**report, "peer": alias, "ip": peer_ip, "safe_bytes": [profile.safe_bytes, ready["safe_bytes"]]}
        finally:
            if worker.poll() is None:
                worker.kill()
                worker.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen", help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.listen:
        profile = admit()
        with socket.create_server((args.listen, 0)) as listener:
            print(json.dumps(dict(port=listener.getsockname()[1], safe_bytes=profile.safe_bytes)), flush=True)
            endpoints = [tuple(x) for x in json.loads(sys.stdin.readline())]
            with TCPTransport(1, endpoints, listener=listener, backend=get_backend("mlx"),
                              connect_timeout=TIMEOUT) as net:
                report = exchange(net)
        print(json.dumps(report), flush=True)
        return
    if args.output is None:
        parser.error("--output is required")
    reports = []
    for n in range(2, 6):
        alias = f"mini{n:02}"
        report = run_peer(alias, CTRL_SOURCE_IP, f"{CTRL_PREFIX}{n}")
        reports.append(report)
        print(f"{alias} RTT {report['rtt_ms']:.3f} ms", flush=True)
    with args.output.open("x") as file:
        json.dump(reports, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
