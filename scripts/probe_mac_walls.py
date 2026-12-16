#!/usr/bin/env python3
"""MiniMesh 60-Second Apple Silicon Hardware-Wall Probe (Zero-Setup, Stdlib-First).

Reproduces MiniMesh's core macOS / Apple Silicon systems walls on 1-3 Macs with zero
model weight downloads:
  1. UMA OS Page-Cache Squeeze (stdlib only): compares macOS File-Backed Page Cache
     growth & lookup latency under random `mmap` vs. `F_NOCACHE` direct `pread`
     (simulating random Layer-2 PLE / engram table lookups).
  2. GPU Idle-Bubble DVFS Cliff (auto-enabled if `mlx` is installed): measures Metal
     FP16 matmul latency inflation across 0 / 3 / 7 / 15 / 30 / 50 / 200 ms idle bubbles.
  3. Optional 2-3 Mac Link Probe (`--serve` / `--peer <ip>`, stdlib sockets):
     measures 4 MiB TCP throughput (Gbps) and 64 KiB RTT (us) across 1-hop vs. 2-hop
     Thunderbolt 4/5 or Ethernet links.

Prints a ready-to-paste Markdown row for REPLICATIONS.md / GitHub Issues.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import mmap
import os
import platform
import random
import re
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# macOS Darwin fcntl constant to bypass unified buffer cache (sys/fcntl.h)
F_NOCACHE = 48


def _cmd_out(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return ""


def get_system_info() -> dict[str, Any]:
    brand = _cmd_out(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor() or "Unknown"
    mem_bytes_s = _cmd_out(["sysctl", "-n", "hw.memsize"])
    mem_gib = round(int(mem_bytes_s) / (1024**3), 1) if mem_bytes_s.isdigit() else None
    wired_cap_s = _cmd_out(["sysctl", "-n", "iogpu.wired_limit_mb"])
    wired_cap_mb = int(wired_cap_s) if wired_cap_s.isdigit() else None
    macos_ver = _cmd_out(["sw_vers", "-productVersion"]) or platform.mac_ver()[0] or platform.platform()

    mlx_ver = None
    try:
        import mlx.core as mx  # type: ignore

        mlx_ver = getattr(mx, "__version__", "installed")
    except Exception:
        pass

    return {
        "os": platform.system(),
        "macos_version": macos_ver,
        "chip": brand,
        "ram_gib": mem_gib,
        "iogpu_wired_limit_mb": wired_cap_mb,
        "python": platform.python_version(),
        "mlx": mlx_ver,
    }


def read_vm_stats() -> dict[str, float]:
    """Read macOS vm_stat page counters and swap usage in MiB."""
    out = _cmd_out(["vm_stat"])
    page_size = 16384
    m_ps = re.search(r"page size of (\d+) bytes", out)
    if m_ps:
        page_size = int(m_ps.group(1))

    def _pages(label: str) -> float:
        m = re.search(rf"{re.escape(label)}:\s+(\d+)\.", out)
        return (int(m.group(1)) * page_size) / (1024 * 1024) if m else 0.0

    swap_out_s = _cmd_out(["sysctl", "-n", "vm.swapusage"])
    swap_used_mb = 0.0
    m_sw = re.search(r"used\s*=\s*([0-9.]+)([MG])", swap_out_s)
    if m_sw:
        val = float(m_sw.group(1))
        swap_used_mb = val * 1024.0 if m_sw.group(2) == "G" else val

    return {
        "page_size_bytes": float(page_size),
        "file_backed_mib": round(_pages("File-backed pages"), 2),
        "wired_mib": round(_pages("Pages wired down"), 2),
        "pageins_count": float(
            int(re.search(r"Pageins:\s+(\d+)\.", out).group(1))
            if re.search(r"Pageins:\s+(\d+)\.", out)
            else 0
        ),
        "swap_used_mib": round(swap_used_mb, 2),
    }


def run_pagecache_probe(file_mb: int, touches: int, stride_bytes: int = 16384) -> dict[str, Any]:
    """Compare random 4 KiB reads via F_NOCACHE pread vs. standard mmap."""
    is_darwin = platform.system() == "Darwin"
    total_bytes = file_mb * 1024 * 1024
    num_slots = total_bytes // stride_bytes
    rng = random.Random(202612)
    offsets = [rng.randrange(num_slots) * stride_bytes for _ in range(touches)]

    with tempfile.TemporaryDirectory(prefix="minimesh_probe_") as td:
        fpath = Path(td) / "ple_sim.bin"
        chunk = os.urandom(1024 * 1024)

        # Write test blob with F_NOCACHE so writing does not pre-warm OS page cache
        fd_w = os.open(fpath, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
        try:
            if is_darwin:
                fcntl.fcntl(fd_w, F_NOCACHE, 1)
            for _ in range(file_mb):
                os.write(fd_w, chunk)
            os.fsync(fd_w)
        finally:
            os.close(fd_w)

        time.sleep(0.2)

        # Pass 1: F_NOCACHE direct pread (bypasses unified buffer cache)
        vm_before_nc = read_vm_stats() if is_darwin else {}
        fd_nc = os.open(fpath, os.O_RDONLY)
        nc_us: list[float] = []
        checksum_nc = 0
        try:
            if is_darwin:
                fcntl.fcntl(fd_nc, F_NOCACHE, 1)
            t0_all = time.perf_counter()
            for off in offsets:
                t0 = time.perf_counter()
                buf = os.pread(fd_nc, 4096, off)
                nc_us.append((time.perf_counter() - t0) * 1e6)
                checksum_nc ^= buf[0]
            nc_total_s = time.perf_counter() - t0_all
        finally:
            os.close(fd_nc)
        vm_after_nc = read_vm_stats() if is_darwin else {}

        time.sleep(0.2)

        # Pass 2: Standard mmap random touches (populates macOS File-Backed Page Cache)
        vm_before_mm = read_vm_stats() if is_darwin else {}
        fd_mm = os.open(fpath, os.O_RDONLY)
        mm_us: list[float] = []
        checksum_mm = 0
        try:
            mm = mmap.mmap(fd_mm, total_bytes, access=mmap.ACCESS_READ)
            try:
                t0_all = time.perf_counter()
                for off in offsets:
                    t0 = time.perf_counter()
                    b0 = mm[off]
                    mm_us.append((time.perf_counter() - t0) * 1e6)
                    checksum_mm ^= b0
                mm_total_s = time.perf_counter() - t0_all
            finally:
                mm.close()
        finally:
            os.close(fd_mm)
        vm_after_mm = read_vm_stats() if is_darwin else {}

    assert checksum_nc == checksum_mm, "Parity mismatch between F_NOCACHE and mmap reads"

    def _pctl(vals: list[float], q: float) -> float:
        s = sorted(vals)
        idx = min(len(s) - 1, int(round(q * (len(s) - 1))))
        return round(s[idx], 1)

    res: dict[str, Any] = {
        "file_mb": file_mb,
        "touches": touches,
        "unique_pages_touched": len(set(offsets)),
        "fnocache": {
            "total_s": round(nc_total_s, 3),
            "p50_us": _pctl(nc_us, 0.50),
            "p99_us": _pctl(nc_us, 0.99),
            "file_cache_delta_mib": round(
                vm_after_nc.get("file_backed_mib", 0.0) - vm_before_nc.get("file_backed_mib", 0.0), 2
            ),
            "swap_delta_mib": round(
                vm_after_nc.get("swap_used_mib", 0.0) - vm_before_nc.get("swap_used_mib", 0.0), 2
            ),
        },
        "mmap": {
            "total_s": round(mm_total_s, 3),
            "p50_us": _pctl(mm_us, 0.50),
            "p99_us": _pctl(mm_us, 0.99),
            "file_cache_delta_mib": round(
                vm_after_mm.get("file_backed_mib", 0.0) - vm_before_mm.get("file_backed_mib", 0.0), 2
            ),
            "pageins_delta": int(
                vm_after_mm.get("pageins_count", 0.0) - vm_before_mm.get("pageins_count", 0.0)
            ),
            "swap_delta_mib": round(
                vm_after_mm.get("swap_used_mib", 0.0) - vm_before_mm.get("swap_used_mib", 0.0), 2
            ),
        },
    }
    return res


def run_dvfs_probe(gaps_ms: list[float], reps: int = 8) -> dict[str, Any]:
    """Measure Metal GPU matmul latency inflation after controlled idle gaps."""
    try:
        import mlx.core as mx  # type: ignore
    except Exception:
        return {"skipped": True, "reason": "mlx not installed in current Python environment"}

    a = mx.random.normal((2048, 2048), dtype=mx.float16)
    b = mx.random.normal((2048, 2048), dtype=mx.float16)
    mx.eval(a, b)

    # Warm GPU clocks
    for _ in range(20):
        c = mx.matmul(a, b)
        mx.eval(c)

    rows: dict[str, Any] = {}
    base_ms: float | None = None
    for gap in gaps_ms:
        samples_ms: list[float] = []
        for _ in range(reps):
            if gap > 0:
                time.sleep(gap / 1000.0)
            t0 = time.perf_counter()
            c = mx.matmul(a, b)
            mx.eval(c)
            samples_ms.append((time.perf_counter() - t0) * 1000.0)
        med = statistics.median(samples_ms)
        if base_ms is None:
            base_ms = med
        rows[f"{gap:g}ms"] = {
            "median_ms": round(med, 3),
            "ratio_vs_0ms": round(med / base_ms, 2) if base_ms > 0 else 1.0,
        }

    return {"skipped": False, "shape": "2048x2048_fp16", "reps": reps, "gaps": rows}


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    chunks = []
    rem = n
    while rem > 0:
        d = sock.recv(min(rem, 1024 * 1024))
        if not d:
            raise ConnectionError("Peer closed socket unexpectedly")
        chunks.append(d)
        rem -= len(d)
    return b"".join(chunks)


def run_link_server(port: int) -> None:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", port))
    srv.listen(1)
    print(f"[MiniMesh Link Probe] Listening on 0.0.0.0:{port} (waiting for 1 client run)...")
    conn, addr = srv.accept()
    print(f"[MiniMesh Link Probe] Connected from {addr[0]}:{addr[1]}")
    try:
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        while True:
            hdr = conn.recv(8)
            if not hdr:
                break
            mode, size = struct.unpack("!II", hdr)
            if mode == 0:
                break
            payload = _recv_exact(conn, size)
            if mode == 1:  # echo RTT
                conn.sendall(payload)
            elif mode == 2:  # bulk sink + 4-byte ack
                conn.sendall(b"OKAY")
    finally:
        conn.close()
        srv.close()
    print("[MiniMesh Link Probe] Done.")


def run_link_client(host: str, port: int, bulk_mb: int = 64) -> dict[str, Any]:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(15.0)
    s.connect((host, port))
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    try:
        # 64 KiB echo RTT (20 rounds)
        rtt_payload = b"\x55" * 65536
        rtts_us: list[float] = []
        for _ in range(25):
            t0 = time.perf_counter()
            s.sendall(struct.pack("!II", 1, len(rtt_payload)) + rtt_payload)
            _recv_exact(s, len(rtt_payload))
            rtts_us.append((time.perf_counter() - t0) * 1e6)
        rtts_us = rtts_us[5:]  # drop warmup

        # 4 MiB chunk bulk throughput
        chunk = b"\xaa" * (4 * 1024 * 1024)
        rounds = max(4, bulk_mb // 4)
        t0 = time.perf_counter()
        for _ in range(rounds):
            s.sendall(struct.pack("!II", 2, len(chunk)) + chunk)
            _recv_exact(s, 4)
        elapsed = time.perf_counter() - t0
        gbps = (rounds * len(chunk) * 8) / (elapsed * 1e9)
        s.sendall(struct.pack("!II", 0, 0))
    finally:
        s.close()

    return {
        "peer": host,
        "port": port,
        "bulk_gbps": round(gbps, 2),
        "rtt_64k_median_us": round(statistics.median(rtts_us), 1),
    }


def format_replication_row(info: dict[str, Any], pc: dict[str, Any], dvfs: dict[str, Any], link: dict[str, Any] | None) -> str:
    hw = f"`{info['chip']} {info['ram_gib']} GiB`, `macOS {info['macos_version']}`"
    parts = [
        f"mmap Δcache `{pc['mmap']['file_cache_delta_mib']:+.1f} MiB` vs F_NOCACHE `{pc['fnocache']['file_cache_delta_mib']:+.1f} MiB` ({pc['file_mb']} MiB file)"
    ]
    if not dvfs.get("skipped"):
        g = dvfs["gaps"]
        r7 = g.get("7ms", {}).get("ratio_vs_0ms")
        r30 = g.get("30ms", {}).get("ratio_vs_0ms")
        r50 = g.get("50ms", {}).get("ratio_vs_0ms")
        r200 = g.get("200ms", {}).get("ratio_vs_0ms")
        parts.append(f"DVFS 7ms `{r7}×` / 30ms `{r30}×` / 50ms `{r50}×` / 200ms `{r200}×`")
    if link:
        parts.append(f"Link `{link['bulk_gbps']} Gbps` / 64K RTT `{link['rtt_64k_median_us']} µs`")
    today = time.strftime("%Y-%m")
    return f"| `{today}` | `@your-handle` | {hw} | `probe_mac_walls.py` | {'; '.join(parts)} | *(paste issue/PR link)* |"


def main() -> None:
    ap = argparse.ArgumentParser(description="MiniMesh 60-second Apple Silicon hardware-wall probe")
    ap.add_argument("--file-mb", type=int, default=256, help="Temp file size in MiB for mmap vs F_NOCACHE probe (default: 256)")
    ap.add_argument("--touches", type=int, default=4000, help="Number of scattered 4 KiB page touches (default: 4000)")
    ap.add_argument("--skip-dvfs", action="store_true", help="Skip MLX GPU DVFS idle-bubble sweep")
    ap.add_argument("--serve", action="store_true", help="Run as TCP link probe server (2-3 Mac Thunderbolt/LAN test)")
    ap.add_argument("--peer", type=str, default=None, help="Connect to a peer running --serve to test link Gbps & RTT")
    ap.add_argument("--port", type=int, default=19876, help="TCP port for --serve / --peer (default: 19876)")
    ap.add_argument("--json", type=str, default=None, help="Optional output path for structured JSON results")
    args = ap.parse_args()

    if args.serve:
        run_link_server(args.port)
        return

    info = get_system_info()
    wired_str = (
        f"{info['iogpu_wired_limit_mb']} MiB"
        if info["iogpu_wired_limit_mb"]
        else "default (auto)"
    )
    print("=== MiniMesh Apple Silicon Hardware-Wall Probe ===")
    print(f"Chip: {info['chip']} | RAM: {info['ram_gib']} GiB | Wired cap: {wired_str} | macOS: {info['macos_version']} | MLX: {info['mlx'] or 'not installed'}")

    print(f"\n[1/2] Running UMA Page-Cache Probe ({args.file_mb} MiB blob, {args.touches} random 4 KiB reads)...")
    pc = run_pagecache_probe(args.file_mb, args.touches)
    print(
        f"  F_NOCACHE pread : Δfile-cache {pc['fnocache']['file_cache_delta_mib']:+7.2f} MiB | "
        f"p50 {pc['fnocache']['p50_us']:6.1f} µs | p99 {pc['fnocache']['p99_us']:6.1f} µs | total {pc['fnocache']['total_s']:.3f} s"
    )
    print(
        f"  Standard mmap   : Δfile-cache {pc['mmap']['file_cache_delta_mib']:+7.2f} MiB | "
        f"p50 {pc['mmap']['p50_us']:6.1f} µs | p99 {pc['mmap']['p99_us']:6.1f} µs | page-ins {pc['mmap']['pageins_delta']}"
    )

    if args.skip_dvfs:
        dvfs: dict[str, Any] = {"skipped": True, "reason": "--skip-dvfs"}
    else:
        print("\n[2/2] Running GPU Idle-Bubble DVFS Sweep (0, 3, 7, 15, 30, 50, 200 ms)...")
        dvfs = run_dvfs_probe([0, 3, 7, 15, 30, 50, 200])
        if dvfs.get("skipped"):
            print(f"  Skipped ({dvfs['reason']}). Install mlx (`pip install mlx`) to test GPU DVFS.")
        else:
            for k, v in dvfs["gaps"].items():
                print(f"  gap {k:>5s} : median {v['median_ms']:6.3f} ms ({v['ratio_vs_0ms']:.2f}× vs 0ms)")

    link = None
    if args.peer:
        print(f"\n[Link] Running TCP 1-hop/multi-hop link probe to {args.peer}:{args.port}...")
        link = run_link_client(args.peer, args.port)
        print(f"  Throughput: {link['bulk_gbps']} Gbps | 64 KiB RTT: {link['rtt_64k_median_us']} µs")

    row = format_replication_row(info, pc, dvfs, link)
    print("\n=== Copy-Paste Row for REPLICATIONS.md / GitHub Issue ===")
    print(row)

    if args.json:
        payload = {"system": info, "pagecache": pc, "dvfs": dvfs, "link": link, "markdown_row": row}
        Path(args.json).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved JSON report to {args.json}")


if __name__ == "__main__":
    main()
