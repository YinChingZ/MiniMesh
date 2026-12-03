"""Existing outbound stock-ring relay with Darwin per-connection counters."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import resource
import socket
import struct
import threading
import time

from gate9_ring_relay import connect, listen

COUNTERS = ("tx_packets", "tx_bytes", "tx_retransmit_bytes", "rx_packets", "rx_bytes",
            "rx_out_of_order_bytes", "tx_retransmit_packets")


def kernel_counters(sock):
    # Darwin netinet/tcp.h: TCP_CONNECTION_INFO, counters at offset 56, arm64.
    return dict(zip(COUNTERS, struct.unpack_from("=7Q", sock.getsockopt(socket.IPPROTO_TCP, 0x106, 112), 56), strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("side", choices=["left", "right"])
    parser.add_argument("left_address")
    parser.add_argument("port", type=int)
    parser.add_argument("marker")
    args = parser.parse_args()
    loop = ("127.0.0.1", args.port)
    physical = (args.left_address, args.port + 10)
    forwarded = [0, 0]
    stop = threading.Event()
    log_lock = threading.Lock()
    failures = []

    def report(event, **values):
        usage = resource.getrusage(resource.RUSAGE_SELF)
        with log_lock:
            print(json.dumps(dict(event=event, side=args.side, utc_ns=time.time_ns(),
                                  mono_ns=time.monotonic_ns(), pid=os.getpid(),
                                  process_cpu_s=usage.ru_utime + usage.ru_stime,
                                  process_peak_rss_bytes=usage.ru_maxrss, **values)), flush=True)

    def snapshot(event):
        report(event, physical=kernel_counters(bridge), loopback=kernel_counters(stock),
               bytes_loopback_to_physical=forwarded[0], bytes_physical_to_loopback=forwarded[1])

    def copy(src, dst, slot):
        try:
            while chunk := src.recv(262144):
                dst.sendall(chunk)
                forwarded[slot] += len(chunk)
            dst.shutdown(socket.SHUT_WR)
        except OSError as exc:
            failures.append(str(exc))
            report("copy_error", error=str(exc), copy_direction=slot)

    def mark():
        while not stop.is_set():
            try:
                client, _ = control.accept()
            except TimeoutError:
                continue
            with client:
                client.settimeout(2)
                with client.makefile("rb") as reader:
                    message = reader.readline(256)
                try:
                    snapshot(message.decode().strip())
                    client.sendall(b"OK\n")
                except OSError as exc:
                    report("marker_error", error=str(exc), marker=message.decode(errors="replace"))

    with ExitStack() as stack:
        report("process_start")
        if args.side == "left":
            local = listen(stack, loop)
            link = listen(stack, physical)
            control = stack.enter_context(socket.socket(socket.AF_UNIX))
            control.bind(args.marker)
            stack.callback(Path(args.marker).unlink, missing_ok=True)
            control.listen(8)
            control.settimeout(.25)
            bridge = stack.enter_context(link.accept()[0])
            report("physical_connected", physical=kernel_counters(bridge))
            stock = stack.enter_context(local.accept()[0])
        else:
            bridge = stack.enter_context(connect(physical))
            report("physical_connected", physical=kernel_counters(bridge))
            stock = stack.enter_context(connect(loop))
        for sock in (stock, bridge):
            sock.settimeout(None)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        snapshot("both_connected")
        marks = None
        if args.side == "left":
            marks = threading.Thread(target=mark, daemon=True)
            marks.start()

        def sample():
            while not stop.wait(.5):
                snapshot("sample")

        sampler = threading.Thread(target=sample, daemon=True)
        sampler.start()
        work = threading.Thread(target=copy, args=(stock, bridge, 0))
        work.start()
        copy(bridge, stock, 1)
        work.join()
        stop.set()
        sampler.join()
        if marks:
            marks.join()
        snapshot("disconnected")
    if failures:
        raise RuntimeError(failures)


if __name__ == "__main__":
    main()
