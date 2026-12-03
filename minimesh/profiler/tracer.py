"""Per-rank spans with four-timestamp clock calibration and Perfetto export."""

from __future__ import annotations

import json
import os
import struct
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from minimesh.core.protocol import MsgType, QuantMode

EVENTS = frozenset(("compute", "quantize", "dequantize", "net_send", "net_recv",
                    "kv_prune", "bubble_wait"))
_STAMPS = struct.Struct("!qq")


class Tracer:
    def __init__(self, rank: int, clock_ns=time.perf_counter_ns):
        self.rank = rank
        self.clock_ns = clock_ns
        self.offset_ns = 0  # Add to local monotonic time to get rank-zero time.
        self.min_rtt_ns = 0
        self.samples = 0
        self._events = []
        self._lock = threading.Lock()

    @contextmanager
    def span(self, name: str, **args):
        if name not in EVENTS:
            raise ValueError(f"unknown trace event {name!r}")
        start = self.clock_ns()
        try:
            yield
        finally:
            duration = self.clock_ns() - start
            record = (name, threading.get_native_id(), start, duration, args)
            with self._lock:
                self._events.append(record)

    def calibrate(self, transport, *, samples: int = 5, timeout: float = 15.0, ring=False):
        """All ranks call together. Rank zero initiates and selects the lowest-delay sample."""
        if samples < 1 or transport.rank != self.rank:
            raise ValueError("calibration requires a matching rank and a positive sample count")
        backend = transport.backend

        def send(peer, step, kind, data):
            value = backend.from_bytes(data, (len(data),), "uint8")
            transport.send(value, peer, step, QuantMode.RAW, msg_type=kind).result(timeout)

        def recv(peer, step, kind):
            return transport.recv(peer, step, msg_type=kind).result(timeout)

        # In a ring each calibrated parent transfers rank-zero time to its successor.
        if self.rank:
            parent = self.rank - 1 if ring else 0
            for step in range(samples):
                recv(parent, step, MsgType.CLOCK_PING)
                t1 = self.clock_ns()
                send(parent, step, MsgType.CLOCK_PONG, _STAMPS.pack(t1, self.clock_ns()))
            reply = recv(parent, samples, MsgType.CLOCK_PING)
            self.min_rtt_ns, self.offset_ns = _STAMPS.unpack(backend.to_bytes(reply, "uint8"))
        peers = (range(self.rank + 1, min(transport.world_size, self.rank + 2)) if ring
                 else range(1, transport.world_size) if self.rank == 0 else ())
        for peer in peers:
            estimates = []
            for step in range(samples):
                t0 = self.clock_ns()
                send(peer, step, MsgType.CLOCK_PING, b"")
                reply = recv(peer, step, MsgType.CLOCK_PONG)
                t3 = self.clock_ns()
                t1, t2 = _STAMPS.unpack(backend.to_bytes(reply, "uint8"))
                delay = max(0, (t3 - t0) - (t2 - t1))
                estimates.append((delay, ((t0 - t1) + (t3 - t2)) // 2))
            delay, offset = min(estimates, key=lambda sample: sample[0])
            send(peer, samples, MsgType.CLOCK_PING, _STAMPS.pack(delay + self.min_rtt_ns, offset + self.offset_ns))
        self.samples = samples

    def compact_forward(self, first_step, stop_step):
        """Retain layer zero in detail and fold the other layers into exact per-forward counters."""
        from minimesh.bench.report import _duration
        from collections import Counter, defaultdict

        with self._lock:
            # All transport futures for this forward have completed.
            # A peer can already send demand for the next forward while this
            # source evaluates its output head. Partition by protocol step.
            current, kept = [], []
            for event in self._events:
                step = event[4].get("step", -1)
                if first_step <= step < stop_step:
                    current.append(event)
                    if step != first_step:
                        continue
                kept.append(event)
            self._events = kept
        intervals = defaultdict(list)
        counts = Counter()
        for name, _, start, duration, args in current:
            category = "comm" if name in ("net_send", "net_recv") else (
                "codec" if name in ("quantize", "dequantize") else name)
            intervals[category].append((start, start + duration))
            if name == "net_send":
                counts["wire_bytes"] += args["bytes"]
                counts["dispatch_edges"] += args["msg_type"] == "MOE_DISPATCH"
        return {**counts, **{name + "_ns": _duration(v) for name, v in intervals.items()}}

    def snapshot(self) -> dict:
        with self._lock:
            events = list(self._events)
        return {
            "rank": self.rank,
            "offset_us": self.offset_ns / 1000,
            "min_rtt_us": self.min_rtt_ns / 1000,
            "samples": self.samples,
            "events": [
                {"name": name, "cat": name, "ph": "X", "pid": self.rank, "tid": tid,
                 "ts": (start + self.offset_ns) / 1000, "dur": duration / 1000, "args": args}
                for name, tid, start, duration, args in events
            ],
        }


def export_trace(path, snapshots, *, measurements=None):
    """Merge rank-aligned microsecond events and atomically replace the JSON file."""
    events = []
    clocks = []
    for snapshot in snapshots:
        rank = snapshot["rank"]
        clocks.append({k: snapshot[k] for k in ("rank", "offset_us", "min_rtt_us", "samples")})
        events.append({"ph": "M", "name": "process_name", "pid": rank, "tid": 0,
                       "args": {"name": f"MiniMesh rank {rank}"}})
        events.extend(snapshot["events"])
    events.sort(key=lambda event: event.get("ts", 0))
    document = {"traceEvents": events, "displayTimeUnit": "ms",
                "otherData": {"clock_reference_rank": 0, "clocks": clocks,
                              "measurements": measurements or {}}}
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=output.parent, delete=False) as tmp:
        try:
            json.dump(document, tmp, allow_nan=False, separators=(",", ":"))
            tmp.close()
            os.replace(tmp.name, output)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
