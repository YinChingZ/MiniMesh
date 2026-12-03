"""One MiniMesh rank. Stdio mode uses newline-delimited JSON over the launcher's SSH channel."""

import argparse
from collections import deque
import json
import math
import os
from pathlib import Path
import queue
import resource
import select
import signal
import socket
import sys
import tempfile
import threading
import time

from minimesh.runtime import add_draft_arguments, draft_overrides
from minimesh.bench import CASES
from minimesh.core.backend import get_backend
from minimesh.core.protocol import MsgType, QuantMode
from minimesh.profiler.tracer import Tracer, export_trace
from minimesh.runtime._release import package_fingerprint
from minimesh.transport.base import validate_world
from minimesh.transport.local_sim import GIGE_1G, LocalSimTransport
from minimesh.transport.tcp_async import TCPTransport


class Stopped(RuntimeError):
    """Clean termination requested by signal, controller, or watchdog."""


def _positive(value, field):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"{field} must be finite and positive")
    return seconds


def _endpoints(raw, world):
    if isinstance(raw, dict):
        raw = raw["endpoints"]
    if len(raw) != world:
        raise ValueError("one endpoint per rank is required")
    values = []
    for item in raw:
        host, port = (item["host"], item["port"]) if isinstance(item, dict) else item
        if not isinstance(host, str) or not host or type(port) is not int or not 0 < port < 65536:
            raise ValueError("endpoint requires host and positive TCP port")
        values.append((host, port))
    return values


def _load_json(value):
    return json.loads(value) if value.lstrip().startswith(("{", "[")) else json.loads(Path(value).read_text())


class Channel:
    """The main thread owns all stdout writes. Poll the control pipe during native work."""

    def __init__(self, stdio):
        self.stdio = stdio
        self.buffer = bytearray()
        self.messages = deque()
        self.eof = False
        self.signum = None
        self.phase = "startup"
        self.rank = None
        self.last_seen = self.last_sent = time.monotonic()
        self.interval, self.timeout = 1., 60.

    def emit(self, kind, **fields):
        data = (json.dumps({"type": kind, "rank": self.rank, **fields}, separators=(",", ":"),
                           allow_nan=False) + "\n").encode()
        # A stalled controller must not keep a rank blocked in a pipe write.
        fd = sys.stdout.fileno()
        blocking = os.get_blocking(fd)
        os.set_blocking(fd, False)
        progress = time.monotonic()
        try:
            view = memoryview(data)
            while view:
                if select.select([], [fd], [], .1)[1]:
                    try:
                        wrote = os.write(fd, view[:65536])
                    except BlockingIOError:
                        continue
                    view = view[wrote:]
                    progress = time.monotonic()
                elif self.signum or time.monotonic() - progress >= self.timeout:
                    raise Stopped("controller stopped reading worker output")
        finally:
            os.set_blocking(fd, blocking)

    def poll(self, delay=.05):
        if self.signum:
            raise Stopped(f"received {signal.Signals(self.signum).name}")
        if self.stdio and not self.eof:
            if select.select([0], [], [], delay)[0]:
                chunk = os.read(0, 65536)
                if not chunk:
                    self.eof = True
                self.buffer.extend(chunk)
                while b"\n" in self.buffer:
                    line, _, tail = self.buffer.partition(b"\n")
                    self.buffer = bytearray(tail)
                    message = json.loads(line)
                    self.last_seen = time.monotonic()
                    kind = message["type"]
                    if kind == "stop":
                        raise Stopped(message.get("reason", "controller requested stop"))
                    if kind != "ping":
                        self.messages.append(message)
                if len(self.buffer) > 8 * 1024 * 1024:
                    raise ValueError("unterminated control message exceeds 8 MiB")
        elif delay and not self.eof:
            time.sleep(delay)
        if self.signum:
            raise Stopped(f"received {signal.Signals(self.signum).name}")
        now = time.monotonic()
        if self.stdio and now - self.last_seen > self.timeout:
            raise Stopped("controller heartbeat watchdog expired")
        if self.rank is not None and now - self.last_sent >= self.interval:
            self.emit("heartbeat", phase=self.phase, monotonic_s=now)
            self.last_sent = now

    def wait(self, expected):
        while not self.messages:
            if self.eof:
                if expected == "exit":
                    return {}
                raise Stopped("controller disconnected")
            self.poll()
        message = self.messages.popleft()
        if message["type"] != expected:
            raise ValueError(f"expected {expected}, received {message['type']}")
        return message


class Usage:
    """Process RSS high-water from the kernel and sampled host-wide swap usage."""

    def __init__(self, interval=.5):
        from minimesh.core.memory_governor import sample_host_swap_used_bytes
        self.read = sample_host_swap_used_bytes
        self.interval = interval
        self.peak_swap = self.read()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._sample_loop, name="swap-sampler", daemon=True)
        self.thread.start()

    def sample(self):
        swap = self.read()
        if swap is not None:
            self.peak_swap = swap if self.peak_swap is None else max(swap, self.peak_swap)

    def _sample_loop(self):
        while not self.stop.wait(self.interval):
            self.sample()

    def finish(self, backend, *, final_sample=True):
        self.stop.set()
        self.thread.join(None if final_sample else .1)
        if final_sample:
            self.sample()
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return {"peak_rss_bytes": int(rss) * (1 if sys.platform == "darwin" else 1024),
                "peak_swap_bytes": self.peak_swap, "swap_sample_interval_s": self.interval,
                "peak_metal_allocator_bytes": backend.peak_allocator_bytes() if backend else None}


class PeerPulse:
    """Direct-CLI liveness. The launcher provides equivalent supervision in stdio mode."""

    def __init__(self, net, interval, timeout):
        self.net, self.interval, self.timeout = net, interval, timeout
        self.peers = range(1, net.world_size) if net.rank == 0 else (0,)
        now = time.monotonic()
        self.last = dict.fromkeys(self.peers, now)
        self.arrivals = {p: self._recv(p) for p in self.peers}
        self.sends = {}
        self.next_send = now
        self.payload = net.backend.zeros((0,), "uint8")

    def _recv(self, peer):
        return self.net.recv(peer, 0, msg_type=MsgType.WORKER_PULSE)

    def poll(self, *, finishing=False):
        now = time.monotonic()
        for peer in self.peers:
            future = self.arrivals[peer]
            # After the finish exchange another rank can legitimately close
            # before this supervisor observes its own completion notification.
            for operation in (future, self.sends.get(peer)):
                if operation is not None and operation.done() and operation.exception() is not None:
                    if not finishing:
                        raise Stopped(f"rank {peer} disconnected: {operation.exception()}")
            if future.done() and future.exception() is None:
                self.last[peer] = now
                self.arrivals[peer] = self._recv(peer)
            if now - self.last[peer] > self.timeout:
                raise Stopped(f"rank {peer} heartbeat watchdog expired")
            if now >= self.next_send and (peer not in self.sends or self.sends[peer].done()):
                self.sends[peer] = self.net.send(self.payload, peer, 0, QuantMode.RAW,
                                                 msg_type=MsgType.WORKER_PULSE)
        if now >= self.next_send:
            self.next_send = now + self.interval


def _share(net, data, kind, timeout, *, ring=False):
    payload = net.backend.from_bytes(data, (len(data),), "uint8")
    if ring:
        rows = [None] * net.world_size
        rows[net.rank] = data
        for hop in range(1, net.world_size):
            outgoing = net.send(payload, (net.rank + 1) % net.world_size, hop, QuantMode.RAW, msg_type=kind)
            payload = net.recv((net.rank - 1) % net.world_size, hop, msg_type=kind).result(timeout)
            outgoing.result(timeout)
            rows[(net.rank - hop) % net.world_size] = net.backend.to_bytes(payload, "uint8")
        return rows
    received = net.all_to_all([payload] * net.world_size, 0, QuantMode.RAW, msg_type=kind).result(timeout)
    return [net.backend.to_bytes(row, "uint8") for row in received]


def _check_shared_budget(plan, profiles):
    total = sum(rank.total_bytes for rank in plan.ranks)
    available = min(p.safe_bytes for p in profiles)
    if total > available:
        raise MemoryError(f"localhost ranks require {total} B together, shared safe budget is {available} B; "
                          "reduce model size or context length")


class Engine:
    """Keep model preparation and execution on the same thread; supervise it independently."""

    def __init__(self, start, connect, listener, tracer, profile, stdio):
        self.start, self.connect, self.listener = start, connect, listener
        self.tracer, self.profile, self.stdio = tracer, profile, stdio
        self.net = None
        self.cancelled = threading.Event()
        self.run_gate = threading.Event()
        self.finishing = threading.Event()
        self.events = queue.Queue()
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._compute, name="inference", daemon=True)

    def _compute(self):
        try:
            from minimesh.core.memory_governor import NodeProfile
            from minimesh.bench.workloads import prepare_workload, run_workload

            config = self.start
            timeout = _positive(config.get("connect_timeout_s", 30), "connect_timeout_s")
            addresses = _endpoints(self.connect["endpoints"], config["world_size"])
            backend = get_backend(config["backend"])
            options = dict(config.get("options", {}))
            model_dir = config.get("model_dir")
            if model_dir is not None:
                path = Path(model_dir).expanduser()
                if config.get("mode") == "cluster" and not path.is_absolute():
                    path = Path.home() / path
                model_dir = str(path.resolve())
            options["model_dir"] = model_dir
            if config["transport"] == "local_sim":
                net = LocalSimTransport(config["rank"], addresses, listener=self.listener, tracer=self.tracer,
                                        backend=backend, connect_timeout=timeout,
                                        profile=options.get("link_profile", GIGE_1G))
            elif config["transport"] == "tcp":
                net = TCPTransport(config["rank"], addresses, listener=self.listener, tracer=self.tracer,
                                   backend=backend, connect_timeout=timeout,
                                   dial_order=options.get("tcp_dial_order"), source_host=config.get("source_host"),
                                   one_mss_peers=config.get("one_mss_peers", ()),
                                   peer_routes=self.connect.get("peer_routes"))
            else:
                raise ValueError("transport must be tcp or local_sim")
            with self.lock:
                self.net = net
                cancelled = self.cancelled.is_set()
            if cancelled:
                net.close()
                return
            self.events.put(("connected", None))
            ring = options.get("ring_joint", False) or options.get("one_hop_ring", False)
            net.tracer.calibrate(net, samples=3, timeout=timeout, ring=ring)
            if self.stdio:
                profiles = self.connect["node_profiles"]
            else:
                raw = _share(net, json.dumps(self.profile.as_dict()).encode(), MsgType.WORKER_MEMORY, timeout, ring=ring)
                profiles = [json.loads(blob) for blob in raw]
            prepared = None
            try:
                if len(profiles) != net.world_size:
                    raise ValueError("memory admission requires a current profile for every rank")
                profiles = [NodeProfile.from_dict(p) for p in profiles]
                prepared = prepare_workload(net, options, config["case"], profiles)
                if isinstance(net, LocalSimTransport):
                    _check_shared_budget(prepared.plan, profiles)
                vote = {"signature": prepared.signature}
            except Exception as error:
                vote = {"error": f"{type(error).__name__}: {error}"}
            votes = [json.loads(b) for b in _share(net, json.dumps(vote).encode(),
                                                   MsgType.WORKER_ADMISSION, timeout, ring=ring)]
            rejected = [f"rank {i}: {v['error']}" for i, v in enumerate(votes) if "error" in v]
            if rejected:
                raise RuntimeError("memory/model admission failed: " + "; ".join(rejected))
            if len({v["signature"] for v in votes}) != 1:
                raise ValueError("ranks disagree on checkpoint, workload or memory plan")
            self.events.put(("ready", None))
            self.run_gate.wait()
            if self.cancelled.is_set():
                return
            result = run_workload(net, options, config["case"], prepared=prepared)
            # A fast rank can finish its Python call before a peer returns from
            # the last model collective. Fence all ranks before closing sockets.
            self.finishing.set()
            _share(net, b"", MsgType.WORKER_FINISH, timeout, ring=ring)
            self.events.put(("done", result))
        except Exception as error:
            self.events.put(("error", error))

    def close(self):
        self.cancelled.set()
        self.run_gate.set()
        try:
            self.listener.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.listener.close()
        with self.lock:
            net = self.net
        if net is not None:
            net.close()  # Wake all outstanding application and data-plane futures.
        if self.thread.ident is not None:
            self.thread.join(1.)


def _serve(args, ch):
    from minimesh.core.memory_governor import probe_local_memory

    tracer = listener = engine = usage = trace_path = profile = None
    start, result, error, snapshot = {}, None, None, None
    try:
        if args.stdio:
            start = ch.wait("start")
        else:
            if any(v is None for v in (args.rank, args.world_size, args.topology_json, args.model_dir)):
                raise ValueError("direct mode requires --rank, --world-size, --topology-json, and --model-dir")
            topology = _load_json(args.topology_json)
            metadata = topology if isinstance(topology, dict) else {}
            endpoints = _endpoints(topology, args.world_size)
            start = {"rank": args.rank, "world_size": args.world_size, "backend": args.backend,
                     "model_dir": args.model_dir, "transport": args.transport or metadata.get("transport", "tcp"),
                     "case": args.case or metadata.get("case", "pp_blocking"),
                     "bind_host": args.bind_host or "0.0.0.0", "port": endpoints[args.rank][1],
                     "options": {**metadata.get("options", {}), **_load_json(args.options_json),
                                 **draft_overrides(args)},
                     "heartbeat_interval_s": args.heartbeat_interval, "heartbeat_timeout_s": args.heartbeat_timeout,
                     "connect_timeout_s": args.connect_timeout}
            if args.model_engine is not None:
                start["options"]["model_engine"] = args.model_engine
        rank, world = start["rank"], start["world_size"]
        if type(rank) is not int or type(world) is not int or not 0 <= rank < world:
            raise ValueError("invalid rank or world size")
        validate_world(world)
        ch.rank = rank
        tracer = Tracer(rank)
        run_id = Path(str(start.get("run_id", f"worker-{os.getpid()}"))).name
        if run_id in ("", ".", ".."):
            raise ValueError("invalid run_id")
        trace_path = Path(args.trace_out or start.get("trace_out") or
                          (Path(tempfile.gettempdir()) / "minimesh-traces" / run_id / f"rank{rank}.json"))
        start.setdefault("backend", args.backend)
        if start["backend"] not in ("mlx", "numpy"):
            raise ValueError("backend must be numpy or mlx")
        os.environ["MINIMESH_BACKEND"] = start["backend"]
        ch.interval = _positive(start.get("heartbeat_interval_s", 1), "heartbeat_interval_s")
        ch.timeout = _positive(start.get("heartbeat_timeout_s", 30), "heartbeat_timeout_s")
        if ch.interval >= ch.timeout:
            raise ValueError("heartbeat timeout must exceed its interval")
        ch.phase = "listening"
        sha = package_fingerprint()
        if start.get("expected_sha256") not in (None, sha):
            raise ValueError("worker package fingerprint differs from the launcher")
        profile = probe_local_memory()
        usage = Usage()
        listener = socket.create_server((start.get("bind_host", "127.0.0.1"), start.get("port", 0)),
                                        backlog=world)
        ch.emit("listening", pid=os.getpid(), host=start.get("advertise_host", listener.getsockname()[0]),
                port=listener.getsockname()[1], memory=profile.as_dict(), sha256=sha)
        connect = ch.wait("connect") if args.stdio else {"endpoints": endpoints}
        ch.phase = "preparing"
        engine = Engine(start, connect, listener, tracer, profile, args.stdio)
        engine.thread.start()
        pulse = None
        while result is None:
            ch.poll()
            if ch.eof:
                raise Stopped("controller disconnected during work")
            if pulse is not None:
                pulse.poll(finishing=engine.finishing.is_set())
            try:
                kind, data = engine.events.get_nowait()
            except queue.Empty:
                continue
            if kind == "error":
                raise data
            if kind == "connected" and not args.stdio:
                pulse = PeerPulse(engine.net, ch.interval, ch.timeout)
            if kind == "ready":
                ch.phase = "ready"
                ch.emit("ready")
                if args.stdio:
                    ch.wait("run")
                ch.phase = "running"
                engine.run_gate.set()
            if kind == "done":
                if not isinstance(data, dict):
                    raise ValueError("workload must return a JSON result object")
                result = data
    except Exception as exc:
        error = exc
    finally:
        if error is not None and tracer is not None and trace_path is not None:
            # Preserve evidence before native transport/device cleanup. A
            # launcher may impose a short grace period before killing its group.
            export_trace(trace_path, [tracer.snapshot()], measurements={
                "rank": ch.rank, "case": start.get("case"), "status": "error", "error": str(error)})
        if engine is not None:
            engine.close()
        elif listener is not None:
            listener.close()
        backend = engine.net.backend if engine is not None and engine.net is not None else None
        metrics = usage.finish(backend, final_sample=error is None) if usage is not None else {}
        if profile is not None:
            metrics["memory_profile"] = profile.as_dict()
        if tracer is not None and trace_path is not None:
            snapshot = tracer.snapshot()
            measurements = {"rank": ch.rank, "case": start.get("case"), "status": "error" if error else "complete",
                            "error": str(error) if error else None, **metrics}
            if result is not None and "admission" in result:
                measurements["admission"] = result["admission"]
            export_trace(trace_path, [snapshot], measurements=measurements)
    details = {"trace_path": str(trace_path) if trace_path is not None else None}
    if args.stdio:
        details["snapshot"] = snapshot
    if error is not None:
        ch.emit("error", error=f"{type(error).__name__}: {error}", **details)
        return 128 + ch.signum if ch.signum else 1
    ch.phase = "finished"
    ch.emit("result", result={**result, **metrics}, **details)
    if args.stdio:
        ch.wait("exit")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stdio", action="store_true", help="use the launcher's JSONL control channel")
    parser.add_argument("--rank", type=int)
    parser.add_argument("--world-size", type=int)
    parser.add_argument("--topology-json", help="JSON file or object with rank-ordered [host, port] endpoints")
    parser.add_argument("--backend", choices=("numpy", "mlx"), default=os.getenv("MINIMESH_BACKEND", "numpy"))
    parser.add_argument("--model-dir")
    parser.add_argument("--model-engine", choices=("minimesh", "mlx_lm"),
                        help="decoder layer implementation when starting a worker directly")
    parser.add_argument("--trace-out", help="per-rank Chrome Trace JSON output path")
    parser.add_argument("--transport", choices=("tcp", "local_sim"))
    parser.add_argument("--bind-host", help="local IPv4 interface for the advertised endpoint")
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--options-json", default="{}", help="workload options as JSON file or object")
    parser.add_argument("--heartbeat-interval", type=float, default=1.)
    parser.add_argument("--heartbeat-timeout", type=float, default=30.)
    parser.add_argument("--connect-timeout", type=float, default=30.)
    add_draft_arguments(parser)
    args = parser.parse_args(argv)
    channel = Channel(args.stdio)

    def interrupt(signum, frame):
        channel.signum = signum  # No locks, socket operations or JSON I/O in a signal handler.

    previous = {s: signal.signal(s, interrupt) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        return _serve(args, channel)
    except (BrokenPipeError, Stopped) as error:
        print(f"worker stopped: {error}", file=sys.stderr)
        return 128 + channel.signum if channel.signum else 1
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    sys.exit(main())
