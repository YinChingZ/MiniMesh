"""Launch a rank group on loopback or on the SSH aliases in a fleet inventory."""

import argparse
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
import ipaddress
import json
import math
import os
from pathlib import Path
import queue
import re
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid

from minimesh.runtime import add_draft_arguments, draft_overrides
from minimesh.bench import CASES
from minimesh.profiler.tracer import export_trace
from minimesh.runtime import _release
from minimesh.runtime._release import package_fingerprint
from minimesh.transport.base import validate_world

_PACKAGE = Path(__file__).resolve().parents[1]
_EOF = object()


@dataclass(frozen=True)
class _Node:
    alias: str
    host: str | None
    python: str
    model_dir: str | None
    outbound_only: bool = False
    ssh_host: str | None = None
    bind_data_host: bool = False
    one_mss_peers: tuple[str, ...] = ()
    peer_routes: dict | None = None


def _ipv4(raw):
    try:
        addr = ipaddress.IPv4Address(raw)
    except ipaddress.AddressValueError:
        return None
    if addr.is_loopback or addr.is_link_local or addr.is_unspecified or addr.is_multicast:
        return None
    return str(addr)


def routed_send_buffer_peers(fleet):
    """Map nodes to non-adjacent data IPs, using the full physical fabric before rank selection."""
    if "routed_send_buffer" not in fleet:
        return {}
    if fleet["routed_send_buffer"] != "one_mss":
        raise ValueError("unsupported routed_send_buffer setting")
    hosts = {node["alias"]: node["data_host"] for node in fleet["nodes"]}
    if len(set(hosts.values())) != len(hosts) or not all(_ipv4(ip) for ip in hosts.values()):
        raise ValueError("routed TCP tuning requires unique data_host addresses")
    neighbors = {name: {name} for name in hosts}
    for a, b in fleet["links"]:
        neighbors[a["node"]].add(b["node"])
        neighbors[b["node"]].add(a["node"])
    return {name: tuple(ip for other, ip in hosts.items() if other not in adjacent)
            for name, adjacent in neighbors.items()}


def fabric_routes(fleet):
    """Select both socket addresses using physical adjacency, before filtering ranks."""
    if "peer_routing" not in fleet:
        return {}
    if fleet["peer_routing"] != "direct_or_switched" or "routed_send_buffer" in fleet:
        raise ValueError("unsupported or conflicting hybrid routing settings")
    nodes = {n["alias"]: n for n in fleet["nodes"]}
    addresses = [n.get(key) for n in nodes.values() for key in ("data_host", "switched_host")]
    if not all(_ipv4(ip) for ip in addresses) or len(set(addresses)) != len(addresses):
        raise ValueError("hybrid routing requires distinct unicast addresses on both fabrics")
    direct = set()
    for left, right in fleet["links"]:
        a, b = left["node"], right["node"]
        if a == b or a not in nodes or b not in nodes:
            raise ValueError("invalid physical link")
        direct.update(((a, b), (b, a)))
    routes = {a: {} for a in nodes}
    for a, source in nodes.items():
        for b, destination in nodes.items():
            if a != b:
                key = "data_host" if (a, b) in direct else "switched_host"
                routes[a][b] = (source[key], destination[key])
    return routes


def _read_fleet(fleet_config):
    report = json.loads(Path(fleet_config).expanduser().read_text())
    one_mss_peers = routed_send_buffer_peers(report)
    routes = fabric_routes(report)
    rows = []
    names = set()
    for info in sorted(report["nodes"], key=lambda n: n["alias"]):
        alias = info["alias"]
        if alias in names or not re.fullmatch(r"mini0[1-7]", alias):
            raise ValueError(f"duplicate or invalid fleet alias {alias!r}")
        names.add(alias)
        if info["status"] not in ("ok", "partial") or not info.get("python312_path"):
            continue
        checks = info.get("completed_checks")
        if ("mlx_path" in info and not info["mlx_path"]
                and (checks is None or "python_done" in checks)):
            if alias == "mini01":
                raise ValueError("mini01 has no MLX package in its detected Python 3.12 environment; "
                                 "install MiniMesh with the metal extra there and refresh the fleet inventory")
            continue
        host = info.get("data_host") or next(filter(None, map(_ipv4, info.get("active_ips", []))), None)
        outbound_only = info.get("tcp_outbound_only", False)
        if not isinstance(outbound_only, bool):
            raise ValueError(f"{alias}: tcp_outbound_only must be boolean")
        ssh_host = info.get("ssh_host")
        bind_data_host = info.get("bind_data_host", False)
        if ssh_host is not None and not _ipv4(ssh_host):
            raise ValueError(f"{alias}: ssh_host must be a unicast IPv4 address")
        if not isinstance(bind_data_host, bool) or (bind_data_host and not _ipv4(host)):
            raise ValueError(f"{alias}: binding requires a unicast data_host")
        rows.append(dict(peer_routes=routes.get(alias), one_mss_peers=one_mss_peers.get(alias, ()),
                         outbound_only=outbound_only, ssh_host=ssh_host, bind_data_host=bind_data_host,
                         alias=alias, host=host, python=info["python312_path"], model_dir=info.get("model_dir"),
                         mlx_located=bool(info.get("mlx_path")), hf=info.get("huggingface_weights", []),
                         local=info.get("local_weights", [])))
    if not rows or rows[0]["alias"] != "mini01":
        raise ValueError("mini01 must be present in the fleet baseline with a Python 3.12 path")
    # Keep the coordinator local, then prefer hosts with a located package
    # over those whose inventory did not finish checking Python.
    rows.sort(key=lambda r: (r["alias"] != "mini01", not r["mlx_located"], r["alias"]))
    return rows, report.get("ssh_config")


def eligible_aliases(fleet_config="configs/cluster_detected.json"):
    """Reachable Python-capable aliases, with mini01 first and located MLX packages preferred."""
    rows, _ = _read_fleet(fleet_config)
    return [row["alias"] for row in rows]


def _checkpoint_candidates(row):
    groups = {}
    for path in map(Path, row["hf"] + row["local"]):
        if path.suffix == ".safetensors":
            groups.setdefault(path.parent, set()).add(path.name)
    choices = {}
    for directory, names in groups.items():
        pieces = [re.fullmatch(r"model-(\d+)-of-(\d+)\.safetensors", n) for n in names]
        numbers = [(int(m[1]), int(m[2])) for m in pieces if m]
        if "model.safetensors" not in names:
            totals = {total for _, total in numbers}
            if len(totals) != 1:
                continue
            total = totals.pop()
            if total < 1 or len(numbers) != total or sorted(i for i, _ in numbers) != list(range(1, total + 1)):
                continue
        snapshot = next((p for p in (directory, *directory.parents) if p.parent.name == "snapshots"
                         and p.parent.parent.name.startswith("models--")), None)
        if snapshot:
            identity = f"hf/{snapshot.parent.parent.name}/{snapshot.name}/{directory.relative_to(snapshot)}"
        else:
            identity = f"local/{directory.name}"
        choices.setdefault(identity, set()).add(str(directory))
    return choices


def _models(rows, model_dir, infer):
    if isinstance(model_dir, dict):
        return [model_dir[r["alias"]] for r in rows]
    paths = [r.get("model_dir") or model_dir for r in rows]
    if infer and any(path is None for path in paths):
        candidates = [_checkpoint_candidates(r) for r in rows]
        # An explicit path may settle an ambiguity when it matches a named
        # checkpoint on that host. Other explicit paths remain caller-owned.
        matches = [set(options) if p is None else {k for k, dirs in options.items() if str(p) in dirs}
                   for p, options in zip(paths, candidates)]
        common = set.intersection(*(m for p, m in zip(paths, matches) if p is None or m))
        if len(common) != 1:
            details = ", ".join(sorted(common)) or "no common complete safetensors checkpoint"
            raise ValueError(f"{details}; specify --model-dir or per-host model_dir")
        identity = common.pop()
        for i, options in enumerate(candidates):
            if paths[i] is None:
                if len(options[identity]) != 1:
                    raise ValueError(f"ambiguous {identity} paths on {rows[i]['alias']}: {sorted(options[identity])}")
                paths[i] = next(iter(options[identity]))
    return paths


def _nodes(mode, size, model_dir, fleet_config, *, infer=True):
    if mode == "sim":
        aliases = [f"sim{r:02d}" for r in range(size)]
        rows = [dict(alias=a, host="127.0.0.1", python=sys.executable) for a in aliases]
        ssh_config = None
    elif mode == "cluster":
        rows, ssh_config = _read_fleet(fleet_config)
        if isinstance(model_dir, dict):
            rows = [row for row in rows if row["alias"] in model_dir]
            if not rows or rows[0]["alias"] != "mini01":
                raise ValueError("the per-host model directory mapping must include mini01")
        if len(rows) < size:
            raise ValueError(f"need {size} eligible Python 3.12 ranks for MLX; found {len(rows)}")
        rows = rows[:size]
    else:
        raise ValueError("mode must be sim or cluster")

    nodes = []
    for row, path in zip(rows, _models(rows, model_dir, mode == "cluster" and infer)):
        if path is not None:
            path = str(Path(path).expanduser().resolve()) if mode == "sim" else str(path)
        nodes.append(_Node(row["alias"], row["host"], row["python"], path, row.get("outbound_only", False),
                           row.get("ssh_host"), row.get("bind_data_host", False), row.get("one_mss_peers", ()),
                           row.get("peer_routes")))
    return nodes, ssh_config


def _command(node, rank, mode, ssh_config, digest):
    if mode == "sim" or rank == 0:
        return [node.python, "-u", "-m", "minimesh.runtime.worker", "--stdio"]
    ssh = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", "-o", "ConnectionAttempts=1",
           "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=2", "-o", "ClearAllForwardings=yes",
           "-o", "StrictHostKeyChecking=yes", "-o", "ForwardAgent=no", "-o", "RemoteCommand=none"]
    if ssh_config:
        ssh += ["-F", str(ssh_config)]
    bootstrap = Path(_release.__file__).read_text(encoding="utf-8")
    # OpenSSH interprets the remote command with a shell. Quote each argument,
    # including the interpreter path discovered by fleet_recon.
    remote = shlex.join(["env", "MINIMESH_BACKEND=mlx", node.python, "-B", "-u", "-c", bootstrap, digest])
    return [*ssh, node.ssh_host or node.alias, remote]


class _Child:
    """Dedicated readers keep both pipes drained. A slow SSH write cannot stall other ranks."""

    def __init__(self, rank, node, command, env, events):
        self.rank, self.node, self.events = rank, node, events
        self.host = node.host
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
                                     start_new_session=True, cwd=_PACKAGE.parent, env=env)
        self.outbox = queue.Queue()
        self.diagnostics = deque(maxlen=16)
        self.last_seen = time.monotonic()
        self.started = False
        self.listening = None
        self.fragment = None
        self.threads = []
        for work in (self._stdout, self._stderr, self._stdin):
            thread = threading.Thread(target=work, daemon=True, name=f"rank-{rank}-{work.__name__}")
            thread.start()
            self.threads.append(thread)

    def _stdout(self):
        try:
            with self.proc.stdout as stdout:
                for line in stdout:
                    try:
                        msg = json.loads(line)
                        if not isinstance(msg, dict):
                            raise ValueError("worker stdout must contain JSON objects")
                    except ValueError as exc:
                        self.events.put((self.rank, exc))
                        break
                    self.events.put((self.rank, msg))
        finally:
            self.events.put((self.rank, _EOF))

    def _stderr(self):
        with self.proc.stderr as stderr:
            for line in stderr:
                self.diagnostics.append(line.rstrip()[-1000:])

    def _stdin(self):
        try:
            with self.proc.stdin as stdin:
                while (msg := self.outbox.get()) is not None:
                    stdin.write(msg + "\n")
                    stdin.flush()
        except (OSError, ValueError) as exc:
            self.events.put((self.rank, exc))

    def send(self, kind, **fields):
        self.outbox.put(json.dumps({"type": kind, **fields}, separators=(",", ":"), allow_nan=False))

    def fail(self, reason):
        return RuntimeError(f"{self.node.alias} rank {self.rank}: {reason}\n" + "\n".join(self.diagnostics))


@contextmanager
def _interruptible():
    """Ensure a normal SIGTERM/HUP on the launcher also tears down its rank group."""
    previous = {}
    def interrupt(signum, frame):
        raise InterruptedError(f"launcher received signal {signum}")
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGTERM, signal.SIGHUP):
            if signal.getsignal(sig) == signal.SIG_DFL:
                previous[sig] = signal.signal(sig, interrupt)
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def _close(children, success):
    for child in children:
        child.send("exit" if success else "stop", reason="launcher finished" if success else "peer or launcher failure")
        child.outbox.put(None)
    for sig, grace in ((None, 2.0 if success else 0.35), (signal.SIGTERM, 0.75), (signal.SIGKILL, 2.0)):
        deadline = time.monotonic() + grace
        for child in children:
            if child.proc.poll() is None and sig is not None:
                try:
                    os.killpg(child.proc.pid, sig)
                except ProcessLookupError:
                    pass
        for child in children:
            try:
                child.proc.wait(max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                pass
        if all(c.proc.poll() is not None for c in children):
            break
    for child in children:
        for thread in child.threads:
            thread.join(timeout=0.2)
    if success:
        for child in children:
            if child.proc.returncode != 0:
                raise child.fail(f"worker exited with status {child.proc.returncode}")


def run_case(case, world_size, model_dir=None, *, mode="sim", fleet_config="configs/cluster_detected.json",
             options=None, trace_path=None, backend=None, startup_timeout=120.0,
             heartbeat_timeout=30.0, workload_timeout=1800.0):
    """Run one workload and export its calibrated trace. Return fragments in rank order.

    Cluster rank zero runs locally on mini01. Other ranks prefer hosts with MLX
    located by fleet reconnaissance, in alias order. Optional node fields data_host and model_dir
    select a data-plane interface and a host-specific checkpoint path. A
    model_dir mapping keyed by alias takes precedence over node model paths.
    """
    validate_world(world_size)
    if case not in CASES or any(not math.isfinite(t) or t <= 0 for t in
                                (startup_timeout, heartbeat_timeout, workload_timeout)):
        raise ValueError("unknown case or nonpositive/nonfinite timeout")
    # Rank-local EP shards are explicitly selected by the caller, even if the
    # fleet inventory has an older default PP checkpoint on each host.
    if case == "ep_qwen35_moe" and mode == "cluster" and isinstance(model_dir, str):
        fleet, _ = _read_fleet(fleet_config)
        model_dir = {row["alias"]: model_dir for row in fleet[:world_size]}
    nodes, ssh_config = _nodes(mode, world_size, model_dir, fleet_config, infer=not case.startswith("ep_"))
    if any(n.outbound_only for n in nodes):
        from minimesh.transport.tcp_async import mesh_order
        order = mesh_order([n.outbound_only for n in nodes])
        options = dict(options or {})
        if "tcp_dial_order" in options and list(options["tcp_dial_order"])[-1] != order[-1]:
            raise ValueError("TCP dial order would require an outbound-only node to accept peers")
        options.setdefault("tcp_dial_order", order)
    files = _release.package_sources(_PACKAGE)
    digest = _release.source_digest(files)
    archive = _release.pack(files) if mode == "cluster" else None
    run_id = uuid.uuid4().hex
    event_queue = queue.Queue()
    children = []
    backend = backend or ("mlx" if mode == "cluster" else "numpy")
    if backend not in ("numpy", "mlx") or (mode == "cluster" and backend != "mlx"):
        raise ValueError("simulation requires numpy or mlx; cluster requires mlx")
    environment = {**os.environ, "MINIMESH_BACKEND": backend, "PYTHONUNBUFFERED": "1",
                   "PYTHONDONTWRITEBYTECODE": "1"}
    if mode == "sim":
        environment.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    ping_every = min(1.0, heartbeat_timeout / 4)

    def start(child):
        if child.started:
            raise child.fail("duplicate code readiness")
        bind_host = "0.0.0.0" if mode == "cluster" else "127.0.0.1"
        if child.node.bind_data_host and not child.node.peer_routes:
            bind_host = child.host
        child.send("start", rank=child.rank, world_size=world_size, run_id=run_id, expected_sha256=digest,
                   case=case, mode=mode, backend=backend, options=options or {}, model_dir=child.node.model_dir,
                   transport="tcp" if mode == "cluster" else "local_sim",
                   bind_host=bind_host, source_host=child.host if child.node.bind_data_host else None,
                   advertise_host=child.host or "0.0.0.0", one_mss_peers=child.node.one_mss_peers,
                   port=0, heartbeat_interval_s=ping_every, heartbeat_timeout_s=heartbeat_timeout,
                   connect_timeout_s=startup_timeout)
        child.started = True
        child.last_seen = time.monotonic()

    def collect(kind, deadline):
        pending = set(range(world_size))
        next_ping = time.monotonic() + ping_every
        while pending:
            now = time.monotonic()
            if now >= deadline:
                raise TimeoutError(f"deadline waiting for {kind} from ranks {sorted(pending)}")
            if now >= next_ping:
                for c in children:
                    if c.started and c.proc.poll() is None:
                        c.send("ping")
                    if c.listening is not None and c.rank in pending and now - c.last_seen > heartbeat_timeout:
                        raise TimeoutError(f"no heartbeat from {c.node.alias} rank {c.rank} while waiting for {kind}")
                next_ping = now + ping_every
            try:
                rank, message = event_queue.get(timeout=max(0, min(deadline, next_ping) - now))
            except queue.Empty:
                continue
            c = children[rank]
            if message is _EOF:
                if c.fragment is not None and c.proc.poll() in (None, 0):
                    continue
                raise c.fail(f"worker stream closed before {kind}")
            if isinstance(message, Exception):
                raise c.fail(str(message)) from message
            c.last_seen = time.monotonic()
            tag = message.get("type")
            if message.get("rank", rank) != rank:
                raise c.fail("worker reported the wrong rank")
            if tag == "heartbeat":
                continue
            if tag == "need_code" and not c.started and archive is not None:
                c.send("code", archive=archive)
                continue
            if tag == "code_ready" and message.get("sha256") == digest:
                c.host = c.host or _ipv4(message.get("server_ip"))
                if not c.host:
                    raise c.fail("no IPv4 data-plane address; specify data_host in the fleet config")
                start(c)
                continue
            if tag == "error":
                raise c.fail(message.get("error", "worker failed"))
            if tag != kind or rank not in pending:
                raise c.fail(f"unexpected {tag!r} while waiting for {kind}")
            if kind == "listening":
                if (not c.started or message.get("sha256") != digest
                        or not 1 <= message["port"] <= 65535 or not isinstance(message["memory"], dict)):
                    raise c.fail("worker checksum, endpoint or memory profile mismatch")
                c.listening = message
            elif kind == "result":
                result, snap = message["result"], message["snapshot"]
                if (not isinstance(result, dict) or snap["rank"] != rank or snap["samples"] < 1
                        or any(e["pid"] != rank for e in snap["events"])):
                    raise c.fail("invalid result or uncalibrated trace fragment")
                c.fragment = dict(rank=rank, alias=c.node.alias, result=result, snapshot=snap,
                                  source_sha256=digest, run_id=run_id)
            pending.remove(rank)

    with _interruptible():
        success = False
        try:
            deadline = time.monotonic() + startup_timeout
            for rank, node in enumerate(nodes):
                command = _command(node, rank, mode, ssh_config, digest)
                child = _Child(rank, node, command, environment, event_queue)
                children.append(child)
                if mode == "sim" or rank == 0:
                    start(child)
            collect("listening", deadline)
            if not children[0].host:
                # UDP connect chooses a local route without transmitting a datagram.
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as route:
                    route.connect((children[1].host, children[1].listening["port"]))
                    children[0].host = route.getsockname()[0]
            endpoints = [[c.host, c.listening["port"]] for c in children]
            profiles = [c.listening["memory"] for c in children]
            for c in children:
                routes = c.node.peer_routes
                selected = [routes.get(peer.node.alias) for peer in children] if routes else None
                c.send("connect", endpoints=endpoints, node_profiles=profiles, peer_routes=selected)
            collect("ready", deadline)
            for c in children:
                c.send("run")
            collect("result", time.monotonic() + workload_timeout)
            success = True
        finally:
            _close(children, success)
    fragments = [c.fragment for c in children]
    export_trace(trace_path or f"traces/{mode}_{case}.json", [f["snapshot"] for f in fragments],
                 measurements=dict(case=case, mode=mode, backend=backend, world_size=world_size,
                                   run_id=run_id, source_sha256=digest, ranks=[c.node.alias for c in children]))
    return fragments


def main(argv=None):
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("case", choices=CASES)
    args.add_argument("--world-size", type=int, required=True)
    args.add_argument("--mode", choices=("sim", "cluster"), default="sim")
    args.add_argument("--fleet-config", default="configs/cluster_detected.json",
                      help="fleet inventory with mini01 as coordinator; completed Python probes "
                           "without MLX are excluded, incomplete probes are fallback candidates")
    args.add_argument("--model-dir")
    args.add_argument("--draft-model-dir", help="native speculative draft checkpoint on rank zero")
    args.add_argument("--model-engine", choices=("minimesh", "mlx_lm"),
                      help="decoder layer implementation for generation")
    args.add_argument("--options-json", type=json.loads, default={})
    args.add_argument("--trace-out")
    args.add_argument("--backend", choices=("numpy", "mlx"), help="tensor backend for local simulation")
    add_draft_arguments(args)
    p = args.parse_args(argv)
    p.options_json.update(draft_overrides(p))
    if p.draft_model_dir is not None:
        p.options_json["draft_model_dir"] = p.draft_model_dir
    if p.model_engine is not None:
        p.options_json["model_engine"] = p.model_engine
    fragments = run_case(p.case, p.world_size, p.model_dir, mode=p.mode, fleet_config=p.fleet_config,
                         options=p.options_json, trace_path=p.trace_out, backend=p.backend)
    print(json.dumps([{"rank": f["rank"], "result": f["result"]} for f in fragments]))


if __name__ == "__main__":
    main()
