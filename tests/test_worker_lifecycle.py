"""Exercise worker process control over real pipes without connecting to a remote host."""

import json
import os
from pathlib import Path
import select
import signal
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from minimesh.runtime.worker import _check_shared_budget


def _worker(*args):
    return subprocess.Popen([sys.executable, "-m", "minimesh.runtime.worker", *map(str, args)],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            bufsize=0, env={**os.environ, "OPENBLAS_NUM_THREADS": "1"})


def _line(worker, timeout=6):
    assert select.select([worker.stdout], [], [], timeout)[0], "worker produced no lifecycle event"
    data = worker.stdout.readline()
    assert data, worker.stderr.read().decode()
    return json.loads(data)


def _until(worker, kind):
    until = time.monotonic() + 8
    while True:
        event = _line(worker, max(0, until-time.monotonic()))
        if event["type"] == kind:
            return event


@pytest.mark.parametrize("cause", ["signal", "eof", "watchdog"])
def test_stdio_worker_shutdown_flushes_trace(tmp_path, cause):
    out = tmp_path / "rank0.json"
    with _worker("--stdio", "--trace-out", out) as worker:
        try:
            start = {"type": "start", "rank": 0, "world_size": 2, "transport": "local_sim",
                     "backend": "numpy", "model_dir": str(tmp_path), "case": "ep_uniform",
                     "heartbeat_interval_s": .08,
                     "heartbeat_timeout_s": .6 if cause == "watchdog" else 10}
            worker.stdin.write((json.dumps(start) + "\n").encode())
            worker.stdin.flush()
            listening = _until(worker, "listening")
            assert 0 < listening["port"] < 65536 and listening["memory"]["physical_bytes"] > 0
            assert len(listening["sha256"]) == 64
            if cause == "signal":
                worker.send_signal(signal.SIGINT)
            elif cause == "eof":
                worker.stdin.close()
            else:
                assert _until(worker, "heartbeat")["phase"] == "listening"
            event = _until(worker, "error")
            token = {"signal": "SIGINT", "eof": "disconnected", "watchdog": "watchdog"}[cause]
            assert token in event["error"]
            assert worker.wait(timeout=4) == (130 if cause == "signal" else 1)
            doc = json.loads(out.read_text())
            assert doc["otherData"]["clocks"][0]["rank"] == 0
            m = doc["otherData"]["measurements"]
            assert m["status"] == "error" and token in m["error"] and m["peak_rss_bytes"] > 0
        finally:
            if worker.poll() is None:
                worker.kill()


def test_direct_worker_sigterm_during_tcp_bootstrap(tmp_path):
    out = tmp_path / "stopped.json"
    with socket.create_server(("127.0.0.1", 0)) as reserved:
        port = reserved.getsockname()[1]
    topology = json.dumps([["127.0.0.1", port], ["127.0.0.1", port]])
    with _worker("--rank", 0, "--world-size", 2, "--topology-json", topology, "--backend",
                 "numpy", "--model-dir", tmp_path, "--trace-out", out) as worker:
        try:
            assert _until(worker, "listening")["port"] == port
            time.sleep(.2)
            worker.terminate()
            assert "SIGTERM" in _until(worker, "error")["error"]
            assert worker.wait(timeout=4) == 143 and json.loads(out.read_text())["traceEvents"]
        finally:
            if worker.poll() is None:
                worker.kill()


def test_local_sim_cannot_spend_the_same_hosts_available_bytes_per_rank():
    plan = SimpleNamespace(ranks=[SimpleNamespace(total_bytes=60), SimpleNamespace(total_bytes=41)])
    profiles = [SimpleNamespace(safe_bytes=100), SimpleNamespace(safe_bytes=103)]
    with pytest.raises(MemoryError, match="101 B together"):
        _check_shared_budget(plan, profiles)
    profiles[0].safe_bytes = 101
    _check_shared_budget(plan, profiles)


@pytest.mark.parametrize("loss", ["disconnected", "silent"])
def test_direct_worker_detects_dead_or_silent_peer_on_tcp(tmp_path, loss):
    from minimesh.transport.local_sim import local_listeners
    from minimesh.transport.tcp_async import TCPTransport

    with local_listeners(2) as sockets:
        endpoints = [s.getsockname() for s in sockets]
        sockets[0].close()
        trace = tmp_path / "lost-peer.json"
        with _worker("--rank", 0, "--world-size", 2, "--topology-json", json.dumps(endpoints),
                     "--backend", "numpy", "--model-dir", tmp_path, "--case", "ep_uniform",
                     "--heartbeat-interval", .08, "--heartbeat-timeout", ".55",
                     "--connect-timeout", 6, "--trace-out", trace) as worker:
            try:
                assert _until(worker, "listening")["port"] == endpoints[0][1]
                # This real rank connects but never replies to calibration or liveness probes.
                with TCPTransport(1, endpoints, listener=sockets[1], connect_timeout=5) as peer:
                    if loss == "disconnected":
                        peer.close()
                    message = _until(worker, "error")["error"]
                    if loss == "silent":
                        assert "rank 1 heartbeat watchdog expired" in message
                    else:
                        assert any(word in message.lower() for word in ("disconnect", "connection", "pipe", "peer"))
                    assert worker.wait(timeout=3) == 1
                    assert json.loads(trace.read_text())["otherData"]["measurements"]["status"] == "error"
            finally:
                if worker.poll() is None:
                    worker.kill()


def test_two_direct_cli_workers_execute_admitted_ep_and_export_calibrated_traces(tmp_path):
    from minimesh.transport.local_sim import local_listeners

    with local_listeners(2) as listeners:
        topology = json.dumps([s.getsockname() for s in listeners])
    workers = [_worker("--rank", rank, "--world-size", 2, "--topology-json", topology,
                       "--backend", "numpy", "--model-dir", tmp_path, "--case", "ep_shadow",
                       "--options-json", '{"moe_tokens_per_rank":3}', "--trace-out", tmp_path / f"{rank}.json")
               for rank in range(2)]
    try:
        for rank, p in enumerate(workers):
            out, err = p.communicate(timeout=15)
            assert p.returncode == 0, (out, err)
            messages = [json.loads(line) for line in out.splitlines()]
            assert [m["type"] for m in messages if m["type"] != "heartbeat"] == ["listening", "ready", "result"]
            result = messages[-1]["result"]
            assert result["case"] == "ep_shadow" and result["routed_tokens"] == 3
            assert 0 < result["admission"]["total_bytes"] <= result["memory_profile"]["safe_bytes"]
            assert result["peak_rss_bytes"] > 0 and result["swap_sample_interval_s"] == .5
            other = json.loads((tmp_path / f"{rank}.json").read_text())["otherData"]
            assert other["clocks"][0]["samples"] == 3 and other["clocks"][0]["rank"] == rank
    finally:
        for p in workers:
            if p.poll() is None:
                p.kill()
            p.wait()
