"""Offline control-plane tests using real child processes and a local SSH stand-in."""

import json
import os
from pathlib import Path
import sys

import pytest

from minimesh.runtime import launcher


_WORKER = r'''
import json, os, signal, sys, time
from pathlib import Path
from minimesh.runtime._release import package_fingerprint

start = json.loads(sys.stdin.readline())
rank, options = start["rank"], start["options"]
def respond(kind, **fields):
    print(json.dumps(dict(type=kind, rank=rank, **fields)), flush=True)
def wait_for(kind):
    for line in sys.stdin:
        msg = json.loads(line)
        if msg["type"] == "ping":
            continue
        if msg["type"] in ("exit", "stop"):
            sys.exit(0)
        assert msg["type"] == kind, (kind, msg)
        return msg
    sys.exit(0)
Path(options["logs"], f"rank{rank}.pid").write_text(str(os.getpid()))
checksum = "wrong" if options.get("mismatch") == rank else package_fingerprint()
respond("listening", port=50900 + rank, memory={"owner":rank}, sha256=checksum)
connect = wait_for("connect")
assert [p["owner"] for p in connect["node_profiles"]] == list(range(start["world_size"]))
respond("ready")
wait_for("run")
if options.get("silent") == rank:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    time.sleep(60)
if options.get("fail") == rank:
    print("synthetic rank failure", file=sys.stderr, flush=True)
    respond("error", error="synthetic rank failure")
    sys.exit(2)
respond("heartbeat")
respond("result", result={"backend": os.environ["MINIMESH_BACKEND"], "model":start["model_dir"],
        "endpoints":connect["endpoints"], "release":str(Path.cwd())}, snapshot={
        "rank":rank, "samples":3, "offset_us":0, "min_rtt_us":0, "events":[
        {"ph":"X","pid":rank,"tid":0,"ts":100.0,"dur":1.0,"name":"compute","args":{}}]})
wait_for("exit")
'''


@pytest.fixture
def tiny_release(tmp_path, monkeypatch):
    package = tmp_path / "checkout" / "minimesh"
    runtime = package / "runtime"
    runtime.mkdir(parents=True)
    (package / "__init__.py").touch()
    (runtime / "__init__.py").touch()
    (runtime / "_release.py").write_bytes(Path(launcher._release.__file__).read_bytes())
    (runtime / "worker.py").write_text(_WORKER)
    monkeypatch.setattr(launcher, "_PACKAGE", package)
    return package


def _fleet(tmp, monkeypatch):
    commands = tmp / "fake-bin"
    commands.mkdir()
    ssh = commands / "ssh"
    ssh.write_text(f"#!{sys.executable}\n" + r'''
import os, shlex, sys
from pathlib import Path
alias, command = sys.argv[-2:]
assert alias in ("mini03", "mini05")
args = shlex.split(command)
assert args[:2] == ["env", "MINIMESH_BACKEND=mlx"]
home = Path(os.environ["FLEET_ROOT"], alias)
home.mkdir(exist_ok=True)
env = dict(os.environ, HOME=str(home), MINIMESH_BACKEND="mlx",
           SSH_CONNECTION=f"192.0.2.1 1234 192.0.2.{int(alias[-2:])} 22")
os.execve(args[2], args[2:], env)
''')
    ssh.chmod(0o755)
    python = tmp / "python with spaces"
    python.symlink_to(sys.executable)
    monkeypatch.setenv("PATH", str(commands))  # Every SSH connection stays inside the fixture.
    monkeypatch.setenv("FLEET_ROOT", str(tmp))
    rows = []
    for i in range(1, 6):
        host = f"mini{i:02d}"
        model = f"/srv/{host}/hf/models--lab--tiny/snapshots/abc"
        rows.append(dict(alias=host, status="ok" if i % 2 else "unreachable", python312_path=str(python),
                         active_ips=[] if i > 1 else ["192.0.2.1"],
                         huggingface_weights=[f"{model}/model-0000{j}-of-00002.safetensors" for j in (1, 2)]))
    path = tmp / "fleet.json"
    path.write_text(json.dumps({"nodes": rows, "ssh_config": "/fixture/config"}))
    return path


def test_ssh_release_sync_reuse_rank_mapping_and_trace(tiny_release, tmp_path, monkeypatch):
    fleet = _fleet(tmp_path, monkeypatch)
    assert launcher.eligible_aliases(fleet) == ["mini01", "mini03", "mini05"]
    trace = tmp_path / "trace.json"
    files = launcher._release.package_sources(tiny_release)
    digest = launcher._release.source_digest(files)
    releases = {}
    for _ in range(2):
        parts = launcher.run_case("pp_blocking", 3, mode="cluster", fleet_config=fleet, trace_path=trace,
                                  options={"logs":str(tmp_path)}, startup_timeout=10, workload_timeout=5)
        for rank, alias in enumerate(("mini01", "mini03", "mini05")):
            result = parts[rank]["result"]
            assert parts[rank]["source_sha256"] == digest
            assert result["backend"] == "mlx"
            assert result["model"] == f"/srv/{alias}/hf/models--lab--tiny/snapshots/abc"
            assert [p[0] for p in result["endpoints"]] == ["192.0.2.1", "192.0.2.3", "192.0.2.5"]
            if rank:
                source = Path(result["release"]) / "minimesh/runtime/worker.py"
                assert source == tmp_path / alias / ".cache/minimesh/releases" / digest / "minimesh/runtime/worker.py"
                assert source.read_bytes() == (tiny_release / "runtime/worker.py").read_bytes()
                stamp = source.stat().st_ino, source.stat().st_mtime_ns
                assert releases.setdefault(alias, stamp) == stamp
        data = json.loads(trace.read_text())
        assert data["otherData"]["measurements"]["source_sha256"] == digest
        assert {e["pid"] for e in data["traceEvents"] if e["ph"] == "X"} == {0, 1, 2}


def test_fleet_prefers_located_mlx_and_keeps_incomplete_probes_as_fallback(tmp_path, monkeypatch):
    fleet = _fleet(tmp_path, monkeypatch)
    report = json.loads(fleet.read_text())
    rows = report["nodes"]
    for row in rows:
        row.update(status="partial", completed_checks=["python_done"], mlx_path="/env/mlx")
    rows[1].update(mlx_path=None)  # Finished Python scan, package absent.
    rows[2].update(mlx_path=None, completed_checks=[])  # Probe interrupted.
    del rows[3]["mlx_path"]  # Manually maintained host without package metadata.
    fleet.write_text(json.dumps(report))
    assert launcher.eligible_aliases(fleet) == ["mini01", "mini05", "mini03", "mini04"]
    nodes, _ = launcher._nodes("cluster", 2, "/qwen", fleet)
    assert [n.alias for n in nodes] == ["mini01", "mini05"]
    nodes, _ = launcher._nodes("cluster", 2, {"mini01": "/one", "mini03": "/three"}, fleet)
    assert [(n.alias, n.model_dir) for n in nodes] == [("mini01", "/one"), ("mini03", "/three")]
    rows[0].update(mlx_path=None)
    fleet.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="mini01 has no MLX.*refresh"):
        launcher.eligible_aliases(fleet)


def test_sim_checksum_failure_lost_heartbeat_and_failure_cleanup(tiny_release, tmp_path):
    for flags, error, match in [({"mismatch":1}, RuntimeError, "checksum"),
                                ({"silent":0}, TimeoutError, "heartbeat"),
                                ({"fail":1}, RuntimeError, "synthetic rank failure")]:
        with pytest.raises(error, match=match):
            launcher.run_case("ep_shadow", 2, options={"logs":str(tmp_path), **flags}, trace_path=tmp_path/"bad.json",
                              startup_timeout=10, heartbeat_timeout=.5, workload_timeout=10)
        assert not (tmp_path / "bad.json").exists()
        for file in tmp_path.glob("*.pid"):
            with pytest.raises(ProcessLookupError):
                os.kill(int(file.read_text()), 0)


def test_cluster_refuses_ambiguous_and_incomplete_model_choices(tmp_path, monkeypatch):
    fleet = _fleet(tmp_path, monkeypatch)
    report = json.loads(fleet.read_text())
    for row in report["nodes"]:
        row["local_weights"] = ["/models/second/model.safetensors"]
    fleet.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="hf/models--lab--tiny.*local/second"):
        launcher._nodes("cluster", 2, None, fleet)
    for row in report["nodes"]:
        row["local_weights"] = ["/models/T/test.gguf"]
        row["huggingface_weights"].pop()
    fleet.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="no common complete"):
        launcher._nodes("cluster", 2, None, fleet)
    nodes, _ = launcher._nodes("cluster", 2, {"mini01":"/one", "mini03":"/three"}, fleet)
    assert [n.model_dir for n in nodes] == ["/one", "/three"]


def test_tb_fleet_keeps_physical_neighbors_when_selecting_ranks():
    fleet = Path(__file__).resolve().parents[1] / "configs/cluster_tb7.json"
    nodes, ssh_config = launcher._nodes("cluster", 2, {"mini01": "/one", "mini03": "/three"}, fleet)
    first, third = nodes
    assert ssh_config == "/dev/null"
    assert first.bind_data_host and third.bind_data_host
    assert (first.host, third.host) == ("172.30.0.1", "172.30.0.3")
    assert launcher._command(third, 1, "cluster", ssh_config, "dummy")[-2] == "192.0.2.103"
    assert set(first.one_mss_peers) == {f"172.30.0.{i}" for i in (3, 4, 5, 6)}
    assert first.host in third.one_mss_peers
    assert launcher.routed_send_buffer_peers({"nodes": []}) == {}


def test_hybrid_routes_follow_physical_links_even_for_rank_subsets():
    from minimesh.runtime.launcher import _nodes
    fleet = Path(__file__).resolve().parents[1] / "configs/cluster_hybrid7.json"
    for aliases in (list(range(1, 8)), [1, 3, 7]):
        selected = {f"mini{i:02}": "model" for i in aliases}
        nodes, _ = _nodes("cluster", len(aliases), selected, fleet)
        for a, src in zip(aliases, nodes, strict=True):
            for b, dst in zip(aliases, nodes, strict=True):
                if a == b:
                    continue
                expected = "172.30.0." if abs(a - b) in (1, 6) else "192.0.2.10"
                assert src.peer_routes[dst.alias] == (expected + str(a), expected + str(b))
                assert not src.one_mss_peers
