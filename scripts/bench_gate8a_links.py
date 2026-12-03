#!/usr/bin/env python3
"""Benchmark every unordered C7 pair serially, with both sockets bound to data /32s."""
import getpass
import argparse
import json
import os
from pathlib import Path
import shlex
import socket
import statistics
import subprocess
import sys
import time
from contextlib import ExitStack
from itertools import combinations

from minimesh.core.backend import get_backend
from minimesh.core.protocol import QuantMode
from minimesh.runtime import _release
from minimesh.runtime.launcher import routed_send_buffer_peers
from minimesh.transport.tcp_async import TCPTransport
from bench_gate3_links import PYTHON, TIMEOUT, admit, exchange, readline

SIZES = (8, 64, 512, 4096)
MODES = (QuantMode.BF16, QuantMode.INT8)
ROOT = Path(__file__).resolve().parents[1]
CTRL_SOURCE_IP = os.environ.get("MINIMESH_CTRL_SOURCE_IP", os.environ.get("MINIMESH_CTRL_SUBNET_PREFIX", "192.0.2.10") + "1")
SSH_USER = os.environ.get("MINIMESH_SSH_USER", getpass.getuser())

# Stage exactly the coordinator's measured sources in a private disposable directory.
BOOT = """
import base64, io, json, os, subprocess, sys, tempfile, zipfile
from pathlib import Path
with tempfile.TemporaryDirectory(prefix="minimesh-gate8a-") as tmp:
    msg = json.loads(sys.stdin.readline())
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(msg["archive"], validate=True))) as z:
        z.extractall(tmp)
    os.chdir(tmp)
    sys.path[:0] = [tmp, str(Path(tmp)/"scripts")]
    from minimesh.runtime._release import package_fingerprint
    assert package_fingerprint() == msg["sha256"]
    env = dict(os.environ, PYTHONPATH=tmp, PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([sys.executable, "-B", "-u", "scripts/bench_gate8a_links.py", *sys.argv[1:]],
                   check=True, timeout=int(sys.argv[6]), env=env)
"""


def payload_rtt(net):
    # Timestamp one complete payload send+echo. Both legs use the named codec.
    be = net.backend
    rows = []
    for i, size in enumerate((8, 64)):
        shape = (size//2, 1024)
        payload = be.cast(be.zeros(shape) + .25, "bfloat16")
        be.eval(payload)
        for j, mode in enumerate(MODES):
            times = []
            for k in range(20):
                tag = 10000 + i*100 + j*20 + k
                if net.rank == 0:
                    start = time.perf_counter_ns()
                    net.send(payload, 1, tag, mode).result(TIMEOUT)
                    received = net.recv(1, tag).result(TIMEOUT)
                    be.eval(received)
                    elapsed = (time.perf_counter_ns()-start)/1e6
                    if k >= 3:
                        times.append(elapsed)
                    if k == 0 and (tuple(received.shape) != shape or be.dtype(received) != "bfloat16"
                                   or not .2475 <= received[0,0].item() <= .2525):
                        raise ValueError("invalid echo payload")
                else:
                    received = net.recv(0, tag).result(TIMEOUT)
                    net.send(received, 0, tag, mode).result(TIMEOUT)
            if times:
                rows.append(dict(size_kib=size, mode=mode.name, median_ms=statistics.median(times), samples_ms=times))
    return rows


def worker(rank, host, control_only, one_mss_peers):
    profile = admit()
    with socket.create_server((host, 0)) as listener:
        print(json.dumps({"port":listener.getsockname()[1], "safe_bytes":profile.safe_bytes}), flush=True)
        endpoints = [tuple(e) for e in json.loads(input())]
        with TCPTransport(rank, endpoints, listener=listener, backend=get_backend("mlx"),
                          connect_timeout=TIMEOUT, source_host=host, one_mss_peers=one_mss_peers) as net:
            sock = net._sockets[1-rank]
            local, remote = sock.getsockname()[0], sock.getpeername()[0]
            if (local, remote) != (host, endpoints[1-rank][0]):
                raise RuntimeError(f"incorrect data socket {local} -> {remote}")
            report = exchange(net, () if control_only else SIZES, MODES)
            report["payload_rtt"] = [] if control_only else payload_rtt(net)
            report["socket"] = [local,remote]
            report["send_buffer"] = sock.getsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF)
            report["mss"] = sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_MAXSEG)
            if remote in one_mss_peers and report["send_buffer"] != report["mss"]:
                raise RuntimeError("routed send buffer readback differs from negotiated MSS")
    print(json.dumps(report), flush=True)


def stop(proc):
    if proc.poll() is None:
        proc.kill()
        proc.wait()


def pair(a, b, bundle, control_only, buffer_peers, pair_timeout):
    from tb_net.ring_node import route
    with ExitStack() as stack:
        peers, endpoints = [], []
        for rank, node in enumerate((a,b)):
            ip = node["ssh_host"]
            if route(ip)["interface"] != ("lo0" if ip == CTRL_SOURCE_IP else "en0"):
                raise ValueError(f"SSH route changed for {ip}")
            cmd = shlex.join(["env", "MINIMESH_BACKEND=mlx", PYTHON, "-B", "-u", "-c", BOOT,
                              "--worker", str(rank), node["data_host"], "control" if control_only else "full", json.dumps(buffer_peers.get(node["alias"], ())), str(pair_timeout)])
            ssh = ["/usr/bin/ssh", "-F", "/dev/null", "-b", CTRL_SOURCE_IP, "-o", "StrictHostKeyChecking=yes",
                   "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "-T", f"{SSH_USER}@{ip}", cmd]
            p = subprocess.Popen(ssh, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            stack.callback(stop,p)
            p.stdin.write(bundle+"\n")
            p.stdin.flush()
            ready=readline(p.stdout)
            endpoints.append([node["data_host"], ready["port"]])
            peers.append(p)
        for p in peers:
            p.stdin.write(json.dumps(endpoints)+"\n")
            p.stdin.flush()
        reports=[]
        for p in peers:
            out,_=p.communicate(timeout=pair_timeout + 10)
            if p.returncode:
                raise RuntimeError(f"worker exited {p.returncode}")
            reports.append(json.loads(out))
        return dict(nodes=[a["alias"],b["alias"]], sockets=[r["socket"] for r in reports],
                    send_buffers=[r["send_buffer"] for r in reports], mss=[r["mss"] for r in reports],
                    control_rtt_ms=reports[0]["rtt_ms"], payload_rtt=reports[0]["payload_rtt"],
                    rows=reports[0]["rows"]+reports[1]["rows"])


def main():
    from tb_net import ring_controller as c
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mtu", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--hops", type=int, nargs="+", choices=(1, 2, 3), default=(1, 2, 3))
    parser.add_argument("--control-only", action="store_true", help="measure the Gate 3 small-frame RTT only")
    args=parser.parse_args()
    config=json.loads(c.CONFIG.read_text())
    buffer_peers = routed_send_buffer_peers(config)
    plans=c.make_plans(config)
    for p in plans.values():
        p["mtu"]=args.mtu
    c.read_fleet(plans,"verify")
    sources=_release.package_sources(ROOT/"minimesh")
    digest=_release.source_digest(sources)
    for name in ("bench_gate3_links.py","bench_gate8a_links.py"):
        sources["scripts/"+name]=(ROOT/"scripts"/name).read_bytes()
    bundle=json.dumps(dict(sha256=digest,archive=_release.pack(sources)))
    metadata=dict(mtu=args.mtu,control_only=args.control_only,source_sha256=_release.source_digest(sources),config=config)
    report=json.loads(args.output.read_text()) if args.output.exists() else dict(**metadata,pairs=[])
    if any(report[k] != v for k,v in metadata.items()):
        raise ValueError("existing results have different MTU, code or fleet")
    nodes=config["nodes"]
    done={frozenset(r["nodes"]) for r in report["pairs"]}
    size = len(nodes)
    pairs = sorted(combinations(range(size), 2), key=lambda ij: min(ij[1]-ij[0], size-ij[1]+ij[0]))
    selected = [(i, j) for i, j in pairs if min(j-i, size-j+i) in args.hops]
    for index, (i, j) in enumerate(selected, 1):
        a,b=nodes[i],nodes[j]
        if frozenset((a["alias"],b["alias"])) in done:
            continue
        if a.get("tcp_outbound_only"):
            a,b=b,a
        pair_timeout = 600 if args.mtu == 1500 and not args.control_only else 145
        r=pair(a,b,bundle,args.control_only,buffer_peers,pair_timeout)
        r["hops"]=min(j-i,len(nodes)-(j-i))
        report["pairs"].append(r)
        tmp=args.output.with_suffix(".pending")
        tmp.write_text(json.dumps(report,indent=2)+"\n")
        os.replace(tmp,args.output)
        print(f"{index:02}/{len(selected)} {r['nodes']} hops={r['hops']} RTT={r['control_rtt_ms']:.3f} ms",flush=True)
    c.read_fleet(plans,"verify")


if __name__=="__main__":
    if sys.argv[1:2]==["--worker"]:
        worker(int(sys.argv[2]),sys.argv[3],sys.argv[4] == "control", json.loads(sys.argv[5]))
    else:
        main()
