"""Slice one rank at a time on mini02, then relay it along verified TB4 edges."""

import argparse
import os
import sys
import json
from pathlib import Path
import re
from selectors import DefaultSelector, EVENT_READ
import shlex
import subprocess

PYTHON = os.environ.get("MINIMESH_QWEN4_PYTHON", sys.executable)


def command(node, runtime, *args):
    shell = f"cd {shlex.quote(str(runtime))} && exec {shlex.join([PYTHON, '-B', *map(str, args)])}"
    return ["ssh", "-oBatchMode=yes", "-oConnectTimeout=5", node, shell]


def ring_route(nodes, links, source, target):
    route = {}
    for left, right in links:
        route[left["node"], right["node"]] = (left, right)
        route[right["node"], left["node"]] = (right, left)
    size = len(nodes)
    start, end = nodes.index(source), nodes.index(target)
    direction = 1 if (end - start) % size <= (start - end) % size else -1
    distance = (direction * (end - start)) % size
    path = [nodes[(start + direction * i) % size] for i in range(distance + 1)]
    return [route[a, b] for a, b in zip(path, path[1:])]


def ip(link):
    return link["address"].split("/")[0]


def require_edge(edge):
    left, right = edge
    format_ip = re.fullmatch(r"172\.30\.\d{1,3}\.\d{1,3}", ip(right))
    if not format_ip:
        raise ValueError("unexpected TB4 peer address")
    iface = shlex.quote(left["interface"])
    remote = (f"ifconfig {iface} && route -n get {ip(right)} && "
              f"/usr/sbin/traceroute -n -F -q 1 -w 1 -m 1 {ip(right)} 9000")
    result = subprocess.run(["ssh", "-oBatchMode=yes", left["node"], remote], check=True,
                            capture_output=True, text=True, timeout=8)
    if ("mtu 9000" not in result.stdout or f"interface: {left['interface']}" not in result.stdout
            or not re.search(rf"^\s*1\s+{re.escape(ip(right))}\s", result.stdout, re.MULTILINE)):
        raise RuntimeError(f"TB4 edge preflight failed: {left['node']} -> {right['node']}")


def transfer(runtime, edges, stage, output, port, manifest, outbound_only=()):
    receivers = []
    module = "-m", "scripts.qwen4_q2_ship"
    try:
        for i in reversed(range(len(edges))):
            left, right = edges[i]
            flags = ("--port", port)
            if right["node"] in outbound_only:
                flags += ("--dial",)
            if i == len(edges) - 1:
                args = (*module, "receive", ip(right), ip(left), output, json.dumps(manifest),
                        "--reserve-gib", "22", *flags)
            else:
                next_left, next_right = edges[i + 1]
                if next_right["node"] not in outbound_only:
                    flags += ("--next-dial",)
                args = (*module, "relay", ip(right), ip(left), ip(next_left), ip(next_right), *flags)
            with DefaultSelector() as selector:
                handler = subprocess.Popen(command(right["node"], runtime, *args),
                                           stdout=subprocess.PIPE, text=True)
                receivers.append(handler)
                selector.register(handler.stdout, EVENT_READ)
                if not selector.select(timeout=15) or handler.stdout.readline().strip() != "listening":
                    raise RuntimeError(f"relay did not listen on {right['node']}")
        left, right = edges[0]
        flags = ("--port", port) if right["node"] in outbound_only else ("--port", port, "--dial")
        subprocess.run(command(left["node"], runtime, *module, "send", stage,
                               ip(left), ip(right), *flags), check=True)
        for receiver in receivers:
            if receiver.wait(timeout=180) != 0:
                raise RuntimeError("stage transfer or destination checksum failed")
    finally:
        for receiver in receivers:
            if receiver.poll() is None:
                receiver.terminate()
            receiver.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cluster", type=Path, required=True)
    parser.add_argument("--hf-lock", type=Path, required=True)
    parser.add_argument("--port", type=int, default=29480)
    parser.add_argument("--resume", action="store_true", help="reuse one checksum-verified staged rank")
    args = parser.parse_args()
    cluster = json.loads(args.cluster.read_text())
    nodes = [node["alias"] for node in cluster["nodes"]]
    source = nodes[1]
    lock = json.loads(args.hf_lock.read_text())
    outbound_only = {node["alias"] for node in cluster["nodes"] if node.get("tcp_outbound_only")}
    verify = ("from pathlib import Path; import json,sys; from scripts.qwen4_q2_oracle import verify_weights; "
              "verify_weights(Path(sys.argv[1]), json.load(sys.stdin))")
    subprocess.run(command(source, args.runtime, "-c", verify, args.source),
                   input=json.dumps(lock), text=True, check=True)
    for node in nodes:
        subprocess.run(command(node, args.runtime, "-c",
                               "from pathlib import Path; import sys; Path(sys.argv[1]).mkdir(parents=True, exist_ok=True)",
                               args.output), check=True)
    # All source files remain on mini02, and at most one external rank is staged.
    for rank, node in enumerate(nodes):
        dest = args.output / f"rank_{rank}"
        stage = dest if node == source else args.runtime / f"outgoing_rank_{rank}"
        exists = (
            args.resume and subprocess.check_output(command(
                source, args.runtime, "-c",
                "from pathlib import Path; import sys; print(int(Path(sys.argv[1]).is_dir()))",
                stage), text=True).strip() == "1"
        )
        if not exists:
            subprocess.run(command(source, args.runtime, "-m", "scripts.slice_qwen4_pipeline",
                                   args.source, stage, "--rank", rank), check=True)
        verify_stage = (
            "from pathlib import Path; import sys,json; from scripts.qwen4_q2_ship import verify_stage; "
            "p=Path(sys.argv[1]); manifest=verify_stage(p); "
            "assert json.loads((p/'pp_stage.json').read_text())['rank']==int(sys.argv[2]); "
            "print(json.dumps(manifest))"
        )
        raw = subprocess.check_output(command(source, args.runtime, "-c", verify_stage, stage, rank), text=True)
        manifest = json.loads(raw)
        edges = ring_route(nodes, cluster["links"], source, node)
        if edges:
            for edge in edges:
                require_edge(edge)
            transfer(args.runtime, edges, stage, dest, args.port, manifest, outbound_only)
            remote = subprocess.check_output(command(node, args.runtime, "-c", verify_stage, dest, rank), text=True)
            if json.loads(remote) != manifest:
                raise RuntimeError(f"destination checksum differs on {node}")
            subprocess.run(command(source, args.runtime, "-c",
                                   "from pathlib import Path; import shutil,sys; shutil.rmtree(Path(sys.argv[1]))",
                                   stage), check=True)
        print(json.dumps(dict(rank=rank, node=node, output=str(dest), manifest=manifest,
                              edges=[[a["node"], b["node"]] for a,b in edges])), flush=True)


if __name__ == "__main__":
    main()
