"""Apply the measured C7 in fleet-wide phases. Only the operator invokes mutations."""
import getpass
import os
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import ipaddress
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

if __package__:
    from .ring_node import require, route, run
else:
    from ring_node import require, route, run

HERE = Path(__file__).resolve().parent
CONFIG = HERE.parents[1] / "configs" / "cluster_tb7.json"
WORKER = (HERE / "ring_node.py").read_text()
CTRL_PREFIX = os.environ.get("MINIMESH_CTRL_SUBNET_PREFIX", "192.0.2.10")
SOURCE = os.environ.get("MINIMESH_CTRL_SOURCE_IP", f"{CTRL_PREFIX}1")
SSH_USER = os.environ.get("MINIMESH_SSH_USER", getpass.getuser())
PYTHON = os.environ.get("MINIMESH_PYTHON", sys.executable)


def make_plans(config):
    nodes = config["nodes"]
    size = len(nodes)
    require(size == 7 and len(config["links"]) == size, "Gate 8A requires the measured C7")
    plans = {}
    for i, node in enumerate(nodes, 1):
        name = f"mini{i:02}"
        require((node["alias"], node["ssh_host"], node["data_host"]) ==
                (name, f"{CTRL_PREFIX}{i}", f"172.30.0.{i}"), "unexpected node addresses")
        plans[name] = dict(name=name, ssh=node["ssh_host"], source_ip=SOURCE, host=node["data_host"], ports=[], routes=[])
    for i, (a, b) in enumerate(config["links"]):
        for end, peer, j, suffix in [(a, b, i, 1), (b, a, (i+1) % size, 2)]:
            addr = ipaddress.ip_interface(end["address"])
            require(end["node"] == nodes[j]["alias"] and str(addr) == f"172.30.{i+1}.{suffix}/30", "bad ring edge")
            plans[end["node"]]["ports"].append(dict(dev=end["interface"], ip=str(addr.ip), peer=peer["node"],
                peer_dev=peer["interface"], via=str(ipaddress.ip_interface(peer["address"]).ip)))
    for i, p in enumerate(plans.values()):
        for j, node in enumerate(nodes):
            if i == j:
                continue
            clockwise = (j-i) % size
            step = 1 if clockwise < size-clockwise else -1
            neighbor = nodes[(i+step) % size]["alias"]
            edge = next(e for e in p["ports"] if e["peer"] == neighbor)
            p["routes"].append(dict(dst=node["data_host"], via=edge["via"], dev=edge["dev"]))
    return plans


def remote(p, mode, *, privileged=False):
    ip = p["ssh"]
    expected = "lo0" if ip == SOURCE else "en0"
    require(route(ip)["interface"] == expected, f"management route changed for {ip}")
    arguments = [PYTHON, "-I", "-B", "-S", "-c", WORKER, mode, json.dumps(p, separators=(",", ":"))]
    if privileged:
        arguments[:0] = ["/usr/bin/sudo", "/usr/bin/lockf", "-t", "0", "/var/run/minimesh-gate8a.lock"]
    ssh = ["/usr/bin/ssh", "-F", "/dev/null", "-b", SOURCE, "-o", "BatchMode=yes", "-o", "ConnectTimeout=6",
           "-o", "StrictHostKeyChecking=yes", "-o", "ForwardAgent=no", "-o", "ClearAllForwardings=yes",
           "-tt" if privileged else "-T", f"{SSH_USER}@{ip}", shlex.join(arguments)]
    # Interactive sudo must inherit the operator's terminal, including its stdin.
    if privileged:
        print(f"{p['name']}  {mode}", flush=True)
    result = subprocess.run(ssh, text=True, stdout=None if privileged else subprocess.PIPE)
    require(result.returncode == 0, f"{p['name']} {mode} failed; correct the reported issue and rerun")
    return result.stdout


def read_fleet(plans, mode):
    with ThreadPoolExecutor(max_workers=len(plans)) as pool:
        return dict(zip(plans, pool.map(lambda p: remote(p, mode), plans.values())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mtu", choices=("1500", "9000", "jumbo"), default="1500",
                        help="jumbo selects the common supported MTU up to 9000")
    parser.add_argument("--preflight", action="store_true", help="inspect only; no privileged commands")
    parser.add_argument("--mtu-only", action="store_true", help="change only the MTU of an existing verified ring")
    args = parser.parse_args()
    require(run("/bin/hostname", "-s") == "mini01" and run("/usr/sbin/ipconfig", "getifaddr", "en0") == SOURCE,
            "run on mini01 with its management interface active")
    plans = make_plans(json.loads(CONFIG.read_text()))
    subprocess.run([str(HERE / "step1_prep_nodes.sh"), "--check"], check=True)
    audits = {n: json.loads(s) for n, s in read_fleet(plans, "audit").items()}
    ranges = [r for a in audits.values() for r in a["ranges"]]
    low, high = max(r[0] for r in ranges), min(r[1] for r in ranges)
    target = min(high, 9000) if args.mtu == "jumbo" else int(args.mtu)
    require(low <= target <= high and (args.mtu != "jumbo" or target > 1500), f"common MTU range {low}-{high}")
    for name, p in plans.items():
        p.update(mtu=target, default=audits[name]["default"])
        for e in p["ports"]:
            local = audits[name]["links"][e["dev"]]
            other = audits[e["peer"]]["links"][e["peer_dev"]]
            require(local == other[::-1], f"{name} {e['dev']} is not connected to {e['peer']} {e['peer_dev']}")
    print(f"PREFLIGHT OK   7 cables, 14 endpoints, MTU {target} (common range {low}-{high})", flush=True)
    if args.preflight:
        return
    require(sys.stdin.isatty(), "apply requires the operator's local terminal")
    if args.mtu_only:
        for p in plans.values():
            remote(p, "mtu", privileged=True)
        read_fleet(plans, "verify")
        print(f"MTU OK 7/7   ACTIVE 14/14   ROUTES 42/42   MTU {target}")
        return
    for p in plans.values():
        remote(p, "links", privileged=True)
    time.sleep(5)  # Both endpoints of every cable are now configured and administratively up.
    for name, needs in read_fleet(plans, "needs_wake").items():
        if json.loads(needs):
            remote(plans[name], "wake", privileged=True)
    read_fleet(plans, "active")
    print(f"LINKS ACTIVE 14/14   MTU {target}", flush=True)
    for p in plans.values():
        remote(p, "routes", privileged=True)
    read_fleet(plans, "verify")
    subprocess.run([str(HERE / "step1_prep_nodes.sh"), "--check"], check=True)
    print(f"RING CONFIG OK 7/7   ACTIVE 14/14   ROUTES 42/42   MTU {target}")


if __name__ == "__main__":
    try:
        with open(__file__, "rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            main()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit(f"STOP: {exc}")
