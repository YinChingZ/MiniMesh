"""Record read-only fleet and Thunderbolt preflight for a physical Gate 11 run."""
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import shlex
import subprocess

from gate11_run import NODES, ROOT, SSH, WORK, read, save

PRIOR = "a1ca8e63976497c6376786eb6091252aa715713b"


def main():
    cfg = read(ROOT / "configs/cluster_tb7.json")

    def node(name):
        ports = [p for link in cfg["links"] for p in link if p["node"] == name]
        disk_path = shlex.quote(os.environ["MINIMESH_DISK_CHECK_PATH"]) if os.environ.get("MINIMESH_DISK_CHECK_PATH") else "$HOME"
        run = f"hostname; /usr/sbin/sysctl -n iogpu.wired_limit_mb; /bin/df -k {disk_path} | tail -1; "
        run += f"git -C {shlex.quote(str(ROOT))} rev-parse HEAD v1.1-paper-freeze^{{}}; "
        run += " ; ".join(f"/sbin/ifconfig {shlex.quote(p['interface'])}" for p in ports)
        text = subprocess.check_output(SSH + [name, run], timeout=12, text=True)
        host, limit, disk, head, tag, _ = text.split("\n", 5)
        assert float(limit) == 12800 and head == tag == PRIOR
        interfaces = {}
        for port in ports:
            d = port["interface"]
            query = subprocess.check_output(SSH+[name, f"/sbin/ifconfig {shlex.quote(d)}"], timeout=8, text=True)
            assert "mtu 9000" in query and "status: active" in query and port["address"].split("/")[0] in query
            interfaces[d] = {"active": True, "mtu": 9000, "address": port["address"]}
        return dict(host=host, wired_limit_mb=int(limit), free_bytes=int(disk.split()[3])*1024,
                    head=head, prior_tag_commit=tag, tb4=interfaces)
    with ThreadPoolExecutor() as pool:
        inventory = dict(zip(NODES, pool.map(node,NODES), strict=True))
    assert inventory["mini06"]["free_bytes"] >= 10*1024**3
    assert sum(len(x["tb4"]) for x in inventory.values()) == 14
    traces = read(WORK / "gate11_tb49.json")
    assert traces["mtu"] == 9000 and traces["df"] and sum(len(x) for x in traces["traces"].values()) == 49
    save(WORK / "gate11_preflight.json",
         dict(inventory_checkpoint=datetime.now().astimezone().isoformat(),
              start_mesh_preflight=traces, inventory=inventory,
              start_disk_free_bytes=14109308*1024, guard_floor_bytes=10*1024**3))


if __name__ == "__main__":
    main()
