"""Stream one verified stage at a time through mini01 without a local weight copy."""
import os
import sys
from pathlib import Path
import argparse
from hashlib import sha256
import json
from pathlib import PurePosixPath
import shlex
import subprocess

MODELS = PurePosixPath(os.environ.get("MINIMESH_MODELS_DIR", str(Path.home() / "models")))
PYTHON = os.environ.get("MINIMESH_PYTHON", sys.executable)
SSH = ["ssh", "-T", "-o", "BatchMode=yes"]
RECEIVER = """
from hashlib import file_digest, sha256
import json, pathlib, shutil, sys
phase, directory, temporary, expected, reserve, size = sys.argv[1:]
target, pending = pathlib.Path(directory), pathlib.Path(temporary)
if target.exists():
    root = target
elif phase == "prepare":
    if shutil.disk_usage(target.parent).free < int(size) + int(reserve):
        raise OSError("disk reserve would be crossed")
    pending.mkdir(exist_ok=True)
    print("transfer")
    sys.exit()
else:
    root = pending
receipt = (root/"SHA256.json").read_bytes()
if sha256(receipt).hexdigest() != expected:
    raise ValueError("receiver manifest differs from staging host")
files = json.loads(receipt)
if {p.name for p in root.iterdir()} != set(files) | {"SHA256.json"}:
    raise ValueError("stage file inventory mismatch")
for name, info in files.items():
    with (root/name).open("rb") as f:
        if (root/name).stat().st_size != info["size"] or file_digest(f, "sha256").hexdigest() != info["sha256"]:
            raise ValueError("stage checksum mismatch: " + name)
if root == pending:
    pending.rename(target)
print("verified")
"""


def remote(host, args):
    return [*SSH, host, shlex.join(list(map(str, args)))]


def deploy(kind, rank):
    host = f"mini{rank+1:02}"
    name = "moe_q4_" + kind
    source = MODELS / (name + "_stages") / f"rank_{rank}"
    target = MODELS / name
    subprocess.run(remote(host, ["df", "-h", MODELS]), check=True)
    receipt = subprocess.check_output(remote("mini04", ["cat", source/"SHA256.json"]))
    digest = sha256(receipt).hexdigest()
    size = len(receipt) + sum(f["size"] for f in json.loads(receipt).values())
    pending = str(target) + ".incoming-" + digest[:12]
    reserve = 10 * 2**30
    if host == "mini06":
        reserve = (19 * 2**29 if kind == "pp6" else 12 * 2**30)

    def receiver(phase):
        return subprocess.check_output(remote(host, [PYTHON, "-B", "-c", RECEIVER, phase, target,
                                                      pending, digest, reserve, size]), text=True).strip()

    if receiver("prepare") == "transfer":
        if host == "mini04":
            subprocess.run(remote(host, ["cp", "-R", str(source) + "/.", pending]), check=True)
        else:
            with subprocess.Popen(remote("mini04", ["tar", "-C", source, "-cf", "-", "."]),
                                  stdout=subprocess.PIPE) as send:
                subprocess.run(remote(host, ["tar", "-C", pending, "-xf", "-"]), stdin=send.stdout, check=True)
                send.stdout.close()
                if send.wait():
                    raise RuntimeError("source transfer failed")
        receiver("publish")
    print(host, kind, size, digest, "verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("pp6", "pp7", "ep7_shadow"))
    parser.add_argument("--rank", type=int, choices=range(7), action="append")
    args = parser.parse_args()
    for r in args.rank or range(7):
        deploy(args.kind, r)
