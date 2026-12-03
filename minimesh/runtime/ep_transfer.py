"""Staging receiver for rsync. This module can also run standalone over SSH."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys


def verify_rank(directory, manifest):
    saved = json.loads((directory / "ep_shard_manifest.json").read_text())
    if saved != manifest:
        raise ValueError(f"different rank manifest at {directory}")
    if set(p.name for p in directory.iterdir()) != set(manifest["files"]) | {"ep_shard_manifest.json"}:
        raise ValueError(f"unexpected or missing files in {directory}")
    for name, expected in manifest["files"].items():
        if Path(name).name != name:
            raise ValueError("rank payload names must be relative filenames")
        with (directory / name).open("rb") as f:
            if (
                os.fstat(f.fileno()).st_size != expected["size"]
                or hashlib.file_digest(f, "sha256").hexdigest() != expected["sha256"]
            ):
                raise ValueError(f"rank checksum mismatch: {name}")


def receive(pending, final, manifest, phase):
    if final.exists():
        verify_rank(final, manifest)
        return "verified"
    if phase == "prepare":
        pending.mkdir(exist_ok=True)
        missing = 0
        for name, info in manifest["files"].items():
            file = pending / name
            missing += max(0, info["size"] - (file.stat().st_size if file.is_file() else 0))
        if shutil.disk_usage(pending).free < missing + len(json.dumps(manifest, indent=2)) + 1:
            raise OSError("insufficient space for rank shard")
        return "transfer"
    if phase != "publish":
        raise ValueError("expected prepare or publish")
    verify_rank(pending, manifest)
    pending.rename(final)
    return "verified"


if __name__ == "__main__":
    print(receive(Path(sys.argv[1]), Path(sys.argv[2]), json.load(sys.stdin), sys.argv[3]))
