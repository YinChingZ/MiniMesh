"""Resume the pinned Repo B checkpoint one file at a time over TB4 Cable 1."""

import argparse
import os
import getpass
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
from time import sleep

REPO = "mlx-community/Qwen4-35B-A3B-oQ4e-mtp"
RESERVE = 25 * 2**30
MODELS = Path(os.environ.get("MINIMESH_MODELS_DIR", Path.home() / "models")).expanduser()
CTRL_HOST = os.environ.get("MINIMESH_CTRL_SUBNET_PREFIX", "192.0.2.10") + "2"
PEER = os.environ.get("MINIMESH_TB_PEER", "172.30.1.2")
USER = os.environ.get("MINIMESH_SSH_USER", getpass.getuser())
SSH = ["ssh", "-oBatchMode=yes", "-oConnectTimeout=8", f"-oHostKeyAlias={CTRL_HOST}", f"{USER}@{PEER}"]


def checksum_test(file, size, lfs, oid):
    if lfs:
        hash_command = f"shasum -a 256 {file}"
    else:
        hash_command = f"(printf 'blob %s\\0' {size}; cat {file}) | shasum -a 1"
    return (f'test -f {file} && test "$(stat -f %z {file})" = {size} && '
            f'test "$({hash_command} | cut -d\' \' -f1)" = {oid}')


def download(url, path, size, connection_options):
    for attempt in range(4):
        have = path.stat().st_size if path.exists() else 0
        if have == size:
            return
        if shutil.disk_usage(path.parent).free - (size - have) < RESERVE:
            raise RuntimeError("download would breach the 25 GiB mini01 reserve")
        argv = ["curl", "-fLsS", "--speed-limit", "65536", "--speed-time", "60", "--connect-timeout", "12",
                "--max-filesize", str(size + 1048576)]
        argv.extend(connection_options)
        if have:
            argv.extend(["--continue-at", "-"])
        with subprocess.Popen([*argv, url, "--output", str(path)]) as curl:
            while curl.poll() is None:
                if shutil.disk_usage(path.parent).free < RESERVE:
                    curl.terminate()
                    curl.wait(timeout=5)
                    raise RuntimeError("mini01 crossed the 25 GiB download floor")
                sleep(1)
            if curl.returncode == 0 and path.stat().st_size == size:
                return
        print(json.dumps(dict(file=path.name, attempt=attempt+1, status="partial_retry",
                              saved_bytes=path.stat().st_size if path.exists() else 0)), flush=True)
    raise RuntimeError(f"could not download {path.name} after four attempts")


def run(lock, scratch, destination, connection_options=()):
    revision = lock["revision"]
    if lock["repo"] != REPO or re.fullmatch(r"[a-f0-9]{40}", revision) is None:
        raise ValueError("expected a pinned Repo B revision")
    if (destination.parent != MODELS or not destination.is_absolute() or ".." in destination.parts
            or not re.fullmatch(r"/[A-Za-z0-9_./-]+", str(destination))
            or not re.fullmatch(r"qwen4-35b-repo-b-[a-f0-9]{8}", destination.name)):
        raise ValueError("expected the isolated Repo B directory on mini02")
    scratch.mkdir(parents=True, exist_ok=True)

    def remote(shell, **kwargs):
        return subprocess.run([*SSH, "export LC_ALL=C; " + shell], **kwargs)

    remote(f"mkdir -p {destination}", check=True)
    for row in sorted(lock["files"], key=lambda entry: entry["size"]):
        name, size = row["path"], int(row["size"])
        if re.fullmatch(r"[A-Za-z0-9._-]+", name) is None or name in (".", ".."):
            raise ValueError(f"unexpected repository path {name}")
        lfs = row.get("lfs")
        oid = lfs["oid"] if lfs else row["oid"]
        if re.fullmatch(r"[0-9a-f]{64}" if lfs else r"[0-9a-f]{40}", oid) is None:
            raise ValueError(f"invalid checksum for {name}")
        final = destination / name
        if remote(checksum_test(final, size, lfs, oid)).returncode == 0:
            print(json.dumps(dict(file=name, bytes=size, expected=oid, status="verified_existing")), flush=True)
            continue
        path = scratch / name
        download(f"https://huggingface.co/{REPO}/resolve/{revision}/{name}", path, size, connection_options)
        digest = hashlib.sha256() if lfs else hashlib.sha1(f"blob {size}\0".encode())
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(8 * 2**20), b""):
                digest.update(block)
        if digest.hexdigest() != oid:
            raise ValueError(f"{name} downloaded with an unexpected checksum")
        working = final.with_name(final.name + ".q2-part")
        check = checksum_test(working, size, lfs, oid)
        with path.open("rb") as handle:
            remote(f"cat > {working} && {check} && mv {working} {final}", stdin=handle, check=True)
        available = shutil.disk_usage(scratch).free
        path.unlink()
        print(json.dumps(dict(file=name, bytes=size, expected=oid, status="transferred_verified",
                              mini01_available_before_cleanup_bytes=available)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf-lock", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--direct-interface", help="Bind the public HTTPS download to this interface")
    parser.add_argument("--resolve", action="append", default=[], help="Pin a curl HOST:PORT:ADDRESS entry")
    args = parser.parse_args()
    if args.resolve and not args.direct_interface:
        parser.error("--resolve requires --direct-interface")
    connection_options = []
    if args.direct_interface:
        connection_options.extend(("--noproxy", "*", "--interface", args.direct_interface))
        for entry in args.resolve:
            connection_options.extend(("--resolve", entry))
    run(json.loads(args.hf_lock.read_text()), args.scratch, args.destination, connection_options)


if __name__ == "__main__":
    main()
