"""Relay a verified Qwen4 stage over individual Thunderbolt ring edges."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from shutil import copyfileobj, disk_usage
import socket
import tarfile
from time import monotonic, sleep
from tempfile import TemporaryDirectory


def verify_stage(directory):
    manifest = json.loads((directory / "SHA256.json").read_text())
    if set(manifest).union({"SHA256.json"}) != {p.name for p in directory.iterdir()}:
        raise ValueError("stage files differ from the manifest")
    for name, descriptor in manifest.items():
        file = directory / name
        if not file.is_file() or file.stat().st_size != descriptor["size"]:
            raise ValueError(f"wrong stage file size: {name}")
        with file.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != descriptor["sha256"]:
                raise ValueError(f"wrong stage checksum: {name}")
    return manifest


def address(value):
    host, port = value.split(":")
    return host, int(port)


def edge_socket(endpoint, peer, port, dial, *, ready=False):
    if ready:
        print("listening", flush=True)
    if dial:
        deadline = monotonic() + 120
        while True:
            try:
                stream = socket.create_connection((peer, port), timeout=3, source_address=(endpoint, 0))
                stream.settimeout(120)
                return stream
            except (ConnectionRefusedError, TimeoutError):
                if monotonic() >= deadline:
                    raise
                sleep(0.05)
    with socket.create_server((endpoint, port)) as server:
        server.settimeout(120)
        stream, address = server.accept()
    if address[0] != peer:
        stream.close()
        raise ValueError("stage stream arrived from an unexpected Thunderbolt peer")
    stream.settimeout(120)
    return stream


def send(directory, local, peer, port, dial):
    verify_stage(directory)
    with edge_socket(local, peer, port, dial) as sock, sock.makefile("wb") as stream:
        with tarfile.open(fileobj=stream, mode="w|", bufsize=2**20) as archive:
            for file in sorted(directory.iterdir()):
                archive.add(file, arcname=file.name, recursive=False)


def receive(incoming, *, outgoing=None, output=None, manifest=None, reserve_gib=None):
    with edge_socket(*incoming, ready=True) as inbound, inbound.makefile("rb") as stream:
        if outgoing is not None:
            with edge_socket(*outgoing) as outbound, outbound.makefile("wb") as relay:
                copyfileobj(stream, relay, length=2**20)
        else:
            extract_stage(stream, output, manifest, reserve_gib)


def extract_stage(stream, output, manifest, reserve_gib):
    expected = {**manifest, "SHA256.json": {"size": None}}
    if disk_usage(output.parent).free - sum(item["size"] for item in manifest.values()) < reserve_gib * 2**30:
        raise RuntimeError("stage would breach the destination disk reserve")
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "stage"
        stage.mkdir()
        with tarfile.open(fileobj=stream, mode="r|", bufsize=2**20) as archive:
            for member in archive:
                name = member.name
                descriptor = expected.pop(name, None)
                if descriptor is None or not member.isfile() or Path(name).name != name:
                    raise ValueError("unexpected stage archive member")
                limit = descriptor["size"]
                if (limit is None and member.size > 1024**2) or (limit is not None and member.size != limit):
                    raise ValueError(f"unexpected stage archive member size: {name}")
                file = stage / name
                with archive.extractfile(member) as source, file.open("xb") as target:
                    copyfileobj(source, target, length=2**20)
                file.chmod(member.mode & 0o644)
        if expected or verify_stage(stage) != manifest:
            raise ValueError("stage archive differs from the source manifest")
        if disk_usage(output.parent).free < reserve_gib * 2**30:
            raise RuntimeError("stage transfer breached destination disk reserve")
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="role", required=True)
    source = sub.add_parser("send")
    source.add_argument("directory", type=Path)
    source.add_argument("local")
    source.add_argument("peer")
    relay = sub.add_parser("relay")
    relay.add_argument("local")
    relay.add_argument("peer")
    relay.add_argument("next_local")
    relay.add_argument("next_peer")
    relay.add_argument("--next-dial", action="store_true")
    sink = sub.add_parser("receive")
    sink.add_argument("local")
    sink.add_argument("peer")
    sink.add_argument("output", type=Path)
    sink.add_argument("manifest", type=json.loads)
    sink.add_argument("--reserve-gib", required=True, type=int)
    for command in (source, relay, sink):
        command.add_argument("--port", type=int, required=True)
        command.add_argument("--dial", action="store_true")
    args = parser.parse_args()
    incoming = (args.local, args.peer, args.port, args.dial)
    if args.role == "send":
        send(args.directory, *incoming)
    elif args.role == "relay":
        receive(incoming, outgoing=(args.next_local, args.next_peer, args.port, args.next_dial))
    else:
        receive(incoming, output=args.output, manifest=args.manifest, reserve_gib=args.reserve_gib)


if __name__ == "__main__":
    main()
