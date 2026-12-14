"""Build a separate Pipe2 tail directory using the verified local MTP payload."""

import argparse
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.qwen4_q5_shards import require_space, write_json


def link_tail(pipe2, frozen, output):
    require_space(output.parent, additional=2**20)
    descriptor_name = "pp_stage.json"
    descriptor = json.loads((pipe2 / descriptor_name).read_text())
    reference = json.loads((frozen / descriptor_name).read_text())
    rank = descriptor["rank"]
    if not descriptor.get("pipe2") or rank != len(descriptor["layer_ranges"]) - 1:
        raise ValueError("expected a Pipe2 tail")
    if reference["rank"] != rank or reference["layer_ranges"][-1][-1] != descriptor["layer_ranges"][-1][-1]:
        raise ValueError("MTP source does not match the Pipe2 tail")
    name = reference["files"]["mtp"]
    source = frozen / name
    manifest = json.loads((pipe2 / "SHA256.json").read_text())
    expected = json.loads((frozen / "SHA256.json").read_text())[name]
    if source.stat().st_mode & 0o222 or source.stat().st_size != expected["size"]:
        raise ValueError("expected the original read-only MTP payload")
    with source.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected["sha256"]:
            raise ValueError("MTP source checksum differs")
    if name in manifest or output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as scratch:
        stage = Path(scratch) / "stage"
        stage.mkdir()
        for filename in manifest:
            if filename != descriptor_name:
                os.link(pipe2 / filename, stage / filename)
        os.link(source, stage / name)
        descriptor["files"]["mtp"] = name
        write_json(stage / descriptor_name, descriptor)
        payload = (stage / descriptor_name).read_bytes()
        manifest[descriptor_name] = {"size": len(payload), "sha256": sha256(payload).hexdigest()}
        manifest[name] = expected
        write_json(stage / "SHA256.json", manifest)
        stage.rename(output)
    if not os.path.samefile(source, output / name):
        raise RuntimeError("MTP payload was not hard linked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pipe2", "frozen", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    link_tail(args.pipe2, args.frozen, args.output)
