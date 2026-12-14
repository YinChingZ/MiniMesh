"""Build the Q5 resident PLE stages from Repo B and the verified local S2 store."""

import argparse
import fcntl
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil

from scripts.slice_moe_pipeline import checksums
from scripts.slice_qwen4_pipeline import PLE, plan_stages, slice_rank
from minimesh.engine.safetensors_shard import physical_tensor_manifest


DEPTHS = (1, 3, 8, 8, 7, 8, 5)
SPLIT = 64
PARTS = 128
LEFT_HEADS = 9
RESERVE = 18 * 2**30


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def require_space(path, additional=0):
    available = shutil.disk_usage(path).free
    if available - additional < RESERVE:
        raise RuntimeError(f"{path} would fall below the Q5 disk reserve")


def plan(source, depths=DEPTHS):
    ranges, stages = plan_stages(source, depths)
    first, second = stages[:2]
    ple = second["ple"]
    second["ple"] = [
        row for row in ple if int(row["name"].split(PLE)[1].split(".")[0]) >= SPLIT
    ]
    if (len(ple) != PARTS * 3 or len(second["ple"]) != SPLIT * 3
            or len({row["shape"][0] for row in ple}) != 1):
        raise ValueError("unexpected Qwen4 Pipe2 tensor layout")
    # The Q5 text benchmark uses only the input embedding and transformer.
    first.pop("vision", None)
    stages[-1].pop("mtp", None)
    return ranges, stages


def build(source, destination, rank):
    ranges, stages = plan(source)
    parts = stages[rank]
    require_space(destination.parent, sum(row["nbytes"] for rows in parts.values() for row in rows)
                  + 10 * 2**20)
    slice_rank(source, destination, rank, ranges, parts)
    descriptor = destination / "pp_stage.json"
    data = json.loads(descriptor.read_text())
    data["pipe2"] = {"left_heads": LEFT_HEADS}
    if rank < 2:
        data["pipe2"]["shards"] = [0, SPLIT]
    if rank == 1:
        manifest_path = destination / "ple-store.json"
        manifest = json.loads(manifest_path.read_text())
        # The stock manifest rebases the packed subset to row zero.
        start = manifest["row_count"]
        if len(manifest["shards"]) != SPLIT:
            raise ValueError("unexpected Qwen4 Pipe2 tail shard count")
        for shard in manifest["shards"]:
            shard["row_start"] += start
        manifest["row_count"] += start
        write_json(manifest_path, manifest)
        data["files"].pop("ple")
    write_json(descriptor, data)
    checksums(destination)


def link_ingress(destination, frozen):
    require_space(destination)
    descriptor = json.loads((destination / "pp_stage.json").read_text())
    if descriptor["rank"] != 0 or not descriptor.get("pipe2"):
        raise ValueError("expected the Q5 rank-zero stage")
    from scripts.qwen4_q2_ship import verify_stage

    verify_stage(frozen)
    os.link(frozen / "ple.safetensors", destination / "ple.safetensors")
    shutil.copyfile(frozen / "ple-store.json", destination / "ple-store.json")
    checksums(destination)
    reuse_ingress_weights(destination, frozen)


def reuse_ingress_weights(destination, frozen):
    name = "active.safetensors"
    active = destination / name
    original = frozen / name
    manifest_path = destination / "SHA256.json"
    manifest = json.loads(manifest_path.read_text())
    frozen_info = json.loads((frozen / "SHA256.json").read_text())[name]
    current = {row["name"]: row for row in physical_tensor_manifest(destination)
               if row["filename"] == name}
    stock = {row["name"]: row for row in physical_tensor_manifest(frozen)
             if row["filename"] == name}
    with active.open("rb") as a, original.open("rb") as b:
        for stream in (a, b):
            fcntl.fcntl(stream, fcntl.F_NOCACHE, 1)
        if file_digest(b, "sha256").hexdigest() != frozen_info["sha256"]:
            raise ValueError("frozen ingress differs from its checksum")
        for key, row in current.items():
            other = stock[key]
            for field in ("shape", "dtype", "nbytes"):
                if row[field] != other[field]:
                    raise ValueError(f"frozen ingress has a different tensor: {key}")
            a.seek(row["offset"])
            b.seek(other["offset"])
            for start in range(0, row["nbytes"], 2**20):
                size = min(2**20, row["nbytes"] - start)
                if a.read(size) != b.read(size):
                    raise ValueError(f"frozen ingress has different tensor values: {key}")
    descriptor_path = destination / "pp_stage.json"
    descriptor = json.loads(descriptor_path.read_text())
    if descriptor["rank"] != 0:
        raise ValueError("only the ingress stage can reuse its S2 active file")
    descriptor["pipe2"]["shared_active"] = True
    write_json(descriptor_path, descriptor)
    new_link = destination / ".active.link"
    os.link(original, new_link)
    new_link.replace(active)
    manifest[name] = frozen_info
    with descriptor_path.open("rb") as stream:
        manifest[descriptor_path.name] = {
            "size": descriptor_path.stat().st_size, "sha256": file_digest(stream, "sha256").hexdigest(),
        }
    write_json(manifest_path, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--rank", type=int, choices=range(len(DEPTHS)))
    parser.add_argument("--budget", action="store_true")
    parser.add_argument("--reuse-active", action="store_true")
    args = parser.parse_args()
    if args.budget:
        for depths in ((1, 3, 8, 8, 7, 7, 6), DEPTHS):
            ranges, stages = plan(args.source, depths)
            print(json.dumps({"depths": depths, "ranges": ranges,
                              "bytes_to_copy_by_rank": [
                                  sum(row["nbytes"] for rows in parts.values() for row in rows)
                                  for parts in stages]}))
    elif args.reuse_active:
        reuse_ingress_weights(args.destination, args.source)
    elif args.rank is None:
        link_ingress(args.destination, args.source)
    else:
        build(args.source, args.destination, args.rank)


if __name__ == "__main__":
    main()
