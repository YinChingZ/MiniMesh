"""Stream Qwen3.5-MoE text checkpoints into rank-local packed expert shards."""
import os
import sys

import argparse
from collections import Counter
from contextlib import ExitStack
import json
from hashlib import file_digest, sha256
from pathlib import Path
import re
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory
import shlex

from minimesh.runtime import ep_transfer
from minimesh.engine.ep_shard import placement_from_config, rank_manifest
from minimesh.engine.safetensors_shard import physical_tensor_manifest, _TYPES, _expert_runs

STACK = re.compile(
    r"language_model\.model\.layers\.(\d+)\.mlp\.switch_mlp\.(gate|up|down)_proj\.(weight|scales|biases)$"
)
DTYPES = {name: raw for raw, (name, _) in _TYPES.items()}
BLOCK = 4 * 1024**2


def copy_extent(source, out, start, length):
    source.seek(start)
    while length:
        part = source.read(min(BLOCK, length))
        if not part:
            raise EOFError("incomplete source tensor")
        out.write(part)
        length -= len(part)


def slice_checkpoint(source, dest, world, plan=None):
    source, dest = Path(source), Path(dest)
    if dest.exists():
        raise FileExistsError(dest)
    cfg = json.loads((source / "config.json").read_text())
    if cfg["model_type"] != "qwen3_5_moe":
        raise ValueError("expected qwen3_5_moe")
    tc = cfg["text_config"]
    count = tc["num_experts"]
    placement = placement_from_config(world, count, plan)
    rows = physical_tensor_manifest(source)
    index = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    if len(index) != len(rows) or index != {r["name"]: r["filename"] for r in rows}:
        raise ValueError("tensor index disagrees with physical shard headers")
    text = [r for r in rows if r["name"].startswith("language_model.")]
    groups = Counter()
    for row in text:
        name, shape = row["name"], row["shape"]
        match = STACK.fullmatch(name)
        if match:
            layer, proj, field = match.groups()
            h, mid = tc["hidden_size"], tc["moe_intermediate_size"]
            out, inp = (h, mid) if proj == "down" else (mid, h)
            q = cfg["quantization"]
            q = q.get(name.rsplit(".", 1)[0], q)
            if q["bits"] != 4 or q["group_size"] != 64:
                raise ValueError(f"expected 4-bit, group size 64 for {name}")
            packed = field == "weight"
            if shape != (count, out, inp // (8 if packed else 64)) or row["dtype"] != (
                "uint32" if packed else "bfloat16"
            ):
                raise ValueError(f"invalid packed expert geometry for {name}")
            groups[int(layer)] += 1
        elif ".switch_mlp." in name or ".experts." in name:
            raise ValueError(f"unsupported routed tensor {name}")
    if groups != {i: 9 for i in range(tc["num_hidden_layers"])}:
        raise ValueError("each layer needs nine packed expert tensors")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".ep-slice-") as tmp, ExitStack() as stack:
        staging = Path(tmp) / "shards"
        files = {f: stack.enter_context((source / f).open("rb")) for f in set(index.values())}
        receipts = []
        for rank in range(world):
            directory = staging / f"rank_{rank}"
            directory.mkdir(parents=True)
            ids = placement.experts_for_rank(rank)
            head, extents = {}, []
            offset = 0
            for r in text:
                name, shape = r["name"], list(r["shape"])
                source_file, start, length = files[r["filename"]], r["offset"], r["nbytes"]
                if STACK.fullmatch(name):
                    stride = length // count
                    extents.extend(
                        (source_file, start + a * stride, (b - a) * stride) for a, b in _expert_runs(ids)
                    )
                    shape[0], length = len(ids), len(ids) * stride
                else:
                    extents.append((source_file, start, length))
                head[name] = dict(
                    dtype=DTYPES[r["dtype"]], shape=shape, data_offsets=[offset, offset + length]
                )
                offset += length
            encoded = json.dumps(head, separators=(",", ":")).encode()
            encoded += b" " * (-len(encoded) % 8)
            with (directory / "model.safetensors").open("xb") as out:
                out.write(struct.pack("<Q", len(encoded)))
                out.write(encoded)
                for f, start, length in extents:
                    copy_extent(f, out, start, length)
            (directory / "model.safetensors.index.json").write_text(
                json.dumps(
                    dict(metadata={"total_size": offset}, weight_map={n: "model.safetensors" for n in head})
                )
            )
            for name in (
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.jinja",
                "generation_config.json",
                "merges.txt",
                "vocab.json",
            ):
                if (source / name).is_file():
                    shutil.copyfile(source / name, directory / name)
            digests = {}
            for file in sorted(directory.iterdir()):
                with file.open("rb") as stream:
                    digests[file.name] = dict(
                        size=file.stat().st_size, sha256=file_digest(stream, "sha256").hexdigest()
                    )
            receipts.append(digests)
        for rank in range(world):
            manifest = rank_manifest(placement, rank)
            manifest["rank_weights"] = [r["model.safetensors"] for r in receipts]
            manifest["files"] = receipts[rank]
            (staging / f"rank_{rank}" / "ep_shard_manifest.json").write_text(
                json.dumps(manifest, indent=2) + "\n"
            )
        staging.rename(dest)
    return placement


def sync_to_fleet(dest, world, ssh_config=None):
    """Resume interrupted transfers and atomically publish only a verified rank directory."""
    target = str(Path(os.environ.get("MINIMESH_MODELS_DIR", Path.home() / "models")) / "moe_q4_ep7")
    python = os.environ.get("MINIMESH_PYTHON", sys.executable)
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5"]
    if ssh_config:
        ssh.extend(["-F", str(ssh_config)])
    # Ship the stdlib receiver with the command; it can verify an older checkout.
    verify = Path(ep_transfer.__file__).read_text()
    for rank in range(world):
        directory = dest / f"rank_{rank}"
        manifest = (directory / "ep_shard_manifest.json").read_bytes()
        host = f"mini{rank + 1:02}"
        pending = target + ".incoming-" + sha256(manifest).hexdigest()[:16]

        def remote(phase):
            cmd = shlex.join([python, "-B", "-c", verify, pending, target, phase])
            return subprocess.run(
                [*ssh, host, cmd],
                input=json.dumps(json.loads(manifest)),
                text=True,
                check=True,
                stdout=subprocess.PIPE,
            ).stdout.strip()

        if remote("prepare") == "verified":
            continue
        subprocess.run(
            [
                "rsync",
                "-a",
                "--partial",
                "--checksum",
                "-e",
                shlex.join(ssh),
                str(directory) + "/",
                host + ":" + pending + "/",
            ],
            check=True,
        )
        remote("publish")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--world-size", type=int, default=7)
    p.add_argument("--shadow-histogram", type=Path, help="write per-layer deltas against uniform rank shards")
    p.add_argument("--placement", type=Path, help="JSON with primaries[e] and owners[e], primary first")
    p.add_argument("--sync-to-fleet", action="store_true")
    p.add_argument("--ssh-config", type=Path, help="BatchMode aliases for rsync from the staging host")
    p.add_argument("--sync-only", action="store_true", help="publish an existing slice output")
    args = p.parse_args()
    if args.shadow_histogram:
        from scripts.slice_moe_shadows import slice_shadows
        if args.placement or args.sync_only or args.sync_to_fleet:
            p.error("shadow deltas use uniform primaries and deploy_gate7b.py")
        slice_shadows(args.source, args.output, args.world_size, args.shadow_histogram)
        return
    plan = json.loads(args.placement.read_text()) if args.placement else None
    if not args.sync_only:
        slice_checkpoint(args.source, args.output, args.world_size, plan)
    if args.sync_to_fleet or args.sync_only:
        sync_to_fleet(args.output, args.world_size, args.ssh_config)


if __name__ == "__main__":
    main()
