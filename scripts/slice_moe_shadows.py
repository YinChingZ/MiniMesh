"""Build per-layer packed Q4 shadow deltas against verified uniform rank shards."""
from contextlib import ExitStack
from hashlib import file_digest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from minimesh.engine.safetensors_shard import physical_tensor_manifest
from scripts.slice_moe_pipeline import checksums
from scripts.slice_moe_checkpoint import STACK, copy_extent, DTYPES
import struct


def slice_shadows(source, output, world, histogram):
    cfg = json.loads((source/"config.json").read_text())["text_config"]
    rows = physical_tensor_manifest(source)
    counts = json.loads(histogram.read_text())["prefill"]
    n = cfg["num_experts"]
    if len(counts) != cfg["num_hidden_layers"] or any(len(x) != n or min(x) < 0 for x in counts):
        raise ValueError("invalid per-layer histogram")
    # Eight resident shadows per rank and layer, ranked on prefill only.
    hot = [[sorted((e for e in range(n) if e % world != rank), key=lambda e: (-row[e], e))[:8]
            for rank in range(world)] for row in counts]
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as tmp, ExitStack() as stack:
        root = Path(tmp)/"shadows"
        stacks = [r for r in rows if STACK.fullmatch(r["name"])]
        if len(stacks) != len(hot)*9:
            raise ValueError("incomplete source expert stacks")
        files = {f: stack.enter_context((source/f).open("rb")) for f in {r["filename"] for r in stacks}}
        fleet = []
        for rank in range(world):
            directory = root/f"rank_{rank}"
            directory.mkdir(parents=True)
            head, extents, offset = {}, [], 0
            for row in stacks:
                name = row["name"]
                ids = hot[int(STACK.fullmatch(name)[1])][rank]
                stride = row["nbytes"] // n
                length = stride*len(ids)
                head[name] = dict(dtype=DTYPES[row["dtype"]], shape=[len(ids), *row["shape"][1:]],
                                  data_offsets=[offset, offset+length])
                extents.extend((files[row["filename"]], row["offset"] + e*stride, stride) for e in ids)
                offset += length
            encoded = json.dumps(head, separators=(",", ":")).encode()
            encoded += b" " * (-len(encoded) % 8)
            path = directory/"shadow.safetensors"
            with path.open("xb") as stream:
                stream.write(struct.pack("<Q", len(encoded)) + encoded)
                for file, start, length in extents:
                    copy_extent(file, stream, start, length)
            with path.open("rb") as stream:
                fleet.append(dict(size=path.stat().st_size, sha256=file_digest(stream, "sha256").hexdigest()))
        for rank in range(world):
            directory = root/f"rank_{rank}"
            (directory/"shadow_manifest.json").write_text(json.dumps(dict(rank=rank, hot=hot, fleet=fleet)))
            checksums(directory)
            if sum(p.stat().st_size for p in directory.iterdir()) > 0.6 * 2**30:
                raise ValueError("shadow delta exceeds the storage target")
        root.rename(output)
