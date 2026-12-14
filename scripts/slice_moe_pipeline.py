"""Stream whole native text layers into PP stages with a shared header catalog."""
import argparse
from contextlib import ExitStack
import json
from hashlib import file_digest
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryDirectory

from minimesh.engine.safetensors_shard import LazyShardLoader, ShardPlan
from scripts.slice_moe_checkpoint import copy_extent, DTYPES


def write_tensor_file(path, entries):
    header, offset = {}, 0
    for name, dtype, shape, _, _, length in entries:
        header[name] = dict(dtype=DTYPES[dtype], shape=shape, data_offsets=[offset, offset + length])
        offset += length
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    with path.open("xb") as out:
        out.write(struct.pack("<Q", len(encoded)))
        out.write(encoded)
        for _, _, _, source, start, length in entries:
            copy_extent(source, out, start, length)
    return dict(header=header, header_bytes=len(encoded), size=path.stat().st_size)


def checksums(directory):
    records = {}
    for file in sorted(directory.iterdir()):
        if file.name == "SHA256.json":
            continue
        with file.open("rb") as stream:
            records[file.name] = dict(size=file.stat().st_size, sha256=file_digest(stream, "sha256").hexdigest())
    (directory / "SHA256.json").write_text(json.dumps(records, indent=2))


def slice_pipeline(source, output, counts, *, draft_rank=False):
    loader = LazyShardLoader(source, model_engine="mlx_lm")
    loader.audit_schema().require_supported()
    world_size = len(counts) + int(draft_rank)
    if not 2 <= world_size <= 7 or sum(counts) != loader.config.num_hidden_layers or min(counts) < 1:
        raise ValueError("stage depths must partition every layer")
    if loader.config.tie_word_embeddings:
        raise ValueError("this stage format requires independent endpoint weights")
    rows = loader.tensor_manifest()
    ranges, catalog, index = [], {}, {}
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as tmp, ExitStack() as stack:
        root = Path(tmp) / "stages"
        sources = {f: stack.enter_context((source/f).open("rb")) for f in {r["filename"] for r in rows}}
        start = 0
        for rank, depth in enumerate(counts):
            plan = ShardPlan(start, start + depth)
            ranges.append([start, start + depth])
            start += depth
            directory = root / f"rank_{rank + int(draft_rank)}"
            directory.mkdir(parents=True)
            filename = f"stage-{rank}.safetensors"
            entries = []
            for row in rows:
                if loader._owned(row["canonical_name"], plan):
                    name = row["name"]
                    if name in index:
                        raise ValueError(f"duplicate ownership of {name}")
                    entries.append((name, row["dtype"], row["shape"], sources[row["filename"]],
                                    row["offset"], row["nbytes"]))
                    index[name] = filename
            catalog[filename] = write_tensor_file(directory / filename, entries)
        for physical in range(len(counts) + int(draft_rank)):
            rank = None if draft_rank and physical == 0 else physical - int(draft_rank)
            directory = root / f"rank_{physical}"
            directory.mkdir(exist_ok=True)
            for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                         "generation_config.json", "merges.txt", "vocab.json"):
                if (source/name).is_file():
                    shutil.copyfile(source/name, directory/name)
            (directory/"model.safetensors.index.json").write_text(json.dumps(dict(weight_map=index)))
            (directory/"pp_stage.json").write_text(json.dumps(dict(rank=rank, layer_ranges=ranges, catalog=catalog)))
            checksums(directory)
        root.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--depths", type=int, nargs="+", required=True)
    parser.add_argument("--draft-rank", action="store_true", help="reserve rank zero for a descriptor-only draft")
    args = parser.parse_args()
    slice_pipeline(args.source, args.output, args.depths, draft_rank=args.draft_rank)
