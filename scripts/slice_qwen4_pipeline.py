"""Pack Qwen4 checkpoint tensor extents into independently deployable PP stages."""

import argparse
from contextlib import ExitStack
from itertools import accumulate
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

from minimesh.engine.safetensors_shard import physical_tensor_manifest
from scripts.slice_moe_pipeline import checksums, write_tensor_file

S2 = (4, 6, 7, 7, 7, 5, 4)
LAYER = re.compile(r"language_model\.model\.layers\.(\d+)\.")
EMBED = "language_model.model.embed_tokens."
PLE = ".ple.ple_embedding.ngram_embedding.shards."
SIDECARS = (
    "config.json", "generation_config.json", "tokenizer_config.json",
    "tokenizer.json", "tiktoken.model", "chat_template.jinja",
    "processor_config.json", "preprocessor_config.json",
    "video_preprocessor_config.json", "processing_qwen4.py",
    "encoding_qwen4.py", "tokenization_qwen4.py", "qwen4_detector.py",
)


def plan_stages(source, depths=S2):
    config = json.loads((source / "config.json").read_text())
    if config["model_type"] not in {"qwen4_moe", "qwen4_exp"}:
        raise ValueError("expected a Qwen4 checkpoint")
    text = config["text_config"]
    if text.get("tie_word_embeddings", False):
        raise ValueError("independent input and output embeddings are required")
    if not 2 <= len(depths) <= 7 or min(depths) < 1 or sum(depths) != text["num_hidden_layers"]:
        raise ValueError("stage depths must partition every layer")
    index = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    rows = physical_tensor_manifest(source)
    if len(rows) != len(index) or index != {r["name"]: r["filename"] for r in rows}:
        raise ValueError("the tensor index disagrees with the physical shard headers")

    ends = list(accumulate(depths))
    ranges = list(zip([0, *ends[:-1]], ends))
    stages = [{} for _ in ranges]
    last = len(stages) - 1

    def add(rank, part, row):
        stages[rank].setdefault(part, []).append(row)

    seen_layers = set()
    ple_shards = set()
    for row in rows:
        name = row["name"]
        match = LAYER.match(name)
        if match:
            layer = int(match[1])
            if not 0 <= layer < ends[-1]:
                raise ValueError(f"out-of-range layer tensor {name}")
            rank = next(i for i, end in enumerate(ends) if layer < end)
            seen_layers.add(layer)
            part = "active"
            if PLE in name:
                part = "ple"
                ple_shards.add((layer + 1, int(name.split(PLE)[1].split(".")[0])))
            add(rank, part, row)
        elif name.startswith(EMBED):
            add(0, "active", row)
            add(last, "mtp", row)
        elif name.startswith(("language_model.lm_head.", "language_model.model.hyper_connection_mixer.",
                              "language_model.model.norm.", "language_model.model.final_norm.")):
            add(last, "active", row)
        elif name.startswith("vision_tower."):
            add(0, "vision", row)
        elif name.startswith("mtp."):
            add(last, "mtp", row)
        else:
            raise ValueError(f"no ownership rule for {name}")
    if seen_layers != set(range(ends[-1])):
        raise ValueError("checkpoint lacks layer tensors")
    expected_ple = {(layer, i) for layer in text.get("ple_layer_ids", ())
                    for i in range(text.get("split_ngram_parts", 0))}
    if ple_shards != expected_ple:
        raise ValueError("checkpoint PLE shard coverage differs from the model config")
    return ranges, stages


def slice_rank(source, output, rank, ranges, parts):
    # Import only on the environment explicitly installing Qwen4.
    if "ple" in parts:
        from mlx_vlm.models.qwen4_exp.ple_storage import build_quantized_ple_manifest

    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as tmp, ExitStack() as stack:
        stage = Path(tmp) / "stage"
        stage.mkdir()
        files = {}
        index = {}
        streams = {}
        for part, rows in sorted(parts.items()):
            entries = []
            for row in rows:
                name, file = row["name"], row["filename"]
                if file not in streams:
                    streams[file] = stack.enter_context((source / file).open("rb"))
                entries.append((name, row["dtype"], row["shape"], streams[file],
                                row["offset"], row["nbytes"]))
            filename = f"{part}.safetensors"
            write_tensor_file(stage / filename, entries)
            files[part] = filename
            if part in {"active", "ple"}:
                index.update({row["name"]: filename for row in rows})
        for name in SIDECARS:
            if (source / name).is_file():
                shutil.copyfile(source / name, stage / name)
        (stage / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
        if "ple" in parts:
            build_quantized_ple_manifest(stage, stage / "ple-store.json")
        if "mtp" in files:
            (stage / files["mtp"]).chmod(0o444)
        source_index = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
        (stage / "pp_stage.json").write_text(json.dumps({
            "format": "qwen4-pp-v1", "rank": rank, "layer_ranges": ranges, "files": files,
            "quantized_head": "language_model.lm_head.scales" in source_index,
        }, indent=2) + "\n")
        checksums(stage)
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, help="destination directory for one rank")
    parser.add_argument("--rank", required=True, type=int)
    parser.add_argument("--depths", type=int, nargs="+", default=S2)
    args = parser.parse_args()
    ranges, stages = plan_stages(args.source, args.depths)
    if not 0 <= args.rank < len(stages):
        parser.error("--rank is outside the pipeline")
    slice_rank(args.source, args.output, args.rank, ranges, stages[args.rank])


if __name__ == "__main__":
    main()
