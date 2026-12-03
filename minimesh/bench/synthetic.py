"""Deterministic local Qwen2 checkpoint for MiniMesh's hardware-free benchmark.

Every layer has distinct dense FP16 GQA projections, QKV biases, RMSNorm
weights and SwiGLU weights. A dominant embedding coordinate identifies each
token. The vocabulary head maps that coordinate to its cyclic successor.
Ordinary attention and MLP computations still run and affect the logits.
The fixture exercises distributed inference; its token sequence measures
neither language-model quality nor the acceptance rate of a learned draft.

Generation uses canonical little-endian binary16 bytes and a SHAKE stream
per tensor name, so hosts produce identical files without a tensor runtime.
"""

from __future__ import annotations

from hashlib import shake_256
import json
from math import prod, sqrt
from operator import index
from pathlib import Path
import struct
from tempfile import TemporaryDirectory


def _specs(layers, hidden, vocab):
    # Each entry gives a tensor's name, shape, center and uniform half-range.
    kv = hidden // 2
    ffn = 2 * hidden
    yield "model.embed_tokens.weight", (vocab, hidden), 0.0, 0.03
    for layer in range(layers):
        base = f"model.layers.{layer}"
        yield base + ".input_layernorm.weight", (hidden,), 1.0, 0.04
        yield base + ".post_attention_layernorm.weight", (hidden,), 1.0, 0.04
        for projection, width in (("q", hidden), ("k", kv), ("v", kv)):
            prefix = f"{base}.self_attn.{projection}_proj"
            yield prefix + ".weight", (width, hidden), 0.0, 0.4 / sqrt(hidden)
            yield prefix + ".bias", (width,), 0.0, 0.01
        yield base + ".self_attn.o_proj.weight", (hidden, hidden), 0.0, 0.25 / sqrt(hidden)
        for projection in ("up", "gate"):
            yield f"{base}.mlp.{projection}_proj.weight", (ffn, hidden), 0.0, 0.4 / sqrt(hidden)
        yield base + ".mlp.down_proj.weight", (hidden, ffn), 0.0, 0.25 / sqrt(ffn)
    yield "model.norm.weight", (hidden,), 1.0, 0.04
    yield "lm_head.weight", (vocab, hidden), 0.0, 0.0025


def _matrix_bytes(name, shape, center, scale):
    count = prod(shape)
    samples = shake_256(("minimesh-qwen2-v1/" + name).encode()).digest(count)
    levels = [struct.pack("<e", center + scale * (2 * i / 255 - 1)) for i in range(256)]
    payload = bytearray(2 * count)
    payload[::2] = samples.translate(bytes(x[0] for x in levels))
    payload[1::2] = samples.translate(bytes(x[1] for x in levels))
    if name in ("model.embed_tokens.weight", "lm_head.weight"):
        vocab, hidden = shape
        embedding = name == "model.embed_tokens.weight"
        for token in range(vocab):
            col = token if embedding else (token - 1) % vocab
            struct.pack_into("<e", payload, 2 * (token * hidden + col), 2.5 if embedding else 0.125)
    return payload


def build_synthetic_checkpoint(directory, *, num_layers=7, hidden_size=128, vocab_size=32):
    """Create a small directory loadable by LazyShardLoader and return its Path.

    The simulator controller calls this once before spawning any ranks. An
    empty existing directory is supported. Existing checkpoint files are
    preserved. Limit the generated parameter payload to 64 MiB.
    """
    layers, hidden, vocab = map(index, (num_layers, hidden_size, vocab_size))
    if not 1 <= layers <= 128 or hidden < 8 or hidden % 8 or not 2 <= vocab <= hidden:
        raise ValueError("use 1..128 layers, hidden_size divisible by 8, and 2 <= vocab_size <= hidden_size")
    count = 2 * vocab * hidden + hidden + layers * (9 * hidden * hidden + 4 * hidden)
    if 2 * count > 64 * 1024**2:
        raise ValueError("synthetic checkpoint exceeds the 64 MiB fixture limit")
    dest = Path(directory)
    dest.mkdir(parents=True, exist_ok=True)
    reserved = ("config.json", "model.safetensors.index.json")
    if any(dest.glob("*.safetensors")) or any((dest / name).exists() for name in reserved):
        raise FileExistsError(f"checkpoint files already exist in {dest}")

    config = {
        "model_type": "qwen2", "num_hidden_layers": layers, "hidden_size": hidden,
        "vocab_size": vocab, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": hidden // 4, "intermediate_size": 2 * hidden, "rms_norm_eps": 1e-6,
        "rope_theta": 10000, "max_position_embeddings": 32768, "hidden_act": "silu",
        "attention_bias": True, "tie_word_embeddings": False,
    }
    specs = list(_specs(layers, hidden, vocab))
    header = {"__metadata__": {"format": "pt", "fixture": "minimesh-qwen2-v1"}}
    offset = 0
    for name, shape, _, _ in specs:
        end = offset + 2 * prod(shape)
        header[name] = {"dtype": "F16", "shape": shape, "data_offsets": (offset, end)}
        offset = end
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    with TemporaryDirectory(dir=dest) as tmp:
        root = Path(tmp)
        weights = root / "model.safetensors"
        with weights.open("wb") as output:
            output.write(struct.pack("<Q", len(encoded)))
            output.write(encoded)
            for spec in specs:
                output.write(_matrix_bytes(*spec))
        cfg = root / "config.json"
        cfg.write_text(json.dumps(config, indent=2) + "\n", encoding="utf8")
        # Publish complete inodes with create-if-absent semantics. A second
        # builder targeting this directory cannot replace the winning model.
        installed = dest / weights.name
        installed.hardlink_to(weights)
        try:
            (dest / cfg.name).hardlink_to(cfg)
        except BaseException:
            installed.unlink()
            raise
    return dest
