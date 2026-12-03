"""Deterministic Qwen miniatures, written and fully decoded independently of MiniMesh."""

import json
from pathlib import Path
import struct

import numpy as np


_DTYPES = {"F16": np.dtype("<f2"), "U32": np.dtype("<u4"), "BF16": np.dtype("<u2")}


def write_safetensors_file(path, tensors):
    header = {"__metadata__": {"format": "mlx"}}
    payload = bytearray()
    for name, value in tensors:
        start = len(payload)
        payload.extend(value.tobytes(order="C"))
        dtype = next(code for code, dt in _DTYPES.items() if dt == value.dtype)
        header[name] = {"dtype": dtype, "shape": list(value.shape), "data_offsets": [start, len(payload)]}
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    with path.open("wb") as stream:
        stream.write(struct.pack("<Q", len(encoded)))
        stream.write(encoded)
        stream.write(payload)
    return len(payload)


def read_full_checkpoint(directory):
    """Read each fixture file in full. The loader under test never calls this."""
    raw, locations = {}, {}
    for file in sorted(Path(directory).glob("*.safetensors")):
        data = file.read_bytes()
        header_end = 8 + int.from_bytes(data[:8], "little")
        header = json.loads(data[8:header_end])
        for name, record in header.items():
            if name == "__metadata__":
                continue
            start, end = (header_end + offset for offset in record["data_offsets"])
            raw[name] = np.frombuffer(data[start:end], _DTYPES[record["dtype"]]).reshape(record["shape"])
            locations[name] = (file, start, end, header_end)
    return raw, locations


def decode_affine(packed, scales, biases, group_size):
    """Expand LSB-first U32s arithmetically using a separate loop over nibble positions."""
    codes = np.empty((*packed.shape[:-1], packed.shape[-1] * 8), dtype=np.float32)
    for lane in range(8):
        codes[..., lane::8] = (packed // np.uint32(16 ** lane)) % 16
    return codes * np.repeat(scales.astype(np.float32), group_size, axis=-1) + np.repeat(
        biases.astype(np.float32), group_size, axis=-1
    )


def build_fixture(directory, *, family="qwen2", quantized=False, expert_layout="individual",
                  tied=False, kv_heads=4):
    """Return (config, fully decoded FP32 weights) after writing an indexed three-file checkpoint.

    qwen2/qwen3 use four dense layers. qwen2_moe/qwen3_moe use four experts
    per layer in HF individual, HF fused-parameter, or MLX switch_mlp layout.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if family not in ("qwen2", "qwen3", "qwen2_moe", "qwen3_moe"):
        raise ValueError(f"unknown fixture model {family}")
    if expert_layout not in ("stacked", "individual", "hf_fused"):
        raise ValueError(f"unknown expert layout {expert_layout}")
    hidden, vocab, ffn, kv = 64, 32, 128, 8 * kv_heads
    group = 32
    config = dict(model_type=family, hidden_size=hidden, vocab_size=vocab, intermediate_size=ffn,
                  num_hidden_layers=4, num_attention_heads=8, num_key_value_heads=kv_heads,
                  head_dim=8, rms_norm_eps=1e-6, rope_theta=10000.0, hidden_act="silu",
                  tie_word_embeddings=tied, attention_bias=family.startswith("qwen2"),
                  attention_dropout=0.0, max_position_embeddings=256)
    moe = family.endswith("_moe")
    if moe:
        config.update(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=ffn,
                      decoder_sparse_step=1, mlp_only_layers=[], norm_topk_prob=True)
        if family == "qwen2_moe":
            config["shared_expert_intermediate_size"] = ffn
    if quantized:
        config["quantization"] = {"bits": 4, "group_size": group}
    rng = np.random.default_rng(3077)
    tensors = {}

    def norm(prefix, width):
        tensors[prefix + ".weight"] = rng.uniform(0.93, 1.07, width).astype("<f2")

    def matrix(prefix, shape, unit=1 / 256, *, quantize=True):
        if not (quantized and quantize):
            tensors[prefix + ".weight"] = rng.uniform(-8 * unit, 8 * unit, shape).astype("<f2")
            return
        # Scales and zero points vary by row and group. Dyadic values make the
        # expected decoded coefficients exactly representable in both FP16 and FP32.
        groups_shape = (*shape[:-1], shape[-1] // group)
        scales = (rng.integers(2, 5, groups_shape) * (unit / 2)).astype("<f2")
        biases = (-rng.integers(6, 10, groups_shape) * scales).astype("<f2")
        codes = rng.integers(0, 16, shape, dtype=np.uint32).reshape(*shape[:-1], -1, 8)
        packed = np.bitwise_or.reduce(codes << np.arange(0, 32, 4, dtype=np.uint32), axis=-1)
        tensors[prefix + ".weight"] = packed.astype("<u4")
        tensors[prefix + ".scales"] = scales
        tensors[prefix + ".biases"] = biases

    def mlp(prefix, expert_axes=()):
        matrix(prefix + ".gate_proj", (*expert_axes, ffn, hidden))
        matrix(prefix + ".up_proj", (*expert_axes, ffn, hidden))
        matrix(prefix + ".down_proj", (*expert_axes, hidden, ffn))

    matrix("model.embed_tokens", (vocab, hidden), unit=1 / 32)
    for layer in range(config["num_hidden_layers"]):
        base = f"model.layers.{layer}"
        norm(base + ".input_layernorm", hidden)
        norm(base + ".post_attention_layernorm", hidden)
        for name, width in (("q_proj", hidden), ("k_proj", kv), ("v_proj", kv)):
            prefix = f"{base}.self_attn.{name}"
            matrix(prefix, (width, hidden))
            if config["attention_bias"]:
                tensors[prefix + ".bias"] = rng.normal(0, 0.015, width).astype("<f2")
        matrix(base + ".self_attn.o_proj", (hidden, hidden))
        if family.startswith("qwen3"):
            for name in ("q_norm", "k_norm"):
                norm(f"{base}.self_attn.{name}", 8)
        if not moe:
            mlp(base + ".mlp")
            continue
        matrix(base + ".mlp.gate", (4, hidden), quantize=False)
        if expert_layout == "stacked":
            mlp(base + ".mlp.switch_mlp", (4,))
        elif expert_layout == "hf_fused":
            # Transformers' fused expert Parameters have bare names, without a .weight suffix.
            for name, shape in (("gate_up_proj", (4, 2 * ffn, hidden)), ("down_proj", (4, hidden, ffn))):
                prefix = f"{base}.mlp.experts.{name}"
                matrix(prefix, shape, quantize=False)
                tensors[prefix] = tensors.pop(prefix + ".weight")
        else:
            for expert in range(4):
                mlp(f"{base}.mlp.experts.{expert}")
        if family == "qwen2_moe":
            mlp(base + ".mlp.shared_expert")
            matrix(base + ".mlp.shared_expert_gate", (1, hidden), quantize=False)
    norm("model.norm", hidden)
    if not tied:
        matrix("lm_head", (vocab, hidden), unit=1 / 1024)

    weight_map = {}
    total_size = 0
    # Interleave tensors so tensors from the same layer and matching packed
    # weights/scales/biases can reside in different files.
    items = list(tensors.items())
    for part in range(3):
        filename = f"model-{part + 1:05d}-of-00003.safetensors"
        subset = items[part::3]
        total_size += write_safetensors_file(directory / filename, subset)
        weight_map.update({name: filename for name, _ in subset})
    (directory / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": total_size}, "weight_map": weight_map,
    }))
    (directory / "config.json").write_text(json.dumps(config))

    full, _ = read_full_checkpoint(directory)
    decoded = {}
    for name, array in full.items():
        if name.endswith((".scales", ".biases")):
            continue
        prefix = name.removesuffix(".weight")
        if prefix + ".scales" in full:
            decoded[name] = decode_affine(array, full[prefix + ".scales"], full[prefix + ".biases"], group)
        else:
            decoded[name] = array.astype(np.float32)
    return config, decoded
