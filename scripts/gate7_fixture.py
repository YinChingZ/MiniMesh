"""Generate a bounded-memory two-layer Qwen3.5 MoE fixture and an independent native oracle."""

import argparse
import json
from pathlib import Path
import numpy as np
import mlx.core as mx
from mlx import nn
from mlx.utils import tree_flatten
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.models.qwen3_5_moe import Model, ModelArgs
from mlx_lm.utils import load_model

from scripts.slice_moe_checkpoint import slice_checkpoint

WORLD, E, H, MID = 7, 256, 2048, 512


def input_ids(rank, length, start=0):
    return mx.array([[(17 * (i + start) + 37 * rank + 3) % 503 for i in range(length)]])


def make_fixture(dest):
    dest.mkdir()
    mx.random.seed(7301)
    tc = dict(
        model_type="qwen3_5_moe_text",
        vocab_size=512,
        hidden_size=H,
        num_experts=1,
        num_experts_per_tok=8,
        num_hidden_layers=2,
        num_attention_heads=16,
        head_dim=128,
        num_key_value_heads=2,
        full_attention_interval=2,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        moe_intermediate_size=MID,
        shared_expert_intermediate_size=MID,
    )
    model = Model(ModelArgs("qwen3_5_moe", tc))
    quant = dict(group_size=64, bits=4, mode="affine")
    for i, layer in enumerate(model.language_model.layers):
        block = layer.mlp
        # Make the calibration corpus exercise repeated experts; evaluation routes
        # remain a function of the actual hidden states and the quantized router.
        block.gate = nn.Linear(H, E, bias=False)
        block.gate.weight = block.gate.weight * mx.where(mx.arange(E) < 8, 6.0, 1.0)[:, None]
        for key in ("gate", "shared_expert_gate"):
            quant[f"language_model.model.layers.{i}.mlp.{key}"] = dict(bits=8, group_size=64)
    model.set_dtype(mx.bfloat16)
    nn.quantize(
        model, group_size=64, bits=4, class_predicate=lambda p, m: quant.get(p, hasattr(m, "to_quantized"))
    )
    common = dict((k, v) for k, v in tree_flatten(model.parameters()) if ".switch_mlp." not in k)
    destination = dest / "model-common.safetensors"
    mx.save_safetensors(str(destination), common)
    index = dict.fromkeys(common, destination.name)
    rng = np.random.default_rng(701)
    for i in range(tc["num_hidden_layers"]):
        for proj in ("gate", "up", "down"):
            out, inp = (H, MID) if proj == "down" else (MID, H)
            prefix = f"language_model.model.layers.{i}.mlp.switch_mlp.{proj}_proj."
            # Independent random packed 4-bit lanes and per-group BF16 affine parameters.
            packed = rng.integers(0, 2**32, (E, out, inp // 8), dtype=np.uint32)
            scales = mx.random.uniform(0.8, 1.2, shape=(E, out, inp // 64)).astype(mx.bfloat16) / (
                8 * inp**0.5
            )
            weights = {
                prefix + "weight": mx.array(packed),
                prefix + "scales": scales,
                prefix + "biases": (-7.5 * scales).astype(mx.bfloat16),
            }
            path = dest / f"model-{i}-{proj}.safetensors"
            mx.save_safetensors(str(path), weights)
            index.update(dict.fromkeys(weights, path.name))
            del packed, weights
            mx.clear_cache()
    tc["num_experts"] = E
    cfg = dict(model_type="qwen3_5_moe", text_config=tc, quantization=quant)
    (dest / "config.json").write_text(json.dumps(cfg))
    (dest / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=index)))


def prepare(root):
    from collections import Counter

    root.mkdir(parents=True, exist_ok=True)
    src = root / "source"
    if not src.exists():
        make_fixture(src)
    model, _ = load_model(src)
    histogram = Counter()
    # Profile independent calibration tokens on the full native model; restore
    # the original modules before computing any reference.
    for layer in model.language_model.layers:
        block = layer.mlp

        def capture(x, block=block):
            p = mx.softmax(block.gate(x), axis=-1, precise=True)
            histogram.update(mx.argpartition(p, kth=-8, axis=-1)[..., -8:].reshape(-1).tolist())
            return block(x)

        layer.mlp = capture
    mx.eval(model(mx.array([[(i * 13 + 29) % 509 for i in range(32)]])))
    del model
    mx.clear_cache()
    model, _ = load_model(src)
    refs = {}
    for rank in range(WORLD):
        embedded = model.language_model.model.embed_tokens(input_ids(rank, 8))
        for i, block in enumerate(model.language_model.layers):
            refs[f"moe_{i}_{rank}"] = block.mlp(embedded)
        cache = model.make_cache()
        pre = model(input_ids(rank, 8), cache=cache)
        dec = model(input_ids(rank, 1, 8), cache=cache)
        refs[f"prefill_{rank}"] = pre
        refs[f"decode_{rank}"] = dec
        mx.eval(pre, dec)
        for rows in (1, 8, 32):
            cache = model.make_cache()
            mx.eval(model(input_ids(rank, 8), cache=cache))
            hidden = model.language_model.model.embed_tokens(input_ids(rank, rows, 8))
            for i, block in enumerate(model.language_model.layers):
                mask = (create_ssm_mask if block.is_linear else create_attention_mask)(hidden, cache[i])
                hidden = block(hidden, mask, cache[i])
                refs[f"trial_{i + 1}_{rows}_{rank}"] = hidden
            mx.eval(hidden)
    mx.save_safetensors(str(root / "oracle.safetensors"), refs)
    hot = [e for e, n in histogram.most_common(8)]
    owners = [
        [e % WORLD] + ([r for r in range(WORLD) if r != e % WORLD] if e in hot else []) for e in range(E)
    ]
    for mode, plan in (
        ("uniform", None),
        ("shadow", dict(primaries=[e % WORLD for e in range(E)], owners=owners)),
    ):
        if not (root / mode).exists():
            slice_checkpoint(src, root / mode, WORLD, plan)
    (root / "calibration.json").write_text(json.dumps(dict(histogram=histogram, hot=hot)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    prepare(p.parse_args().directory)
