"""Isolate the first dense MLP row projection with real Q8 weights and no transport."""
import argparse
import os
import json
from pathlib import Path

import mlx.core as mx
from mlx_lm.models.activations import swiglu

from scripts.bench_gate8c_pair import Blocks, admit, embed_inputs
from minimesh.engine.mlxlm_native import NativeLayerRuntime
from minimesh.engine.safetensors_shard import ShardPlan


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, default=Path(os.environ.get("MINIMESH_MODELS_DIR", Path.home() / "models")) / "q8")
    directory = p.parse_args().model_dir
    x = embed_inputs(directory, [417])
    loader = Blocks(directory, model_engine="mlx_lm")
    plan = ShardPlan(0, 1)
    admit(3 * sum(loader.resident_tensor_bytes(plan).values()) + 128 * 1024**2)
    block = NativeLayerRuntime(loader.load(plan), blocks_only=True).layers[0]
    normalized = block.post_attention_layernorm(x)
    hidden = swiglu(block.mlp.gate_proj(normalized), block.mlp.up_proj(normalized))
    full = block.mlp.down_proj(hidden)
    halves = mx.split(hidden, 2, axis=-1)
    lanes = [NativeLayerRuntime(loader.load(ShardPlan(0, 1, lane, 2)), blocks_only=True).layers[0]
             for lane in range(2)]
    params = ("weight", "scales", "biases")
    for field in params:
        merged = mx.concatenate([getattr(l.mlp.down_proj, field) for l in lanes], axis=-1)
        assert mx.array_equal(merged, getattr(block.mlp.down_proj, field)).item()
    parts = [l.mlp.down_proj(h) for l, h in zip(lanes, halves, strict=True)]
    split = (parts[0].astype(mx.float32) + parts[1].astype(mx.float32)).astype(mx.bfloat16)
    diff = (full != split).flatten()
    i = diff.tolist().index(True)
    # Dequantize no weights. Run the same packed dot product with FP32 activations
    # and affine sidecars to locate the extra rounding at an individual coordinate.
    def high_precision(layer, h):
        return mx.quantized_matmul(h.astype(mx.float32), layer.weight, layer.scales.astype(mx.float32),
                                   layer.biases.astype(mx.float32), group_size=64, bits=8)
    fp_parts = [high_precision(l.mlp.down_proj, h) for l, h in zip(lanes, halves, strict=True)]
    print(json.dumps(dict(equal_packed_triplet=True, different=diff.sum().item(), count=diff.size,
                          index=i, whole=full.flatten()[i].item(), sum=split.flatten()[i].item(),
                          partials_bf16=[p.flatten()[i].item() for p in parts],
                          partials_fp32=[p.flatten()[i].item() for p in fp_parts],
                          whole_fp32=high_precision(block.mlp.down_proj, hidden).flatten()[i].item())))


if __name__ == "__main__":
    main()
