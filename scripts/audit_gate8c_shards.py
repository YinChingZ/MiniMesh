"""Compare every packed local leaf and both pre-row-projection activations to whole Q8 layers."""
import os
import argparse
import json
from pathlib import Path

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache, KVCache

from minimesh.engine.mlxlm_native import NativeLayerRuntime
from minimesh.engine.safetensors_shard import ShardPlan
from scripts.bench_gate8c_pair import Blocks, admit, embed_inputs


def reconstruct(key, a, b, dims):
    if ".conv1d." in key or ".in_proj_qkv." in key:
        hk, _, dk, _, _ = dims
        k = hk * dk // 2
        left, right = mx.split(a, [k, 2 * k]), mx.split(b, [k, 2 * k])
        return mx.concatenate([v for pair in zip(left, right, strict=True) for v in pair])
    if any(f".{proj}." in key for proj in ("out_proj", "o_proj", "down_proj")):
        return mx.concatenate((a, b), axis=-1)
    if (any(f".{proj}." in key for proj in ("q_proj", "k_proj", "v_proj", "in_proj_z",
                                              "in_proj_a", "in_proj_b", "gate_proj", "up_proj"))
            or key.endswith(("A_log", "dt_bias"))):
        return mx.concatenate((a, b), axis=0)
    assert mx.array_equal(a, b).item(), key
    return a


def check_layer(loader, i, x):
    plans = [ShardPlan(i, i + 1), ShardPlan(i, i + 1, 0, 2), ShardPlan(i, i + 1, 1, 2)]
    admit(3 * sum(loader.resident_tensor_bytes(plans[0]).values()) + 256 * 1024**2)
    full, left, right = [loader.load(plan) for plan in plans]
    keys = full.tensors.keys()
    assert keys == left.tensors.keys() == right.tensors.keys()
    count = len(keys)
    for key, value in full.tensors.items():
        result = reconstruct(key, left.tensors[key], right.tensors[key], loader.native_linear_dims)
        assert value.dtype == result.dtype and value.shape == result.shape and mx.array_equal(value, result).item(), key
    blocks = [NativeLayerRuntime(s, blocks_only=True).layers[i] for s in (full, left, right)]
    activations = []
    for block in blocks:
        attention = block.linear_attn if block.is_linear else block.self_attn
        setattr(attention, "out_proj" if block.is_linear else "o_proj", lambda value: value)
        block.mlp.down_proj = lambda value: value
        cache = ArraysCache(2) if block.is_linear else KVCache()
        values = []
        batches = [x[:, offset:offset+64] for offset in range(0, 448, 64)]
        batches.extend((x[:, 448:509], x[:, 509:510], x[:, 510:515], x[:, :32]))
        for batch in batches:
            mask = None if block.is_linear or batch.shape[1] == 1 else "causal"
            attended = attention(block.input_layernorm(batch), mask, cache)
            expanded = block.mlp(block.post_attention_layernorm(batch))
            mx.eval(attended, expanded)
            values.extend((attended, expanded))
        activations.append(values)
    mismatch = []
    for whole, a, b in zip(*activations, strict=True):
        parts = mx.concatenate((a, b), axis=-1)
        mismatch.append(int((whole != parts).sum().item()))
    return dict(layer=i, tensors=count, pre_row_mismatches=mismatch)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--model-dir", type=Path, default=Path(os.environ.get("MINIMESH_MODELS_DIR", Path.home() / "models")) / "q8")
    args = p.parse_args()
    directory = args.model_dir
    loader = Blocks(directory, model_engine="mlx_lm")
    x = embed_inputs(directory, list(range(417, 932)))
    with args.output.open("x") as f:
        for i in range(loader.config.num_hidden_layers):
            record = check_layer(loader, i, x)
            f.write(json.dumps(record) + "\n")
            f.flush()
            mx.clear_cache()
            if any(record["pre_row_mismatches"]):
                raise RuntimeError(f"unexplained activation mismatch: {record}")


if __name__ == "__main__":
    main()
