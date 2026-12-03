"""Replay the whole decoder on one Mac, varying only the reduction of row projections."""
import os
import argparse
from hashlib import sha256
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import ArraysCache, KVCache

from minimesh.core.backend import get_backend
from minimesh.engine.mlxlm_native import NativeLayerRuntime
from minimesh.engine.safetensors_shard import LazyShardLoader, ShardPlan
from scripts.bench_gate8c_pair import Blocks, admit, embed_inputs


class RowParts(nn.Module):
    """Independent split of the *whole* native leaf, without MiniMesh TP loading or TCP."""
    def __init__(self, projection):
        super().__init__()
        self.bits = projection.bits
        self.group = projection.group_size
        for name in ("weight", "scales", "biases"):
            value = getattr(projection, name)
            setattr(self, name, [mx.contiguous(v) for v in mx.split(value, 2, axis=-1)])

    def __call__(self, x):
        pieces = []
        for i, chunk in enumerate(mx.split(x, 2, axis=-1)):
            y = mx.quantized_matmul(mx.contiguous(chunk), self.weight[i], self.scales[i], self.biases[i],
                                    transpose=True, group_size=self.group, bits=self.bits)
            pieces.append(y.astype(mx.float32))
        return (pieces[0] + pieces[1]).astype(mx.bfloat16)


def run_layer(block, x, prompt_length):
    cache = ArraysCache(2) if block.is_linear else KVCache()
    if not block.is_linear:
        heads, dim = block.self_attn.num_key_value_heads, block.self_attn.head_dim
        capacity = (x.shape[1] + 31) // 32 * 32
        cache.keys = mx.zeros((1, heads, capacity, dim), mx.bfloat16)
        cache.values = mx.zeros_like(cache.keys)
    outputs = []
    offset = 0
    while offset < x.shape[1]:
        width = min(64, prompt_length - offset) if offset < prompt_length else 1
        mask = "causal" if width > 1 and not block.is_linear else None
        y = block(x[:, offset:offset+width], mask=mask, cache=cache)
        mx.eval(y, cache.state)
        outputs.append(y)
        offset += width
    combined = mx.concatenate(outputs, axis=1)
    mx.eval(combined)
    return combined


def advance(loader, i, ordinary, split, prompt_length):
    plan = ShardPlan(i, i+1)
    admit(3 * sum(loader.resident_tensor_bytes(plan).values()) + 256 * 1024**2)
    block = NativeLayerRuntime(loader.load(plan), blocks_only=True).layers[i]
    ordinary = run_layer(block, ordinary, prompt_length)
    attn = block.linear_attn if block.is_linear else block.self_attn
    attr = "out_proj" if block.is_linear else "o_proj"
    setattr(attn, attr, RowParts(getattr(attn, attr)))
    block.mlp.down_proj = RowParts(block.mlp.down_proj)
    split = run_layer(block, split, prompt_length)
    return ordinary, split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path, help="prompt_ids, greedy IDs, and both lists of measured logit hashes")
    parser.add_argument("output", type=Path)
    parser.add_argument("--model-dir", type=Path, default=Path(os.environ.get("MINIMESH_MODELS_DIR", Path.home() / "models")) / "q8")
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    prompt, ids = request["prompt"], request["ids"]
    directory = args.model_dir
    be = get_backend("mlx")
    blocks = Blocks(directory, backend=be, model_engine="mlx_lm")
    ordinary = split = embed_inputs(directory, prompt + ids[:-1])
    for i in range(blocks.config.num_hidden_layers):
        ordinary, split = advance(blocks, i, ordinary, split, len(prompt))
        mx.clear_cache()
    layers = blocks.config.num_hidden_layers
    loader = LazyShardLoader(directory, backend=be, model_engine="mlx_lm")
    plan = ShardPlan(layers, layers)
    footprints = list(loader.tensor_footprints(plan))
    admit(sum(f[1] for f in footprints) + max(f[2] for f in footprints) + 128 * 1024**2)
    runtime = NativeLayerRuntime(loader.load(plan))
    rows = []
    for i in range(len(ids)):
        pos = len(prompt)-1+i
        a, b = [runtime.logits(x[:,pos]) for x in (ordinary,split)]
        blobs = [be.to_bytes(x, "float32") for x in (a,b)]
        hashes = [sha256(blob).hexdigest() for blob in blobs]
        rows.append(dict(hashes=hashes,
                    pp7_match=hashes[0]==request["pp7_hashes"][i],
                    tp2_match=hashes[1]==request["tp_hashes"][i],
                    delta=be.compare_logit_row(b[0],blobs[0])))
    args.output.write_text(json.dumps(rows,separators=(",",":")))
    print("whole-model logit rows",len(rows),"PP7",sum(v["pp7_match"] for v in rows),
          "TP2",sum(v["tp2_match"] for v in rows),flush=True)


if __name__ == "__main__":
    main()
