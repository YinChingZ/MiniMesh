"""Rank-local Qwen2/Qwen3 decoder for pipeline and tensor-parallel inference.

The sharded checkpoint remains the owner of the parameters. Attention streams
committed cache pages and the currently visible tree chunks. The caller decides
when to commit ordinary tokens or atomically prune the speculative KV.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass
from operator import index

from minimesh.core.backend import Array
from minimesh.core.protocol import MsgType, QuantMode


@dataclass(frozen=True)
class DenseChunk:
    hidden: Array | None
    keys: Array
    values: Array
    position_ids: tuple[int, ...]

    def kv_history(self):
        """Retain the layer-major KV only, permitting the send buffer to be released."""
        return DenseChunk(None, self.keys, self.values, self.position_ids)


def _rope_parameters(config):
    """HF default, linear and YaRN inverse frequencies in half-split Qwen order."""
    dim, theta = config.head_dim, config.rope_theta
    if dim <= 0 or dim % 2 or not math.isfinite(theta) or theta <= 0:
        raise ValueError("Qwen rotary attention requires positive even head_dim and positive rope_theta")
    base = [theta ** (-2 * i / dim) for i in range(dim // 2)]
    options = config.rope_scaling or {}
    kind = options.get("rope_type", options.get("type", "default"))
    if kind == "default":
        return base, 1.0
    factor = float(options.get("factor", 1))
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError("rope_scaling.factor must be finite and positive")
    if kind == "linear":
        return [freq / factor for freq in base], 1.0
    if kind != "yarn":
        raise ValueError(f"unsupported Qwen rotary scaling {kind!r}")
    if theta <= 1:
        raise ValueError("YaRN requires rope_theta > 1")
    original = options.get("original_max_position_embeddings", config.max_position_embeddings)

    def correction(rotations):
        return dim * math.log(original / (rotations * 2 * math.pi)) / (2 * math.log(theta))

    low = max(0, math.floor(correction(options.get("beta_fast", 32))))
    high = min(dim - 1, math.ceil(correction(options.get("beta_slow", 1))))
    width = high - low if high != low else 0.001
    ramp = [max(0.0, min(1.0, (i - low) / width)) for i in range(dim // 2)]
    amplitude = options.get("attention_factor", 1 + 0.1 * math.log(factor))
    return [f * (1 - r + r / factor) for f, r in zip(base, ramp)], amplitude


class DenseStage:
    """Compute one PP stage's layer range, optionally sharded over a TP rank group.

    Projections, residuals, softmax and parallel reductions compute in FP32.
    hidden_dtype='float16' rounds after every complete block, independent of
    partitioning. The paged cache defines the same K/V precision in prefill,
    sequential decoding and tree verification.
    """

    def __init__(self, shard, cache, *, transport=None, tp_ranks=None, timeout=30.0,
                 hidden_dtype="float32"):
        self.shard, self.cache, self.config = shard, cache, shard.config
        self.backend, self.transport = shard.backend, transport
        self.hidden_dtype, self.timeout = hidden_dtype, timeout
        cfg, plan = self.config, shard.plan
        if cfg.hidden_act not in ("silu", "swish"):
            raise ValueError("DenseStage requires SwiGLU feed-forward blocks")
        if hidden_dtype not in ("float16", "float32"):
            raise ValueError("hidden_dtype must be float16 or float32")
        self.layers = range(plan.layer_start, plan.layer_stop)
        for layer in self.layers:
            prefix = f"model.layers.{layer}"
            if prefix + ".mlp.gate_proj.weight" not in shard.tensors:
                raise ValueError(f"DenseStage requires a dense MLP at layer {layer}")
            att = prefix + ".self_attn."
            if (att + "q_norm.weight" in shard.tensors) != (att + "k_norm.weight" in shard.tensors):
                raise ValueError(f"per-head Q/K normalization requires both weights at layer {layer}")
        self.tp_ranks = tuple(tp_ranks) if tp_ranks is not None else ()
        if plan.tp_size > 1:
            if (transport is None or len(self.tp_ranks) != plan.tp_size
                    or len(set(self.tp_ranks)) != plan.tp_size
                    or self.tp_ranks[plan.tp_rank] != transport.rank):
                raise ValueError("the TP group must match the local checkpoint shard")
        elif self.tp_ranks and (len(self.tp_ranks) != 1 or
                                (transport is not None and self.tp_ranks != (transport.rank,))):
            raise ValueError("a single-lane stage requires a single matching rank")
        if (cache.backend.name != self.backend.name
                or (transport is not None and transport.backend.name != self.backend.name)):
            raise ValueError("cache, checkpoint and transport must use the same compute backend")
        self.local_q_heads = cfg.num_attention_heads // plan.tp_size
        self.local_kv_heads = max(1, cfg.num_key_value_heads // plan.tp_size)
        if (len(self.layers) != cache.num_layers or cache.head_dim != cfg.head_dim
                or cache.num_kv_heads != self.local_kv_heads):
            raise ValueError("cache geometry must match the checkpoint stage and TP lane")
        group = cfg.num_attention_heads // cfg.num_key_value_heads
        first_q = plan.tp_rank * self.local_q_heads
        first_kv = first_q // group
        self.kv_indices = tuple(i // group - first_kv for i in range(first_q, first_q + self.local_q_heads))
        if self.kv_indices[-1] >= self.local_kv_heads:
            raise ValueError("query partition crosses the locally owned KV heads")
        self.inv_freq, self.rope_amplitude = _rope_parameters(cfg)
        saved_frequency = shard.tensors.get("model.rotary_emb.inv_freq")
        if saved_frequency is not None:
            scaling = cfg.rope_scaling or {}
            if scaling.get("rope_type", scaling.get("type", "default")) != "default":
                raise ValueError("stored rotary frequencies require default RoPE")
            if saved_frequency.shape != (cfg.head_dim // 2,):
                raise ValueError("stored rotary frequencies disagree with head_dim")
            self.inv_freq = saved_frequency

    def _span(self, name, **args):
        tracer = self.transport.tracer if self.transport is not None else None
        return tracer.span(name, **args) if tracer is not None else nullcontext()

    def _weight_args(self, prefix):
        tensors = self.shard.tensors
        quant = self.shard.quantization(prefix)
        if quant is None:
            return {}
        return {"quantization": quant, "scales": tensors[prefix + ".scales"],
                "offsets": tensors[prefix + ".biases"]}

    def _bias(self, value, prefix):
        bias = self.shard.tensors.get(prefix + ".bias")
        return value if bias is None else self.backend.add(value, self.backend.cast(bias, "float32"))

    def _linear(self, x, prefix, *, bias=True):
        result = self.backend.dense_linear(x, self.shard.tensors[prefix + ".weight"],
                                           **self._weight_args(prefix))
        return self._bias(result, prefix) if bias else result

    def _norm(self, x, prefix):
        return self.backend.rms_norm(x, self.shard.tensors[prefix + ".weight"],
                                     self.config.rms_norm_eps,
                                     add_unit_offset=getattr(self.config, "rms_norm_add_unit_offset", False))

    def embed(self, token_ids):
        if self.shard.plan.layer_start != 0:
            raise ValueError("only the first pipeline stage embeds input tokens")
        ids = tuple(index(t) for t in token_ids)
        if any(t < 0 or t >= self.config.vocab_size for t in ids):
            raise ValueError("token ID outside checkpoint vocabulary")
        prefix = "model.embed_tokens"
        return self.backend.dense_embedding(ids, self.shard.tensors[prefix + ".weight"],
                                            **self._weight_args(prefix))

    def logits(self, hidden):
        if self.shard.plan.layer_stop != self.config.num_hidden_layers:
            raise ValueError("only the final pipeline stage computes logits")
        norm = self._norm(hidden, "model.norm")
        if "lm_head.weight" in self.shard.tensors:
            return self._linear(norm, "lm_head")
        if not self.config.tie_word_embeddings:
            raise ValueError("missing untied checkpoint lm_head.weight")
        return self._linear(norm, "model.embed_tokens")

    def _reduce(self, partial, step, layer, subop):
        if self.shard.plan.tp_size == 1:
            return partial
        tag = (step * self.config.num_hidden_layers + layer) * 2 + subop
        request = self.transport.all_reduce_sum(partial, tag, QuantMode.FP32,
                                                ranks=self.tp_ranks, msg_type=MsgType.TP_REDUCE)
        with self._span("bubble_wait", op="tp_reduce", step=step, layer=layer,
                        projection="mlp" if subop else "attention"):
            return request.result(self.timeout)

    def _window(self, layer):
        cfg = self.config
        types = getattr(cfg, "layer_types", None)
        if types is not None:
            if types[layer] not in ("full_attention", "sliding_attention"):
                raise ValueError(f"unsupported Qwen attention layer type {types[layer]!r}")
            return cfg.sliding_window if types[layer] == "sliding_attention" else None
        if getattr(cfg, "use_sliding_window", False) and layer >= getattr(cfg, "max_window_layers", 0):
            return cfg.sliding_window
        return None

    def _tiles(self, local, positions, mask, history, key, value, window):
        cache, be = self.cache, self.backend
        offset = 0

        def visibility(key_positions):
            nonlocal offset
            count = len(key_positions)
            if mask is None:
                visible = be.dense_causal_mask(positions, key_positions)
            else:
                visible = mask[:, offset:offset + count]
            offset += count
            if window is not None:
                visible = be.dense_window_mask(visible, positions, key_positions, window)
            return visible

        for start in range(0, cache.seq_len, cache.block_size):
            k, v, count = cache.read_page(local, start // cache.block_size)
            yield k[:count], v[:count], visibility(range(start, start + count))
        for chunk in history:
            if chunk.position_ids:
                k, v = cache.attention_kv(chunk.keys[local], chunk.values[local], chunk.position_ids)
                yield k, v, visibility(chunk.position_ids)
        if positions:
            k, v = cache.attention_kv(key, value, positions)
            yield k, v, visibility(positions)

    def forward(self, hidden, position_ids, attention_mask=None, *, step_id=0, prior_chunks=()):
        """Compute a chunk against the committed cache and earlier chunks from this forward.

        Supply a boolean [queries, prefix + earlier candidates + queries] mask
        for a tree. A missing mask denotes an ordinary continuation in sequence
        order. The returned layer-major K/V can be committed once all chunks finish.
        """
        be, cfg = self.backend, self.config
        x = be.array(hidden)
        positions = tuple(index(p) for p in position_ids)
        history = tuple(prior_chunks)
        n = len(positions)
        if x.shape != (n, cfg.hidden_size) or be.dtype(x) not in ("float16", "float32"):
            raise ValueError("dense hidden states must be an FP16/FP32 [tokens, hidden_size] matrix")
        start = self.cache.seq_len + sum(len(chunk.position_ids) for chunk in history)
        if any(p < self.cache.seq_len or p >= self.cache.capacity for p in positions):
            raise ValueError("candidate position outside the available cache context")
        if attention_mask is not None:
            mask = be.validate_dense_mask(attention_mask, (n, start + n))
        elif positions != tuple(range(start, start + n)):
            raise ValueError("branching or noncontiguous positions require an explicit attention mask")
        else:
            mask = None
        cos, sin = be.rope_factors(positions, self.inv_freq, self.rope_amplitude)
        keys, values = [], []
        for local, layer in enumerate(self.layers):
            prefix = f"model.layers.{layer}"
            att, mlp = prefix + ".self_attn", prefix + ".mlp"
            with self._span("compute", op="dense_attention", step=step_id, layer=layer):
                norm = self._norm(x, prefix + ".input_layernorm")
                q = self._linear(norm, att + ".q_proj").reshape(n, self.local_q_heads, cfg.head_dim)
                k = self._linear(norm, att + ".k_proj").reshape(n, self.local_kv_heads, cfg.head_dim)
                v = self._linear(norm, att + ".v_proj").reshape(n, self.local_kv_heads, cfg.head_dim)
                if att + ".q_norm.weight" in self.shard.tensors:
                    q = self._norm(q, att + ".q_norm")
                    k = self._norm(k, att + ".k_norm")
                q = be.rotary(q, cos, sin)
                k = be.cast(be.rotary(k, cos, sin), "float16")
                v = be.cast(v, "float16")
                tiles = self._tiles(local, positions, mask, history, k, v, self._window(layer))
                attended = be.paged_attention(q, tiles, self.kv_indices)
                projected = self._linear(attended, att + ".o_proj", bias=False)
                be.eval(projected, k, v)
                keys.append(k)
                values.append(v)
            output = self._reduce(projected, step_id, layer, 0)
            x = be.add(be.cast(x, "float32"), self._bias(output, att + ".o_proj"))
            with self._span("compute", op="dense_mlp", step=step_id, layer=layer):
                norm = self._norm(x, prefix + ".post_attention_layernorm")
                gated = be.swiglu(self._linear(norm, mlp + ".gate_proj"),
                                  self._linear(norm, mlp + ".up_proj"))
                projected = self._linear(gated, mlp + ".down_proj", bias=False)
                be.eval(projected)
            output = self._reduce(projected, step_id, layer, 1)
            x = be.cast(be.add(x, self._bias(output, mlp + ".down_proj")), self.hidden_dtype)
        k, v = be.stack(keys), be.stack(values)
        be.eval(x, k, v)
        return DenseChunk(x, k, v, positions)
