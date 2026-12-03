"""Checkpoint-backed Qwen SwiGLU experts and their replicated router."""

from dataclasses import dataclass


def _has_weight(tensors, prefix):
    return prefix + ".weight" in tensors or prefix in tensors


@dataclass(frozen=True)
class _Projection:
    backend: object
    weight: object
    bias: object
    affine: dict

    @classmethod
    def load(cls, shard, prefix, shape, *, expert_row=None):
        """Bind one local matrix, optionally slicing its owned stacked expert axis."""
        tensors = shard.tensors
        def local(name):
            value = tensors[name]
            return value if expert_row is None else value[expert_row]
        name = prefix + ".weight" if prefix + ".weight" in tensors else prefix
        if name not in tensors:
            raise ValueError(f"missing checkpoint projection {prefix}")
        weight = local(name)
        bias = local(prefix + ".bias") if prefix + ".bias" in tensors else None
        quant = shard.quantization(prefix)
        expected = shape
        affine = {}
        if quant is not None:
            group, bits = quant
            if shape[1] % group or shape[1] * bits % 32:
                raise ValueError(f"unaligned packed input width for {prefix}")
            scales, offsets = local(prefix + ".scales"), local(prefix + ".biases")
            if scales.shape != (shape[0], shape[1] // group) or offsets.shape != scales.shape:
                raise ValueError(f"incorrect affine sidecar geometry for {prefix}")
            expected = (shape[0], shape[1] * bits // 32)
            affine = dict(scales=scales, offsets=offsets, quantization=quant)
        if weight.shape != expected or (bias is not None and bias.shape != (shape[0],)):
            raise ValueError(f"incorrect weight or bias geometry for {prefix}")
        if expert_row is not None:
            # Materialize views before a caller hands the bound expert to a rank thread.
            arrays = [weight]
            if bias is not None:
                arrays.append(bias)
            if quant is not None:
                arrays.extend((scales, offsets))
            shard.backend.eval(*arrays)
        return cls(shard.backend, weight, bias, affine)

    def __call__(self, values):
        result = self.backend.dense_linear(values, self.weight, **self.affine)
        if self.bias is not None:
            result = self.backend.add(result, self.backend.cast(self.bias, "float32"))
        return result


class QwenExpertFFN:
    """Compute down(SiLU(gate(x)) * up(x)), including fused gate/up checkpoints."""

    def __init__(self, shard, prefix, width, *, expert_row=None):
        hidden = shard.config.hidden_size
        self.backend = shard.backend
        self.width = width
        self.fused = _has_weight(shard.tensors, prefix + ".gate_up_proj")

        def linear(name, shape):
            return _Projection.load(shard, prefix + "." + name, shape, expert_row=expert_row)
        if self.fused:
            self.gate_up = linear("gate_up_proj", (2 * width, hidden))
        else:
            self.gate = linear("gate_proj", (width, hidden))
            self.up = linear("up_proj", (width, hidden))
        self.down = linear("down_proj", (hidden, width))

    def __call__(self, rows):
        if self.fused:
            values = self.gate_up(rows)
            gate, up = values[..., :self.width], values[..., self.width:]
        else:
            gate, up = self.gate(rows), self.up(rows)
        return self.down(self.backend.swiglu(gate, up))


def load_qwen_experts(shard, layer, expert_ids):
    cfg, plan = shard.config, shard.plan
    if not plan.layer_start <= layer < plan.layer_stop or plan.tp_size != 1:
        raise ValueError("an expert-parallel layer requires complete local expert matrices for its layer")
    if cfg.num_experts < 1 or cfg.hidden_act not in ("silu", "swish"):
        raise ValueError("a Qwen routed layer requires SwiGLU experts")
    owned = tuple(range(cfg.num_experts)) if plan.expert_ids is None else plan.expert_ids
    indices = {expert: i for i, expert in enumerate(owned)}
    if not set(expert_ids) <= indices.keys():
        raise ValueError("checkpoint shard is missing routed experts assigned to this rank")
    base = f"model.layers.{layer}.mlp"
    stacked = next((base + name for name in (".switch_mlp", ".experts")
                    if _has_weight(shard.tensors, base + name + ".down_proj")), None)
    routed = {}
    for expert in expert_ids:
        if stacked is None:
            routed[expert] = QwenExpertFFN(shard, f"{base}.experts.{expert}", cfg.moe_intermediate_size)
        else:
            routed[expert] = QwenExpertFFN(shard, stacked, cfg.moe_intermediate_size,
                                          expert_row=indices[expert])
    router = _Projection.load(shard, base + ".gate", (cfg.num_experts, cfg.hidden_size))
    shared = shared_gate = None
    if cfg.shared_expert_intermediate_size:
        shared = QwenExpertFFN(shard, base + ".shared_expert", cfg.shared_expert_intermediate_size)
    if _has_weight(shard.tensors, base + ".shared_expert_gate"):
        if shared is None:
            raise ValueError("shared expert gate requires a shared expert")
        shared_gate = _Projection.load(shard, base + ".shared_expert_gate", (1, cfg.hidden_size))
    return routed, router, shared, shared_gate
