"""Bind owned PP layers directly to the pinned mlx-lm decoder implementations."""

from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
from importlib import metadata, util
import json
from operator import index
from pathlib import Path
import re


MLX_LM_COMMIT = "8f4dc363b291c2ee3abeece68bf69d4e0c64ed09"
MLX_LM_VERSION = "0.32.0"
# Paths and bytes of Python sources shipped by the pinned distribution.
_SOURCE_DIGEST = "26856733f9840c9ffde27bc785b692147d39e085b1ff1d76136cfb68ee15a83e"
_BLOCKS = {
    "qwen2": ("TransformerBlock", False),
    "qwen2_moe": ("Qwen2MoeDecoderLayer", False),
    "qwen3": ("TransformerBlock", False),
    "qwen3_moe": ("Qwen3MoeDecoderLayer", True),
    "qwen3_next": ("Qwen3NextDecoderLayer", True),
    "qwen3_5": ("DecoderLayer", True),
    "qwen3_5_moe": ("DecoderLayer", True),
}


@lru_cache(maxsize=1)
def check_native_installation():
    """Verify installed package provenance using local files without importing MLX."""
    diagnostic = f"install the mlx-lm source pinned at {MLX_LM_COMMIT}"
    try:
        dist = metadata.distribution("mlx-lm")
    except metadata.PackageNotFoundError as exc:
        raise RuntimeError(f"native inference requires mlx-lm; {diagnostic}") from exc
    if dist.version != MLX_LM_VERSION:
        raise RuntimeError(f"found mlx-lm {dist.version}; {diagnostic}")
    direct = json.loads(dist.read_text("direct_url.json") or "{}")
    commit = direct.get("vcs_info", {}).get("commit_id")
    if commit and commit != MLX_LM_COMMIT:
        raise RuntimeError(f"found mlx-lm commit {commit}; {diagnostic}")
    spec = util.find_spec("mlx_lm")
    if spec is None or not spec.origin:
        raise RuntimeError(f"cannot locate installed mlx-lm source; {diagnostic}")
    root = Path(spec.origin).parent
    digest = sha256()
    # setup.py explicitly lists these packages. Editable installs also contain
    # examples; ordinary wheels contain only Python files in installed packages.
    packages = ("", "models", "quant", "tuner", "tool_parsers", "chat_templates")
    for file in sorted(file for pkg in packages for file in (root / pkg).glob("*.py")):
        name = file.relative_to(root)
        digest.update(name.as_posix().encode() + b"\0" + sha256(file.read_bytes()).digest())
    if digest.hexdigest() != _SOURCE_DIGEST:
        raise RuntimeError(f"installed mlx-lm source differs from the verified decoder; {diagnostic}")
    return {"distribution": "mlx-lm", "version": dist.version, "commit": MLX_LM_COMMIT}


def _family(config):
    family = config.get("text_config", config).get("model_type", config.get("model_type"))
    if family in ("qwen3_5_text", "qwen3_5_moe_text"):
        family = family.removesuffix("_text")
    if family not in _BLOCKS:
        raise ValueError(f"mlx-lm {MLX_LM_VERSION} has no supported native layer for {family!r}")
    return family


def require_native_runtime(backend, raw_config):
    """Validate the native environment and import constructors, before weight admission."""
    family = _family(raw_config)
    if backend.name != "mlx":
        raise ValueError("native mlx-lm execution requires MINIMESH_BACKEND=mlx")
    check_native_installation()
    try:
        # The MoE wrapper imports the same 3.5 text decoder and argument class.
        return backend.native_layer_bindings("qwen3_5" if family == "qwen3_5_moe" else family)
    except (ImportError, OSError) as exc:
        raise RuntimeError(f"cannot import pinned mlx-lm decoder for {family}: {exc}") from exc


_EXPERT = re.compile(r"^mlp\.experts\.(\d+)\.(\w+_proj)\.(weight|scales|biases|bias)$")
_STACKED = re.compile(r"^mlp\.(?:experts|switch_mlp)\.(\w+_proj)(?:\.(weight|scales|biases|bias))?$")
_NORMS = ("input_layernorm.weight", "post_attention_layernorm.weight", "q_norm.weight", "k_norm.weight")


def _local_weights(shard, prefix):
    """Sanitize a local module's leaves, preserving packed words across joins and splits."""
    weights, packed, groups, owned = {}, {}, {}, []
    def put(key, value, quant):
        if key in weights:
            raise ValueError(f"duplicate native leaf {prefix}.{key}")
        weights[key] = value
        if quant is not None:
            packed[key.rpartition(".")[0]] = quant

    for name, value in shard.tensors.items():
        if not name.startswith(prefix + "."):
            continue
        owned.append(name)
        key = name[len(prefix) + 1:]
        base = name.rpartition(".")[0]
        quant = shard.quantization(base)
        if match := _EXPERT.fullmatch(key):
            expert, proj, suffix = match.groups()
            groups.setdefault((proj, suffix), {})[int(expert)] = value, quant
            continue
        if match := _STACKED.fullmatch(key):
            proj, suffix = match.groups()
            suffix = suffix or "weight"
            if proj == "gate_up_proj":
                width = shard.config.moe_intermediate_size
                if value.shape[1] != 2 * width:
                    raise ValueError(f"incorrect fused expert dimensions for {name}")
                put("mlp.switch_mlp.gate_proj." + suffix, value[:, :width], quant)
                put("mlp.switch_mlp.up_proj." + suffix, value[:, width:], quant)
            else:
                put("mlp.switch_mlp." + proj + "." + suffix, value, quant)
            continue
        if key.endswith("conv1d.weight") and value.shape[-1] != 1:
            value = shard.backend.native_conv_weight(value)
        elif shard.native_needs_norm_shift and (key.endswith(_NORMS) or name == "model.norm.weight"):
            value = shard.backend.add(value, 1.0)
        put(key, value, quant)

    for (proj, suffix), experts in groups.items():
        count = shard.config.num_experts
        if set(experts) != set(range(count)):
            raise ValueError(f"native PP layer needs all {count} experts for {prefix}.{proj}")
        formats = {pair[1] for pair in experts.values()}
        if len(formats) != 1:
            raise ValueError(f"native stacked experts require a common quantization format for {proj}")
        joined = shard.backend.stack([experts[i][0] for i in range(count)])
        put("mlp.switch_mlp." + proj + "." + suffix, joined, formats.pop())
    return weights, packed, owned


def _bind(module, shard, prefix):
    weights, packed, owned = _local_weights(shard, prefix)
    for path, (group_size, bits) in packed.items():
        parent, leaf = module, module
        for field in path.split(".") if path else ():
            parent, leaf = leaf, getattr(leaf, field)
        # Match the pinned nn.quantize transformation one leaf at a time. MLX
        # initializers stay lazy. Replace all placeholder parameters before eval.
        converted = leaf.to_quantized(group_size=group_size, bits=bits, mode="affine")
        if path:
            setattr(parent, path.rsplit(".", 1)[-1], converted)
        else:
            module = converted
    try:
        module.load_weights(list(weights.items()), strict=True)
    except (ValueError, KeyError) as exc:
        raise ValueError(f"checkpoint incompatible with native module {prefix}: {exc}") from exc
    module.eval()  # inference mode, including gated_delta's Metal kernel
    shard.backend.eval(*weights.values())
    # Transfer ownership one successfully bound module at a time. Stacked or
    # sanitized tensors replace their source leaves before binding the next
    # block. The adapter retains only shard metadata alongside live modules.
    for name in owned:
        del shard.tensors[name]
    return module


class _PageView:
    """mlx-lm attention cache interface backed by one branch's paged history."""

    def __init__(self, backend, prefix_k, prefix_v, offset, count, kv_filter, kv_dtype):
        self.backend = backend
        self.prefix = (prefix_k, prefix_v)
        self.offset, self.count = offset, count
        self.kv_filter, self.fresh, self.kv_dtype = kv_filter, None, kv_dtype

    def update_and_fetch(self, keys, values):
        be = self.backend
        self.fresh = tuple(be.cast(be.native_kv_rows(v), self.kv_dtype) for v in (keys, values))
        positions = range(self.offset, self.offset + self.count)
        effective = self.kv_filter(*self.fresh, positions) if self.kv_filter else self.fresh
        self.offset += self.count
        return tuple(be.native_kv_window(old, new, like) for old, new, like in
                     zip(self.prefix, effective, (keys, values), strict=True))


class NativeLayerRuntime:
    """Construct just this rank's embedding, decoder layers and output head.

    The full-attention API consumes a contiguous single-branch history.
    Linear layers consume and return both recurrent states without mutating
    committed cache storage. All model calls run the upstream decoder class.
    Construction consumes the input shard's weights. Reload a fresh local
    shard after a failed bind.
    """

    def __init__(self, shard, *, bindings=None, blocks_only=False):
        self.backend, cfg, plan = shard.backend, shard.config, shard.plan
        if plan.expert_ids is not None or (plan.tp_size != 1 and (plan.tp_size != 2 or cfg.num_experts
                or _family(shard.raw_config) != "qwen3_5")):
            raise ValueError("native mlx-lm layers require whole-layer pipeline shards")
        raw = shard.raw_config
        self.family = _family(raw)
        self.bindings = bindings if bindings is not None else require_native_runtime(shard.backend, raw)
        nn, model = self.bindings.nn, self.bindings.model
        text = deepcopy(raw.get("text_config", raw))
        cls = model.TextModelArgs if self.family.startswith("qwen3_5") else model.ModelArgs
        # Some standard HF configs leave derived dimensions/defaults implicit.
        for key in ("head_dim", "mlp_only_layers", "decoder_sparse_step", "rope_theta",
                    "max_position_embeddings", "norm_topk_prob", "tie_word_embeddings"):
            if hasattr(cfg, key):
                text.setdefault(key, getattr(cfg, key))
        if plan.tp_size > 1:
            for field in ("num_attention_heads", "num_key_value_heads", "linear_num_key_heads",
                          "linear_num_value_heads", "intermediate_size"):
                if text[field] % plan.tp_size:
                    raise ValueError(f"{field} cannot be divided evenly between TP lanes")
                text[field] //= plan.tp_size
        self.args = cls.from_dict(text)
        self.activation_dtype = shard.native_activation_dtype
        self.layers, self.layer_types = {}, {}
        name, indexed = _BLOCKS[self.family]
        block_class = getattr(model, name)
        for i in range(plan.layer_start, plan.layer_stop):
            block = block_class(self.args, i) if indexed else block_class(self.args)
            kind = "linear_attention" if getattr(block, "is_linear", False) else "full_attention"
            layout = text.get("layer_types")
            if layout is not None and layout[i] != kind:
                raise ValueError(f"checkpoint layer {i} is {layout[i]}; native {self.family} constructs {kind}")
            self.layer_types[i] = kind
            self.layers[i] = _bind(block, shard, f"model.layers.{i}")
            if (plan.tp_size == 2 and cfg.hidden_size == 5120 and cfg.head_dim == 256
                    and cfg.num_attention_heads == 24 and cfg.num_key_value_heads == 4
                    and getattr(block.mlp.up_proj, "bits", None) == 8):
                self.backend.match_q8_prefill_columns(block)
        self.embedding = self.norm = self.head = None
        if blocks_only:
            return
        last = plan.layer_stop == cfg.num_hidden_layers
        owns_embed = plan.tp_rank == 0 or "model.embed_tokens.weight" in shard.tensors
        owns_head = plan.tp_rank == plan.tp_size - 1 or "model.norm.weight" in shard.tensors
        if (plan.layer_start == 0 or (last and cfg.tie_word_embeddings)) and owns_embed:
            self.embedding = _bind(nn.Embedding(cfg.vocab_size, cfg.hidden_size), shard, "model.embed_tokens")
        if last and owns_head:
            self.norm = _bind(nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps), shard, "model.norm")
            if not cfg.tie_word_embeddings:
                self.head = _bind(nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False), shard, "lm_head")

    def embed(self, token_ids):
        if self.embedding is None:
            raise ValueError("native embedding is not resident on this stage")
        return self.embedding(self.backend.array(token_ids, "int32"))

    def logits(self, hidden):
        if self.norm is None:
            raise ValueError("native output head is not resident on this stage")
        h = self.norm(self.backend.cast(hidden, self.activation_dtype))
        y = self.head(h) if self.head is not None else self.embedding.as_linear(h)
        return self.backend.cast(y, "float32")

    def full(self, layer, hidden, *, prefix_k, prefix_v, offset, mask=None, kv_filter=None,
             kv_dtype="float16"):
        offset = index(offset)
        if self.layer_types[layer] != "full_attention":
            raise ValueError(f"native layer {layer} requires a recurrent state")
        if offset < 0 or any((p.shape[0] if p is not None else 0) != offset for p in (prefix_k, prefix_v)):
            raise ValueError("native RoPE offset must equal the branch prefix length")
        count = hidden.shape[0]
        if mask is None and count > 1:
            if self.backend.name == "mlx" and self.family.startswith("qwen3_5"):
                # Match the pinned model's ordinary KVCache.make_mask fast path.
                mask = "causal"
            else:
                mask = self.backend.dense_causal_mask(range(offset, offset + count), range(offset + count))
        view = _PageView(self.backend, prefix_k, prefix_v, offset, count, kv_filter, kv_dtype)
        x = self.backend.cast(hidden, self.activation_dtype)
        y = self.layers[layer](x[None], mask=mask, cache=view)[0]
        if view.fresh is None:
            raise RuntimeError(f"native attention layer {layer} did not supply KV rows")
        return y, *view.fresh

    def initial_recurrent_state(self, layer, dtype=None):
        if self.layer_types[layer] != "linear_attention":
            raise ValueError(f"native layer {layer} requires paged KV")
        args = self.args
        heads_k, heads_v = args.linear_num_key_heads, args.linear_num_value_heads
        dim_k, dim_v = args.linear_key_head_dim, args.linear_value_head_dim
        conv_dim = 2 * heads_k * dim_k + heads_v * dim_v
        return (self.backend.zeros((1, args.linear_conv_kernel_dim - 1, conv_dim), dtype or self.activation_dtype),
                self.backend.zeros((1, heads_v, dim_v, dim_k), "float32"))

    def linear(self, layer, hidden, *, state):
        if self.layer_types[layer] != "linear_attention" or len(state) != 2:
            raise ValueError("native recurrent layer needs both convolution history and delta state")
        cache = self.bindings.ArraysCache(size=2)
        cache[0], cache[1] = state
        x = self.backend.cast(hidden, self.activation_dtype)
        y = self.layers[layer](x[None], mask=None, cache=cache)[0]
        # The pinned convolution's -0 slice retains all prior inputs for a
        # size-one kernel. Its exact history is empty between invocations.
        conv = cache[0][:, :0, :] if self.args.linear_conv_kernel_dim == 1 else cache[0]
        return y, (conv, cache[1])
