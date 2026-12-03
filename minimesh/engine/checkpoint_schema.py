"""Validate decoder equations and storage layouts from safetensors headers alone."""

from dataclasses import dataclass


_FLOATS = {"float16", "bfloat16", "float32"}


@dataclass(frozen=True)
class SchemaAudit:
    unknown: tuple[str, ...]
    missing: tuple[str, ...]
    incompatible: tuple[str, ...]
    ignored: tuple[str, ...]

    @property
    def supported(self):
        return not (self.unknown or self.missing or self.incompatible)

    def require_supported(self):
        if not self.supported:
            details = []
            for key in ("unknown", "missing", "incompatible"):
                values = getattr(self, key)
                if values:
                    details.append(f"{key}: {', '.join(values)}")
            raise ValueError("unsupported checkpoint schema: " + "; ".join(details))


class _DecoderSchema:
    def __init__(self, loader, rows, errors):
        self.loader = loader
        self.cfg = loader.config
        self.names = set(loader._files)
        self.prefixes = set()
        for name in self.names:
            path = name
            while "." in path:
                path = path.rpartition(".")[0]
                if path in self.prefixes:
                    break
                self.prefixes.add(path)
        self.seen = set()
        self.missing = set()
        self.bad = set(errors) | set(self.cfg.unsupported_features)
        self.unindexed = set()
        self.indexed = set()
        for row in rows:
            name = row["canonical_name"]
            expected = loader._files.get(name)
            actual = loader.directory / row["filename"]
            if expected != actual or loader._storage_names.get(name) != row["name"]:
                self.bad.add(f"{row['name']} in {row['filename']} has no matching index entry")
                self.unindexed.add(row["name"])
            else:
                self.indexed.add(name)
        for name in self.names - self.indexed:
            self.bad.add(f"{loader._storage_names[name]} absent from indexed file {loader._files[name].name}")

    def tensor(self, name, shape):
        self.seen.add(name)
        if name not in self.indexed:
            self.missing.add(name)
            return
        try:
            info = self.loader._info(name)
            if info.dtype not in _FLOATS or info.shape != shape:
                self.bad.add(f"{name}: expected floating {shape}, got {info.dtype} {info.shape}")
        except (ValueError, OSError) as exc:
            self.bad.add(str(exc))

    def matrix(self, prefix, shape, *, bias=True, require_bias=False, bare=False):
        name = prefix if bare and prefix in self.names else prefix + ".weight"
        self.seen.add(name)
        if name not in self.indexed:
            self.missing.add(name)
        else:
            try:
                info = self.loader._info(name)
                logical = info.shape
                if name != prefix:
                    for field in ("scales", "biases"):
                        if prefix + "." + field in self.names:
                            self.seen.add(prefix + "." + field)
                    affine = self.loader._quantization(prefix)
                    if affine:
                        logical = (*info.shape[:-1], info.shape[-1] * 32 // affine[1])
                    elif info.dtype not in _FLOATS:
                        self.bad.add(f"{name}: unsupported projection dtype {info.dtype}")
                elif info.dtype not in _FLOATS:
                    self.bad.add(f"{name}: bare projection requires a floating dtype")
                if logical != shape:
                    self.bad.add(f"{name}: expected logical shape {shape}, got {logical}")
            except (ValueError, OSError) as exc:
                self.bad.add(str(exc))
        if bias and (require_bias or (self.loader.model_engine != "mlx_lm" and prefix + ".bias" in self.names)):
            self.tensor(prefix + ".bias", shape[:-1])

    def ffn(self, prefix, width, *, experts=None, allow_fused=False, bare=False):
        axes = () if experts is None else (experts,)
        hidden = self.cfg.hidden_size
        fused = prefix + ".gate_up_proj"
        if allow_fused and (fused in self.prefixes or fused in self.names):
            self.matrix(fused, (*axes, 2 * width, hidden), bare=bare)
        else:
            for projection in ("gate_proj", "up_proj"):
                self.matrix(prefix + "." + projection, (*axes, width, hidden), bare=bare)
        self.matrix(prefix + ".down_proj", (*axes, hidden, width), bare=bare)

    def layer(self, layer):
        c = self.cfg
        base = f"model.layers.{layer}"
        self.tensor(base + ".input_layernorm.weight", (c.hidden_size,))
        self.tensor(base + ".post_attention_layernorm.weight", (c.hidden_size,))
        if self.loader.model_engine == "mlx_lm" and self.loader.native_layer_types[layer] == "linear_attention":
            self.recurrent_attention(base)
        else:
            self.attention(base)
        self.mlp(base, layer)

    def recurrent_attention(self, base):
        hk, hv, dk, dv, kernel = self.loader.native_linear_dims
        hidden = self.cfg.hidden_size
        kw, vw = hk * dk, hv * dv
        channels = 2 * kw + vw
        prefix = base + ".linear_attn."
        if self.cfg.model_type == "qwen3_next":
            inputs = {"in_proj_qkvz": channels + vw, "in_proj_ba": 2 * hv}
        else:
            inputs = {"in_proj_qkv": channels, "in_proj_z": vw, "in_proj_b": hv, "in_proj_a": hv}
        for name, width in inputs.items():
            self.matrix(prefix + name, (width, hidden), bias=False)
        self.matrix(prefix + "out_proj", (hidden, vw), bias=False)
        self.tensor(prefix + "A_log", (hv,))
        self.tensor(prefix + "dt_bias", (hv,))
        self.tensor(prefix + "norm.weight", (dv,))
        name = prefix + "conv1d.weight"
        shape = (channels, kernel, 1)
        if name in self.indexed and self.loader._info(name).shape == (channels, 1, kernel):
            shape = (channels, 1, kernel)
        self.tensor(name, shape)

    def attention(self, base):
        c = self.cfg
        h, d = c.hidden_size, c.head_dim
        delegated = self.loader.model_engine == "mlx_lm"
        gated = delegated and c.model_type.startswith(("qwen3_5", "qwen3_next"))
        att = base + ".self_attn."
        qwidth, kwidth = c.num_attention_heads * d, c.num_key_value_heads * d
        for proj, width in (("q_proj", qwidth * (2 if gated else 1)), ("k_proj", kwidth), ("v_proj", kwidth)):
            self.matrix(att + proj, (width, h), require_bias=c.attention_bias)
        self.matrix(att + "o_proj", (h, qwidth), require_bias=gated and c.attention_bias)
        norm_names = [att + name + ".weight" for name in ("q_norm", "k_norm")]
        if c.use_qk_norm or any(name in self.names for name in norm_names) or (delegated and c.model_type.startswith("qwen3")):
            if c.use_qk_norm is False:
                self.bad.add(f"{base}: Q/K norm weights contradict use_qk_norm=false")
            for name in norm_names:
                self.tensor(name, (d,))

    def mlp(self, base, layer):
        c = self.cfg
        h = c.hidden_size
        native = self.loader.model_engine == "mlx_lm"
        mlp = base + ".mlp"
        if not c.is_moe_layer(layer):
            self.ffn(mlp, c.intermediate_size)
            return
        self.matrix(mlp + ".gate", (c.num_experts, h), bare=not native)
        stacked = mlp + ".switch_mlp"
        hf = mlp + ".experts"
        if stacked in self.prefixes:
            self.ffn(stacked, c.moe_intermediate_size, experts=c.num_experts, allow_fused=True)
        elif any(hf + "." + k in self.prefixes or hf + "." + k in self.names
                 for k in ("gate_up_proj", "up_proj", "gate_proj", "down_proj")):
            self.ffn(hf, c.moe_intermediate_size, experts=c.num_experts, allow_fused=True, bare=True)
        else:
            for expert in range(c.num_experts):
                self.ffn(f"{hf}.{expert}", c.moe_intermediate_size, allow_fused=not native)
            if native:
                # Separate HF experts become one native SwitchLinear per projection.
                # Every expert must share its quantizer and storage dtype for that stack.
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    formats = set()
                    for expert in range(c.num_experts):
                        prefix = f"{hf}.{expert}.{proj}"
                        name = prefix + ".weight"
                        if name in self.indexed:
                            side = prefix + ".scales"
                            formats.add((self.loader._affine.get(prefix), self.loader._info(name).dtype,
                                         self.loader._info(side).dtype if side in self.indexed else None))
                    if len(formats) > 1:
                        self.bad.add(f"{hf}.{proj}: native expert stacks require one storage and quantization format")
        if c.shared_expert_intermediate_size:
            self.ffn(mlp + ".shared_expert", c.shared_expert_intermediate_size, allow_fused=not native)
            gate = mlp + ".shared_expert_gate"
            if gate in self.prefixes or gate in self.names or self.loader.model_engine == "mlx_lm":
                self.matrix(gate, (1, h), bare=not native)

    def run(self):
        c = self.cfg
        self.matrix("model.embed_tokens", (c.vocab_size, c.hidden_size), bias=False)
        rotary = "model.rotary_emb.inv_freq"
        if rotary in self.names:
            if self.loader.model_engine == "mlx_lm":
                self.bad.add(f"{rotary}: pinned native decoder derives frequencies from its configuration")
            scaling = c.rope_scaling or {}
            if scaling.get("rope_type", scaling.get("type", "default")) != "default":
                self.bad.add(f"{rotary}: stored frequencies require default RoPE")
            self.tensor(rotary, (c.head_dim // 2,))
        self.tensor("model.norm.weight", (c.hidden_size,))
        if not c.tie_word_embeddings or ("lm_head" in self.prefixes and self.loader.model_engine != "mlx_lm"):
            self.matrix("lm_head", (c.vocab_size, c.hidden_size))
        for i in range(c.num_hidden_layers):
            self.layer(i)
        unused = self.names - self.seen
        ignored = {name for name in unused if self.loader._text_only
                   and name.startswith(("model.visual.", "visual.", "vision_tower.", "model.vision_tower."))}
        if self.loader.model_engine == "mlx_lm":
            ignored.update(n for n in unused if (c.tie_word_embeddings and n.startswith("lm_head.")) or
                           (c.model_type.startswith(("qwen3_5", "qwen3_next")) and
                            n.startswith(("mtp.", "model.mtp."))))
        unknown = {self.loader._storage_names[name] for name in unused - ignored} | self.unindexed
        return SchemaAudit(tuple(sorted(unknown)), tuple(sorted(self.missing)), tuple(sorted(self.bad)),
                           tuple(sorted(self.loader._storage_names[name] for name in ignored)))


def audit_checkpoint(loader, rows, errors):
    return _DecoderSchema(loader, rows, errors).run()
