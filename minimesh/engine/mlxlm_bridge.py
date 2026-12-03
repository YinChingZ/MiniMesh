"""A rank-local mlx-lm decoder stage for MiniMesh's PP and tree schedules."""

from contextlib import contextmanager, nullcontext
from operator import index

from minimesh.core.memory_governor import GovernorModel
from minimesh.engine.hybrid_cache import HybridCacheManager
from minimesh.engine.hybrid_dense import DenseChunk
from minimesh.engine.paged_kv import PagedKVCache
from minimesh.engine.safetensors_shard import LazyShardLoader, ShardPlan
from minimesh.engine.speculative_tree import build_tree_attention_mask, supports_joint_chain


class MLXLMShardAdapter:
    """Delegate layer math to locally owned mlx-lm modules with externally managed caches.

    Use from_checkpoint(directory_or_loader, plan, ...) to construct a PP stage.
    HybridPipeline supplies its prefill/verification transactions and its normal
    boundary codec. A test may supply a native_provider(shard) implementing the
    same per-layer functional hidden/KV/state interface on its chosen backend.
    """

    @classmethod
    def from_checkpoint(cls, directory, plan, *, num_blocks, block_size, max_bytes,
                        max_tree_nodes=None, sink_tokens=0, quantize=False,
                        hidden_dtype="float16", transport=None, backend=None, native_provider=None,
                        append_only=False, chain_window=0):
        if not isinstance(plan, ShardPlan) or plan.tp_size != 1 or plan.expert_ids is not None:
            raise ValueError("mlx-lm PP stages require complete layers on one TP lane")
        if hidden_dtype not in ("float16", "bfloat16", "float32", "native"):
            raise ValueError("PP boundary hidden_dtype must be float16, bfloat16, float32 or native")
        if any(isinstance(v, bool) for v in (num_blocks, block_size, max_bytes, max_tree_nodes, sink_tokens)):
            raise ValueError("cache sizes must be integers")
        num_blocks, block_size, max_bytes = index(num_blocks), index(block_size), index(max_bytes)
        sink_tokens = index(sink_tokens)
        if min(num_blocks, block_size) < 1 or max_bytes < 0:
            raise ValueError("expected positive cache geometry and a nonnegative byte budget")
        capacity = num_blocks * block_size
        tree = capacity if max_tree_nodes is None else index(max_tree_nodes)
        if not 0 <= tree <= capacity or not 0 <= sink_tokens <= capacity:
            raise ValueError("tree and sink sizes must fit cache capacity")

        if backend is None and transport is not None:
            backend = transport.backend
        if transport is not None and backend.name != transport.backend.name:
            raise ValueError("the native stage and its transport must use the same backend")
        loader = (directory if isinstance(directory, LazyShardLoader) else
                  LazyShardLoader(directory, backend=backend, model_engine="mlx_lm"))
        if loader.model_engine != "mlx_lm" or (backend is not None and loader.backend.name != backend.name):
            raise ValueError("the prepared loader must use mlx_lm on the requested backend")
        cfg = loader.config
        if not 0 <= plan.layer_start < plan.layer_stop <= cfg.num_hidden_layers:
            raise ValueError("expected a nonempty owned decoder interval")
        loader.audit_schema().require_supported()
        if native_provider is None:
            from minimesh.engine.mlxlm_native import NativeLayerRuntime, require_native_runtime
            require_native_runtime(loader.backend, loader.raw_config)
            native_provider = NativeLayerRuntime
        # No payload I/O or state-array initialization before the bounded cache
        # reservation succeeds. The worker has already admitted total rank memory.
        model = GovernorModel.from_checkpoint(loader, block_size=block_size, required_tokens=capacity,
                                              max_tree_nodes=tree, quantize=quantize, sink_tokens=sink_tokens,
                                              chain_window=chain_window)
        if chain_window and (not append_only or not supports_joint_chain(loader)):
            raise ValueError("joint verification requires native qwen3_5 caches")
        needed = model.native_cache_bytes(plan.layer_start, plan.layer_stop, num_blocks)
        if needed > max_bytes:
            raise MemoryError(f"hybrid cache needs up to {needed} bytes, budget is {max_bytes}")
        if append_only and (tree or quantize or sink_tokens or hidden_dtype != "native" or
                            loader.backend.name != "mlx" or loader.native_activation_dtype not in ("float16", "bfloat16")):
            raise ValueError("append-only PP requires native precision and ordinary unquantized cache")
        shard = loader.load(plan)
        runtime = native_provider(shard)
        layers = range(plan.layer_start, plan.layer_stop)
        if set(runtime.layer_types) != set(layers):
            raise ValueError("native layer ownership does not match the PP shard")
        linear, full = [], []
        for layer in layers:
            kind = runtime.layer_types[layer]
            if kind not in ("full_attention", "sliding_attention", "linear_attention"):
                raise ValueError(f"unsupported native layer type {kind!r} at layer {layer}")
            if (kind == "linear_attention") != (loader.native_layer_types[layer] == "linear_attention"):
                raise ValueError(f"native layer {layer} disagrees with its checkpoint cache type")
            (linear if kind == "linear_attention" else full).append(layer)
        dtype = getattr(runtime, "activation_dtype", "float16")
        hidden_dtype = dtype if hidden_dtype == "native" else hidden_dtype
        kv_dtype = "bfloat16" if hidden_dtype == "bfloat16" else "float16"
        if append_only:
            cache = NativePPCache(runtime, cfg, capacity, chain_window)
            return cls(shard, runtime, cache, transport=transport, hidden_dtype=hidden_dtype)
        pages = (PagedKVCache(len(full), num_blocks, block_size, cfg.num_key_value_heads, cfg.head_dim,
                              max_bytes=max_bytes, max_tree_nodes=tree, quantize=quantize,
                              sink_tokens=sink_tokens, backend=shard.backend, storage_dtype=kv_dtype) if full else None)
        states = {layer: runtime.initial_recurrent_state(layer, dtype=dtype) for layer in linear}
        cache = HybridCacheManager(pages, full, states, capacity=capacity, max_tree_nodes=tree,
                                   backend=shard.backend, hidden_size=cfg.hidden_size, hidden_itemsize=4,
                                   max_bytes=max_bytes)
        return cls(shard, runtime, cache, transport=transport, hidden_dtype=hidden_dtype)

    def __init__(self, shard, runtime, cache, *, transport=None, hidden_dtype="float16"):
        self.shard, self.runtime, self.cache = shard, runtime, cache
        self.config, self.backend = shard.config, shard.backend
        self.transport, self.hidden_dtype = transport, hidden_dtype
        self.pair_sum = None
        self.layers = range(shard.plan.layer_start, shard.plan.layer_stop)
        self._page_indices = {layer: local for local, layer in enumerate(cache.attention_layers)}

    def committed_hidden(self, hidden, positions, mask, *, capture=False):
        cache = self.cache
        count = len(positions)
        if cache.seq_len + count > cache.capacity:
            raise MemoryError("native PP exceeds its admitted cache capacity")
        if (tuple(positions) != tuple(range(cache.seq_len, cache.seq_len + count)) or
                hidden.shape != (count, self.config.hidden_size) or
                self.backend.dtype(hidden) != self.hidden_dtype):
            raise ValueError("native PP requires consecutive positions and native hidden precision")
        if mask is not None:
            expected = self.backend.dense_causal_mask(positions, range(cache.seq_len + count))
            if not self.backend.mask_matches(mask, expected):
                raise ValueError("native PP requires a causal mask")
        x = hidden[None]
        full_mask = "causal" if count > 1 else None
        if capture and len(cache.history) + count > cache.chain_window:
            raise MemoryError("joint verification exceeds admitted checkpoint window")
        history = [[] for _ in range(count)] if capture else None
        for layer, state, linear in cache.blocks:
            if getattr(self, "pair_sum", None) is not None:
                from minimesh.engine.qwen35_tp import tp_block
                x, snapshots = tp_block(self.backend, layer, x, state, self.pair_sum, capture=capture)
                if capture and linear:
                    for row, snapshot in zip(history, snapshots, strict=True):
                        row.append(snapshot)
            elif capture and count > 1:
                x, snapshots = self.backend.qwen35_chain_block(layer, x, state)
                if linear:
                    for row, snapshot in zip(history, snapshots, strict=True):
                        row.append(snapshot)
            else:
                x = layer(x, mask=None if linear else full_mask, cache=state)
                if linear and self.runtime.args.linear_conv_kernel_dim == 1:
                    state[0] = state[0][:, :0, :]
                if capture and linear:
                    history[0].append((state[0], state[1]))
        if capture:
            cache.history.extend(history)
        cache.seq_len += count
        return x[0]

    def _span(self, **args):
        tracer = self.transport.tracer if self.transport is not None else None
        return tracer.span("compute", engine="mlx_lm", **args) if tracer is not None else nullcontext()

    def embed(self, token_ids):
        if self.shard.plan.layer_start != 0:
            raise ValueError("only the first stage owns the embedding")
        ids = tuple(index(i) for i in token_ids)
        if any(not 0 <= i < self.config.vocab_size for i in ids):
            raise ValueError("token outside checkpoint vocabulary")
        return self.runtime.embed(ids)

    def logits(self, hidden):
        if self.shard.plan.layer_stop != self.config.num_hidden_layers:
            raise ValueError("only the final stage owns the language-model head")
        return self.backend.cast(self.runtime.logits(hidden), "float32")

    def chain_logits(self, hidden):
        if len(hidden) == 1:
            return self.logits(hidden)
        runtime = self.runtime
        head = runtime.head if runtime.head is not None else runtime.embedding
        return self.backend.chain_projection(head, runtime.norm(hidden))

    def speculative_transaction(self, mask, positions):
        """Validate exact ancestors and RoPE positions before evaluating any candidate."""
        prefix = self.cache.seq_len
        parents = self.backend.candidate_parents(mask, prefix)
        depths = []
        for p in parents:
            depths.append(0 if p < 0 else depths[p] + 1)
        if tuple(positions) != tuple(prefix + depth for depth in depths):
            raise ValueError("tree positions disagree with the candidate ancestry")
        expected = build_tree_attention_mask(0, parents, backend=self.backend)
        if not self.backend.mask_matches(mask[:, prefix:], expected):
            raise ValueError("every speculative row must see exactly itself and its ancestors")
        return self.cache.speculative_transaction(parents)

    def _linear_sequence(self, layer, state, inputs):
        return self.runtime.linear(layer, inputs, state=state)

    def _linear_token(self, layer, state, row):
        output, state = self.runtime.linear(layer, row[None, :], state=state)
        return output[0], state

    def _native_full(self, layer, hidden, prefix_k, prefix_v, offset):
        pages = self.cache.paged_cache
        options = {"kv_filter": self.cache.attention_kv} if pages.quantize else {}
        if pages.storage_dtype == "bfloat16":
            options["kv_dtype"] = pages.storage_dtype
        out, k, v = self.runtime.full(layer, hidden, prefix_k=prefix_k, prefix_v=prefix_v,
                                      offset=offset, **options)
        shape = (hidden.shape[0], self.config.num_key_value_heads, self.config.head_dim)
        if out.shape != hidden.shape or k.shape != shape or v.shape != shape:
            raise ValueError(f"native attention returned invalid hidden or KV shape at layer {layer}")
        return out, self.backend.cast(k, pages.storage_dtype), self.backend.cast(v, pages.storage_dtype)

    def _branch_full(self, layer, x, positions, prior_chunks, prefix_k, prefix_v):
        """Supply each native attention call with exactly the KV of its logical continuation."""
        be, cache = self.backend, self.cache
        local = self._page_indices[layer]
        prior = []
        for chunk in prior_chunks:
            k, v = cache.attention_kv(chunk.keys[local], chunk.values[local], chunk.position_ids)
            prior.extend((k[j:j+1], v[j:j+1]) for j in range(len(chunk.position_ids)))
        outputs, keys, values = [], [], []
        for i, position in enumerate(positions):
            ancestor = cache.tree_parents[len(prior)]
            path = []
            while ancestor >= 0:
                path.append(ancestor)
                ancestor = cache.tree_parents[ancestor]
            path.reverse()
            if path:
                k = be.concatenate_tokens([prefix_k, *(prior[j][0] for j in path)], axis=0)
                v = be.concatenate_tokens([prefix_v, *(prior[j][1] for j in path)], axis=0)
            else:
                k, v = prefix_k, prefix_v
            out, new_k, new_v = self._native_full(layer, x[i:i+1], k, v, position)
            effective = cache.attention_kv(new_k, new_v, (position,))
            be.eval(out, new_k, new_v, *effective)
            prior.append(effective)
            outputs.append(out)
            keys.append(new_k)
            values.append(new_v)
        return (be.concatenate_rows(outputs), be.concatenate_tokens(keys, axis=0),
                be.concatenate_tokens(values, axis=0))

    def forward(self, hidden, position_ids, attention_mask=None, *, step_id=0, prior_chunks=()):
        be, cache = self.backend, self.cache
        positions = tuple(index(p) for p in position_ids)
        n = len(positions)
        x = be.array(hidden)
        if x.shape != (n, self.config.hidden_size) or be.dtype(x) not in ("float16", "bfloat16", "float32"):
            raise ValueError("native hidden states must be floating [tokens, hidden_size]")
        if not cache.is_speculating:
            prefix = cache.seq_len
            if positions != tuple(range(prefix, prefix + n)) or prior_chunks:
                raise ValueError("committed native forwards must be consecutive continuations")
            if attention_mask is not None:
                expected = be.dense_causal_mask(positions, range(prefix + n))
                if not be.mask_matches(be.validate_dense_mask(attention_mask, expected.shape), expected):
                    raise ValueError("committed native forwards require a causal mask")
        keys, values = [], []
        for layer in self.layers:
            kind = self.runtime.layer_types[layer]
            with self._span(op="mlx_lm_layer", layer=layer, layer_type=kind, step=step_id, rows=n):
                if layer in self._page_indices:
                    prefix_k, prefix_v = cache.read_layer(layer)
                    if cache.is_speculating:
                        x, k, v = self._branch_full(layer, x, positions, prior_chunks, prefix_k, prefix_v)
                    else:
                        x, k, v = self._native_full(layer, x, prefix_k, prefix_v, cache.seq_len)
                    be.eval(k, v)
                    keys.append(k)
                    values.append(v)
                elif cache.is_speculating:
                    x = cache.recurrent_step(layer, x, self._linear_token)
                else:
                    x = cache.recurrent_sequence(layer, x, self._linear_sequence)
                be.eval(x)
        if self.shard.plan.layer_stop < self.config.num_hidden_layers:
            x = be.cast(x, self.hidden_dtype)
        if keys:
            k, v = be.stack(keys), be.stack(values)
        else:
            k = v = be.zeros((0, n, self.config.num_key_value_heads, self.config.head_dim), "float16")
        return DenseChunk(x, k, v, positions)


class NativePPCache:
    """Native Metal state with an optional bounded speculative prefix journal."""

    def __init__(self, runtime, config, capacity, chain_window=0):
        self.chain_window, self.history = chain_window, []
        self.capacity, self.seq_len = capacity, 0
        self.failed = False
        self.blocks = []
        self.attention_layers = []
        for i, layer in runtime.layers.items():
            linear = runtime.layer_types[i] == "linear_attention"
            if linear:
                cache = runtime.bindings.ArraysCache(size=2)
            else:
                self.attention_layers.append(i)
                cache = runtime.bindings.KVCache()
                shape = (1, config.num_key_value_heads, capacity, config.head_dim)
                cache.keys = runtime.backend.zeros(shape, runtime.activation_dtype)
                cache.values = runtime.backend.zeros(shape, runtime.activation_dtype)
            self.blocks.append((layer, cache, linear))

    @contextmanager
    def prefill_transaction(self):
        if self.failed:
            raise RuntimeError("discard failed native PP request before reusing this stage")
        try:
            yield
        except BaseException:
            self.failed = True
            raise

    def evaluation_state(self):
        return [state.state for _, state, _ in self.blocks]

    def reset(self):
        """Reuse the admitted KV storage for an independent unpadded request."""
        for _, state, linear in self.blocks:
            if linear:
                state[0] = state[1] = None
            else:
                state.trim(state.offset)
        self.seq_len = 0
        self.history.clear()

    def commit_chain(self, count, *, keep_lookahead=False):
        """Publish a prefix of evaluated input rows, optionally retaining draft lookahead."""
        count = index(count)
        if not 1 <= count <= len(self.history):
            raise ValueError("commit length outside pending chain")
        if keep_lookahead:
            del self.history[:count]
            return
        trim = len(self.history) - count
        if trim:
            selected = iter(self.history[count - 1])
            for _, cache, linear in self.blocks:
                if linear:
                    cache[0], cache[1] = next(selected)
                else:
                    cache.trim(trim)
            self.seq_len -= trim
        self.history.clear()


class Qwen35MoEEPRunner:
    """Native text decoder with rank-local requests and sparse cross-rank expert calls.

    Ranks enter each forward together with distinct request streams. The caller owns
    its native attention/recurrent caches and reserves one step ID per decoder layer.
    """

    def __init__(self, transport, directory, *, max_local_load_ratio=1.15):
        import json
        from pathlib import Path
        from minimesh.engine.ep_shard import ep_directories, read_rank_manifest, shadow_layout
        from minimesh.engine.mlxlm_native import require_native_runtime
        from minimesh.engine.moe_ep import Qwen35MoEEPLayer

        directory = Path(directory)
        base, shadow = ep_directories(directory)
        config = json.loads((base / "config.json").read_text())
        require_native_runtime(transport.backend, config)
        self.backend = transport.backend
        tc = config["text_config"]
        layouts = shadow_layout(directory, shadow, transport.rank, transport.world_size,
                                              tc["num_hidden_layers"], tc["num_experts"])
        self.placement = read_rank_manifest(base, transport.rank, transport.world_size,
                                            config["text_config"]["num_experts"])
        primary = self.placement.experts_for_rank(transport.rank)
        self.model = transport.backend.load_qwen_ep_model(base, len(primary))
        if shadow:
            if any(p != e % transport.world_size or len(self.placement.owners[e]) != 1
                   for e, p in enumerate(self.placement.primaries)):
                raise ValueError("shadow deltas require uniform primary shards")
            self.backend.bind_qwen_shadows(self.model, directory, [row[transport.rank] for row in shadow["hot"]])
        self.layers = []
        self.max_local_load_ratio = max_local_load_ratio
        for i, block in enumerate(self.model.language_model.layers):
            layer = Qwen35MoEEPLayer(transport, layouts[i] if shadow else self.placement, block.mlp)
            if shadow:
                ids = (*primary, *shadow["hot"][i][transport.rank])
                layer.local_slots = {e: slot for slot, e in enumerate(ids)}
            self.layers.append(layer)

    def make_cache(self):
        return self.model.make_cache()

    def forward_layers(self, hidden, *, step_id, cache=None, depth=None):
        depth = len(self.layers) if depth is None else depth
        if not 1 <= depth <= len(self.layers):
            raise ValueError("depth outside the loaded decoder")
        if cache is not None and len(cache) < depth:
            raise ValueError("one cache entry per executing layer is required")
        for i, block in enumerate(self.model.language_model.layers[:depth]):
            h = self.backend.qwen_attention_residual(block, hidden, cache[i] if cache is not None else None)
            routed = self.layers[i].forward_hidden(block.post_attention_layernorm(h), step_id=step_id+i,
                                                   max_local_load_ratio=self.max_local_load_ratio)
            hidden = self.backend.add(h, routed)
        return hidden

    def forward(self, tokens, *, step_id, cache=None, last_only=False):
        text = self.model.language_model
        hidden = self.forward_layers(text.model.embed_tokens(tokens), step_id=step_id, cache=cache)
        normed = text.model.norm(hidden[:, -1:] if last_only else hidden)
        return text.model.embed_tokens.as_linear(normed) if text.args.tie_word_embeddings else text.lm_head(normed)

    def serve_experts(self, step_id):
        """Participate in every exchange with zero local requests and no attention cache."""
        from minimesh.core.protocol import QuantMode

        args = self.model.language_model.args
        hidden = self.backend.zeros((0, args.hidden_size), "bfloat16")
        ids = self.backend.zeros((0, args.num_experts_per_tok), "int32")
        gates = self.backend.zeros(ids.shape, "bfloat16")
        for i, layer in enumerate(self.layers):
            layer.forward(hidden, ids, gates, step_id=step_id+i, mode=QuantMode.BF16,
                          max_local_load_ratio=self.max_local_load_ratio)

    def activation_histograms(self):
        return [[layer.histogram[e] for e in range(self.placement.num_experts)] for layer in self.layers]
