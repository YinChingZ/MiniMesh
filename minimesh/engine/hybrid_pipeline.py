"""Pipeline schedules for Qwen target ranks on the persistent MiniMesh transport."""

from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
from operator import index

from minimesh.core.protocol import MsgType, QuantMode, WirePolicy
from minimesh.engine.hybrid_dense import DenseStage
from minimesh.engine.paged_kv import PagedKVCache
from minimesh.engine.safetensors_shard import LazyShardLoader, ShardPlan
from minimesh.transport.base import validate_world


@dataclass(frozen=True)
class PipelineLayout:
    """Contiguous TP groups in forward order, optionally reserving rank 0 for drafting."""

    world_size: int
    tp_size: int = 1
    draft: bool = False
    layer_ranges: tuple | None = None

    def __post_init__(self):
        validate_world(index(self.world_size))
        if type(self.tp_size) is not int or self.tp_size not in (1, 2) or type(self.draft) is not bool:
            raise ValueError("use tp_size=1 or 2 and a boolean draft flag")
        if len(self.targets) % self.tp_size:
            raise ValueError("the number of target ranks must be divisible by tp_size")
        if self.layer_ranges is not None:
            try:
                pairs = tuple(tuple(pair) for pair in self.layer_ranges)
                if any(isinstance(bound, bool) for pair in pairs for bound in pair):
                    raise ValueError("layer range boundaries must be integers")
                spans = tuple(tuple(index(bound) for bound in pair) for pair in pairs)
            except TypeError as exc:
                raise ValueError("expected pairs of integer layer range boundaries") from exc
            cursor = 0
            if len(spans) != self.pp_size:
                raise ValueError("expected one layer range per pipeline stage")
            for span in spans:
                if len(span) != 2 or span[0] != cursor or span[1] <= cursor:
                    raise ValueError("layer ranges must cover one nonempty contiguous interval per stage")
                cursor = span[1]
            object.__setattr__(self, "layer_ranges", spans)

    @property
    def targets(self):
        return range(int(self.draft), self.world_size)

    @property
    def pp_size(self):
        return len(self.targets) // self.tp_size

    def coordinates(self, rank):
        if rank not in self.targets:
            raise ValueError(f"rank {rank} is outside the target pipeline")
        return divmod(rank - self.targets.start, self.tp_size)

    def tp_group(self, rank):
        stage, _ = self.coordinates(rank)
        start = self.targets.start + stage * self.tp_size
        return tuple(range(start, start + self.tp_size))

    def shard_plan(self, rank, num_layers):
        stage, lane = self.coordinates(rank)
        if self.layer_ranges is not None:
            if self.layer_ranges[-1][1] != index(num_layers):
                raise ValueError("layer ranges must cover every model layer")
            start, stop = self.layer_ranges[stage]
            return ShardPlan(start, stop, lane, self.tp_size)
        width, extra = divmod(index(num_layers), self.pp_size)
        if width < 1:
            raise ValueError("each pipeline stage needs at least one transformer layer")
        start = stage * width + min(stage, extra)
        return ShardPlan(start, start + width + (stage < extra), lane, self.tp_size)


class HybridPipeline:
    """One local PP stage/lane, shared by sequential, prefill and tree requests.

    All target ranks enter forward with identical tokens, mask, options and step.
    The first target receives the logits in input row order. Each committed prefill
    chunk becomes visible to subsequent chunks under the same local transaction.
    Tree chunks keep branch K/V separate until the whole candidate tree is staged.
    """

    def __init__(self, transport, layout, stage, *, timeout=30.0):
        self.transport, self.layout, self.stage = transport, layout, stage
        self.stage_id, self.lane = layout.coordinates(transport.rank)
        expected = layout.shard_plan(transport.rank, stage.config.num_hidden_layers)
        if transport.world_size != layout.world_size or stage.shard.plan != expected:
            raise ValueError("transport, layer ownership and pipeline layout disagree")
        if layout.tp_size > 1 and tuple(stage.tp_ranks) != layout.tp_group(transport.rank):
            raise ValueError("the model and pipeline must use the same TP group")
        self.backend, self.cache = stage.backend, stage.cache
        self.greedy_gaps = None
        self.observe_last_logits = None
        self.native_pp = hasattr(self.cache, "evaluation_state")
        self.layer_types = sorted(set(stage.runtime.layer_types.values())) if self.native_pp else []
        self.timeout = timeout

    @classmethod
    def from_checkpoint(cls, transport, layout, directory, *, num_blocks, block_size,
                        max_bytes, max_tree_nodes=None, sink_tokens=0, quantize=False,
                        hidden_dtype="float16", timeout=30.0, model_engine="minimesh",
                        native_provider=None):
        """Load only this target's weights and allocate its share of the KV heads."""
        if model_engine not in ("minimesh", "mlx_lm"):
            raise ValueError("expected model_engine='minimesh' or 'mlx_lm'")
        if native_provider is not None and model_engine != "mlx_lm":
            raise ValueError("a native provider requires model_engine='mlx_lm'")
        loader = LazyShardLoader(directory, backend=transport.backend, model_engine=model_engine)
        cfg = loader.config
        plan = layout.shard_plan(transport.rank, cfg.num_hidden_layers)
        if model_engine == "mlx_lm":
            from minimesh.engine.mlxlm_bridge import MLXLMShardAdapter
            stage = MLXLMShardAdapter.from_checkpoint(loader, plan, transport=transport,
                                                      num_blocks=num_blocks, block_size=block_size,
                                                      max_bytes=max_bytes, max_tree_nodes=max_tree_nodes,
                                                      sink_tokens=sink_tokens, quantize=quantize,
                                                      hidden_dtype=hidden_dtype, native_provider=native_provider)
            return cls(transport, layout, stage, timeout=timeout)
        shard = loader.load(plan)
        # GQA may replicate an individual KV head when the TP group is wider.
        heads = max(1, cfg.num_key_value_heads // layout.tp_size)
        cache = PagedKVCache(plan.layer_stop - plan.layer_start, num_blocks, block_size,
                             heads, cfg.head_dim, max_bytes=max_bytes, backend=transport.backend,
                             max_tree_nodes=max_tree_nodes, sink_tokens=sink_tokens, quantize=quantize)
        stage = DenseStage(shard, cache, transport=transport, tp_ranks=layout.tp_group(transport.rank),
                           hidden_dtype=hidden_dtype, timeout=timeout)
        return cls(transport, layout, stage, timeout=timeout)

    def _span(self, name, op, step, microbatch):
        tracer = self.transport.tracer
        if tracer is None:
            return nullcontext()
        details = {"layer_types": self.layer_types} if self.native_pp and op == "pipeline_stage" else {}
        return tracer.span(name, op=op, step=step, microbatch=microbatch, **details,
                           stage=self.stage_id, lane=self.lane)

    def _wait(self, future, op, step, microbatch):
        with self._span("bubble_wait", op, step, microbatch):
            return future.result(self.timeout)

    def forward(self, token_ids, position_ids=None, attention_mask=None, *, step_id,
                microbatch_size=None, overlap=True, speculative=False, wire_mode=WirePolicy.ADAPTIVE,
                last_logits_only=False, greedy_only=False, tail_output=False):
        """Select the activation codec independently for each microbatch send.

        A two-slot send queue overlaps the previous immutable activation with
        current computation. For the serial baseline the first target waits for
        the final stage's logits before it injects another microbatch. TP sums
        and returned logits are always FP32. With tail_output, the tail retains
        the prefill logits for direct feedback to the draft.
        """
        count = len(token_ids)
        width = index(microbatch_size) if microbatch_size is not None else max(1, count)
        if width < 1:
            raise ValueError("microbatch_size must be positive")
        chunks = (count + width - 1) // width
        step_id = index(step_id)
        last_tag = (step_id << 16) + chunks - 1
        if step_id < 0 or chunks > 2**16 or (last_tag + 1) * 2 * self.stage.config.num_hidden_layers > 2**64:
            raise ValueError("step or microbatch count exceeds the transport tag range")
        if wire_mode not in (QuantMode.FP16, QuantMode.BF16, QuantMode.INT8, QuantMode.INT4, QuantMode.FP32, WirePolicy.ADAPTIVE):
            raise ValueError("expected a floating point pipeline wire mode")
        if tail_output and (not overlap or not last_logits_only or speculative):
            raise ValueError("tail-local output requires overlapping last-only prefill")
        if speculative and last_logits_only:
            raise ValueError("tree verification requires logits for every candidate")
        if greedy_only and (count != 1 or speculative or last_logits_only):
            raise ValueError("compact greedy feedback requires one committed decode token")
        if self.native_pp and speculative:
            raise ValueError("append-only native PP cannot stage speculative tokens")
        cache = self.cache
        with cache.round_lock if speculative else cache.prefill_transaction():
            prefix = cache.seq_len
            if speculative:
                cache.check_speculative_capacity(count)
                if count and position_ids is None:
                    raise ValueError("speculative candidates require their tree position IDs")
            elif prefix + count > cache.capacity:
                raise MemoryError("prefill exceeds the local KV capacity")
            positions = range(prefix, prefix + count) if position_ids is None else position_ids
            if len(positions) != count:
                raise ValueError("provide one logical position per input token")
            if attention_mask is not None:
                attention_mask = self.backend.validate_dense_mask(attention_mask, (count, prefix + count))
            elif speculative:
                raise ValueError("speculative candidates require an explicit tree attention mask")
            open_tree = getattr(self.stage, "speculative_transaction", None) if speculative else None
            with open_tree(attention_mask, positions) if open_tree else nullcontext():
                if not count:
                    if speculative:
                        empty = self.backend.zeros((cache.num_layers, 0, cache.num_kv_heads, cache.head_dim),
                                                   "float16")
                        cache.append_speculative(empty, empty)
                    output_rank = (self.layout.targets.stop - self.layout.tp_size if tail_output
                                   else self.layout.targets.start)
                    if self.transport.rank == output_rank:
                        return self.backend.zeros((0, self.stage.config.vocab_size))
                    return None
                return self._run_chunks(token_ids, positions, attention_mask, prefix, step_id, width,
                                        overlap, speculative, wire_mode, last_logits_only, greedy_only, tail_output)

    def _run_chunks(self, tokens, positions, mask, prefix, step, width, overlap, speculative, mode, last_logits_only, greedy_only, tail_output):
        net, layout, stage = self.transport, self.layout, self.stage
        leader = layout.targets.start
        last = leader + (layout.pp_size - 1) * layout.tp_size
        receiver = last if tail_output else leader
        ingress = self.stage_id == 0
        egress = self.stage_id == layout.pp_size - 1
        writes, replies, logits, history = deque(), deque(), [], []

        for i, start in enumerate(range(0, len(tokens), width)):
            stop = min(start + width, len(tokens))
            tag = (step << 16) | i
            if len(writes) == 2:
                batch, sent = writes.popleft()
                self._wait(sent, "pp_send", step, batch)
            if net.rank == receiver and receiver != last:
                replies.append((i, net.recv(last, tag, msg_type=MsgType.PP_LOGITS)))
            if not ingress:
                hidden = self._wait(net.recv(net.rank - layout.tp_size, tag, msg_type=MsgType.PP_ACTIVATION),
                                    "pp_recv", step, i)
            with self._span("compute", "pipeline_stage", step, i):
                if ingress:
                    hidden = stage.embed(tokens[start:stop])
                visible = mask[start:stop, :prefix + stop] if mask is not None else None
                if self.native_pp:
                    output = stage.committed_hidden(hidden, positions[start:stop], visible)
                else:
                    chunk = stage.forward(hidden, positions[start:stop], visible, step_id=tag, prior_chunks=history)
                    output = chunk.hidden
                if net.rank == last:
                    if not last_logits_only:
                        output = stage.logits(output)
                    elif stop == len(tokens):
                        output = stage.logits(output[-1:])
                    else:
                        # Empty FP32 reply preserves the serial schedule's microbatch fence.
                        output = self.backend.zeros((0, stage.config.vocab_size))
                if net.rank == last and stop == len(tokens) and self.observe_last_logits is not None:
                    self.observe_last_logits(output)
                if net.rank == last and self.greedy_gaps is not None and stop == len(tokens):
                    self.greedy_gaps.append(self.backend.logit_gap(output[-1:]))
                if greedy_only and net.rank == last:
                    output = self.backend.greedy_token_bytes(output)
                if self.native_pp:
                    self.backend.eval(output, *self.cache.evaluation_state())
                else:
                    self.backend.eval(output)
            if not egress:
                writes.append((i, net.send(output, net.rank + layout.tp_size, tag, mode,
                                           msg_type=MsgType.PP_ACTIVATION)))
            elif net.rank == last:
                if receiver == last:
                    logits.append(output)
                else:
                    writes.append((i, net.send(output, receiver, tag, QuantMode.RAW if greedy_only else QuantMode.FP32, msg_type=MsgType.PP_LOGITS)))
            if speculative:
                history.append(chunk.kv_history())
            elif not self.native_pp:
                self.cache.append(chunk.keys, chunk.values)
            if not overlap:
                if writes:
                    batch, sent = writes.popleft()
                    self._wait(sent, "pp_send", step, batch)
                if replies:
                    batch, reply = replies.popleft()
                    logits.append(self._wait(reply, "pp_logits", step, batch))

        for batch, sent in writes:
            self._wait(sent, "pp_send", step, batch)
        for batch, reply in replies:
            logits.append(self._wait(reply, "pp_logits", step, batch))
        if speculative:
            keys = self.backend.concatenate_tokens([chunk.keys for chunk in history])
            values = self.backend.concatenate_tokens([chunk.values for chunk in history])
            self.cache.append_speculative(keys, values)
        if net.rank == receiver:
            if greedy_only:
                return int.from_bytes(self.backend.to_bytes(logits[0], "uint8"), "little")
            if len(logits) == 1:
                return logits[0]
            result = self.backend.concatenate_rows(logits)
            self.backend.eval(result)
            return result
        return None
