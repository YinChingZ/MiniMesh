"""One-hop Qwen3.5 TP pairs with a draft or control-only rank at the ring origin."""
import json
from contextlib import ExitStack, nullcontext
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from struct import Struct
from time import monotonic, perf_counter_ns, time

from minimesh.bench.workloads import Prepared, _draft_for, _joint_tail, _ring_fence, _span
from minimesh.core.memory_governor import (
    GovernorModel, RankMemoryPlan, SafeShardPlan, UnsafeShardPlan,
    checkpoint_stage_workspace, full_native_stage_reservation,
)
from minimesh.core.protocol import MsgType, QuantMode
from minimesh.engine.distributed import JointChainChannel, _RoundChannel
from minimesh.engine.hybrid_pipeline import PipelineLayout
from minimesh.engine.mlxlm_bridge import MLXLMShardAdapter, NativePPCache
from minimesh.engine.mlxlm_native import NativeLayerRuntime
from minimesh.engine.qwen35_tp import PairSum
from minimesh.engine.safetensors_shard import LazyShardLoader
from minimesh.transport.pair_socket import PairSocket

_U32 = Struct("<I")
_WARM_WIDTH = 768



def _keepwarm_phase(config):
    phase = config.get("gpu_keepwarm_phase", "all" if config.get("tp_warm_wait") else "off")
    if phase not in ("off", "all", "decode_only"):
        raise ValueError("invalid GPU keep-warm phase")
    return phase


class RingLoader(LazyShardLoader):
    def _owned(self, name, plan):
        if plan.tp_size > 1:
            if name.startswith("model.embed_tokens.") and plan.tp_rank != 0:
                return False
            if name.startswith(("model.norm.", "lm_head.")) and plan.tp_rank != plan.tp_size - 1:
                return False
        return super()._owned(name, plan)


def prepare(net, config, opts, profiles):
    if not config.get("one_hop_ring") or net.backend.name != "mlx" or not opts.prompt_token_ids:
        raise ValueError("TP ring requires MLX, an explicit prompt, and one-hop control")
    loader = RingLoader(config["model_dir"], model_engine="mlx_lm", backend=net.backend)
    cfg = loader.config
    loader.audit_schema().require_supported()
    if (cfg.model_type not in ("qwen3_5", "qwen3_5_text") or cfg.num_experts or cfg.tie_word_embeddings
            or loader.native_activation_dtype != "bfloat16"):
        raise ValueError("TP ring supports dense BF16 Qwen3.5 with an independent output head")
    layout = PipelineLayout(net.world_size, 2, True, config["layer_ranges"])
    draft = None
    draft_weight = draft_work = draft_kv = draft_blocks = 0
    depth = opts.draft_depth if opts.draft_model_dir else 0
    context = len(opts.prompt_token_ids) + max(depth + 1, opts.decode_tokens)
    if max(opts.prompt_token_ids) >= cfg.vocab_size or context > cfg.max_position_embeddings:
        raise ValueError("prompt or decode window exceeds checkpoint")
    if opts.draft_model_dir:
        draft = LazyShardLoader(opts.draft_model_dir, model_engine="mlx_lm", backend=net.backend)
        draft.audit_schema().require_supported()
        if not opts.joint_verify or not opts.ring_joint or draft.config.vocab_size != cfg.vocab_size:
            raise ValueError("TP speculative decoding requires compatible joint verification")
        def vocabulary(directory):
            data = json.loads((Path(directory) / "tokenizer.json").read_bytes())
            return data["model"], data.get("added_tokens")
        if vocabulary(loader.directory) != vocabulary(draft.directory):
            raise ValueError("draft and target tokenizers differ")
        draft_model = GovernorModel.from_checkpoint(draft, required_tokens=context + depth, block_size=32,
                            max_forward_tokens=opts.microbatch_size, microbatch_size=opts.microbatch_size,
                            chain_window=2 * depth + 1)
        draft_weight, draft_work, draft_kv, draft_blocks = full_native_stage_reservation(draft_model)
    # Price shared and endpoint workspace from the complete manifest. Charge
    # weights separately to the lane that actually loads the embedding or head.
    full = LazyShardLoader(loader.directory, model_engine="mlx_lm", backend=net.backend)
    model = GovernorModel.from_checkpoint(full, tp_size=2, required_tokens=context, block_size=32,
                    chain_window=depth + 1, microbatch_size=opts.microbatch_size,
                    max_forward_tokens=max(opts.microbatch_size, depth + 1))
    local = replace(model, num_kv_heads=cfg.num_key_value_heads // 2,
                    native_recurrent_state_bytes=model.native_recurrent_state_bytes // 2)
    blocks = (context + 31) // 32
    ranks = [RankMemoryPlan(0, None, (), draft_weight, draft_work, draft_kv, 0, 0, profiles[0].safe_bytes)]
    for rank in layout.targets:
        plan = layout.shard_plan(rank, cfg.num_hidden_layers)
        weights = sum(loader.resident_tensor_bytes(plan).values())
        work, staging = checkpoint_stage_workspace(model, plan.layer_start, plan.layer_stop)
        # Packed weight import, prefill duplication and read-only logit diagnostics.
        scratch = max(staging, work + 16 * opts.microbatch_size * cfg.hidden_size + 8 * cfg.vocab_size)
        if _keepwarm_phase(config) != "off":
            scratch += 2 * _WARM_WIDTH**2 * 2  # FP16 matrix and one evaluated result
        kv = local.native_cache_bytes(plan.layer_start, plan.layer_stop, blocks)
        ranks.append(RankMemoryPlan(rank, plan, (), weights, scratch, kv, blocks, blocks, profiles[rank].safe_bytes))
    for r, p in zip(ranks, profiles, strict=True):
        if r.total_bytes > r.safe_bytes or p.pressure == "critical":
            raise UnsafeShardPlan(f"{p.hostname} needs {r.as_dict()}, pressure={p.pressure}")
    plan = SafeShardPlan("qwen35_tp_ring", tuple(ranks), layout.layer_ranges)
    manifest = [asdict(opts), plan.as_dict(), loader.checkpoint_metadata(),
                draft.checkpoint_metadata() if draft else None, config.get("teacher_ids"), config.get("oracle_file")]
    signature = sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    return Prepared("qwen35_tp_ring", opts, plan, loader, signature, draft, draft_blocks)


class PairPipeline:
    def __init__(self, net, prep, config):
        self.net, self.timeout = net, prep.options.timeout
        self.left = net.rank % 2 == 1
        self.tail = net.rank == net.world_size - 1
        rank = prep.plan.ranks[net.rank]
        shard = prep.loader.load(rank.shard_plan)
        runtime = NativeLayerRuntime(shard)
        depth = prep.options.draft_depth if prep.draft_loader else 0
        self.cache = NativePPCache(runtime, runtime.args, rank.num_blocks * 32, depth + 1)
        self.stage = MLXLMShardAdapter(shard, runtime, self.cache, transport=net, hidden_dtype="bfloat16")
        peer = net.rank + (1 if self.left else -1)
        addresses = config["tp_addresses"]
        self.link = PairSocket(net, peer, addresses[net.rank], addresses[peer],
                               2 * prep.loader.config.hidden_size * max(prep.options.microbatch_size, depth + 1),
                               self.timeout)
        self.reduce = PairSum(net, peer, self.timeout, self.link)
        self.stage.pair_sum = self.reduce
        self.forward_ns = self.commit_ns = self.commits = 0
        self.warm_matrix = None
        if _keepwarm_phase(config) != "off":
            self.warm_matrix = net.backend.zeros((_WARM_WIDTH, _WARM_WIDTH), "float16")
            net.backend.eval(self.warm_matrix)
        self.warm_during_decode = self.warm_matrix is not None
        self.warm_enabled = _keepwarm_phase(config) == "all"
        self.diagnostics = []
        self.oracle = None
        self.top2_records = None

    def receive(self, peer, step, kind, *, decode):
        future = self.net.recv(peer, step, msg_type=kind)
        deadline = monotonic() + self.timeout
        if decode and self.warm_enabled and self.warm_matrix is not None and not future.done():
            # A long PP bubble drops M4 performance states. Stop immediately
            # after the current small GPU dispatch when the input arrives.
            stop = min(deadline, monotonic() + 0.5)
            with _span(self.net, "bubble_wait", op="gpu_warm_wait", step=step, msg_type=kind.name):
                while not future.done() and monotonic() < stop:
                    self.net.backend.eval(self.net.backend.matmul(self.warm_matrix, self.warm_matrix))
        with _span(self.net, "bubble_wait", op="recv", step=step, msg_type=kind.name):
            return future.result(max(0., deadline - monotonic()))

    def forward(self, ids, rows, step, *, capture=False, score=False):
        net = self.net
        if net.rank == 1:
            hidden = self.stage.embed(ids)
        else:
            hidden = self.receive(net.rank - 1, step, MsgType.PP_ACTIVATION, decode=score and rows <= self.cache.chain_window)
        # The left lane fans out the input. The right lane forwards the reduced output.
        if self.left:
            sent = net.send(hidden, net.rank + 1, step, QuantMode.BF16, msg_type=MsgType.PP_ACTIVATION)
        begin = perf_counter_ns()
        with _span(net, "compute", op="joint_verify" if capture else "pipeline_stage", rows=rows, step=step):
            start = self.cache.seq_len
            output = self.stage.committed_hidden(hidden, range(start, start + rows), None, capture=capture)
            scoring = self.tail and score
            tail_span = _span(net, "compute", op="tail_score", rows=rows, step=step) if scoring else nullcontext()
            with tail_span:
                if scoring:
                    logits = self.stage.chain_logits(output) if capture else self.stage.logits(output[-1:])
                    if self.oracle is not None:
                        reference = self.oracle.read(4 * self.stage.config.vocab_size)
                        self.diagnostics.append(net.backend.compare_logit_row(logits[-1], reference))
                    if self.top2_records is not None:
                        self.top2_records.append(net.backend.top2_logit_record(logits))
                    output = net.backend.greedy_chain_bytes(logits)
                net.backend.eval(output, *self.cache.evaluation_state(), self.cache.history)
        self.forward_ns += perf_counter_ns() - begin
        if self.left:
            sent.result(self.timeout)
        elif not self.tail:
            net.send(output, net.rank + 1, step, QuantMode.BF16, msg_type=MsgType.PP_ACTIVATION).result(self.timeout)
        elif score:
            net.send(output, 0, step, QuantMode.RAW, msg_type=MsgType.PP_LOGITS).result(self.timeout)


class PairChannel(JointChainChannel):
    def __init__(self, net, timeout, capture):
        super().__init__(net, timeout, ring=True)
        self.capture = capture

    def serve(self, pipe, step, depth):
        net, cache = self.net, pipe.cache
        ch = _RoundChannel(net, step, self.timeout)
        request = net.backend.to_bytes(pipe.receive(net.rank - 1, step, MsgType.TREE_PROPOSAL, decode=True), "uint8")
        pipe.warm_enabled = pipe.warm_during_decode
        base, keep, rows = self.header.unpack_from(request)
        length = self.header.size + (4 * rows if net.rank == 1 else 0)
        if (len(request) != length or rows > depth + 1 or base != cache.seq_len - len(cache.history) + keep
                or bool(keep) != bool(cache.history) or keep > len(cache.history)):
            raise ValueError("TP ring commit/base/row count mismatch")
        if not pipe.tail:
            ch.send(net.rank + 1, MsgType.TREE_PROPOSAL, request[:self.header.size]).result(self.timeout)
        if keep:
            begin = perf_counter_ns()
            with _span(net, "kv_prune", op="joint_commit", step=step):
                cache.commit_chain(keep)
            pipe.commit_ns += perf_counter_ns() - begin
            pipe.commits += 1
        if not rows:
            return False
        ids = Struct(f"<{rows}I").unpack_from(request, self.header.size) if net.rank == 1 else ()
        pipe.forward(ids, rows, step, capture=self.capture, score=True)
        return True


def _prefill(net, pipe, draft, opts, prompt):
    width = opts.microbatch_size
    for j, offset in enumerate(range(0, len(prompt), width)):
        ids = prompt[offset:offset + width]
        step = 10000 + j
        ch = _RoundChannel(net, step, opts.timeout)
        fmt = Struct(f"<{len(ids)}I")
        if net.rank == 0:
            ch.send(1, MsgType.DATA, fmt.pack(*ids)).result(opts.timeout)
        else:
            local = fmt.unpack(ch.recv(0, MsgType.DATA)) if net.rank == 1 else ()
            pipe.forward(local, len(ids), step, score=offset + width >= len(prompt))
    if draft:
        with _span(net, "compute", op="draft_prefill"):
            draft.prefill(prompt, width)
    if net.rank == 0:
        return _U32.unpack(ch.recv(net.world_size - 1, MsgType.PP_LOGITS))[0]


def generate(net, config, prep):
    with ExitStack() as resources:
        pipe = PairPipeline(net, prep, config) if net.rank else None
        if pipe:
            resources.callback(pipe.link.close)
        return _request(net, config, prep, pipe)


def _request(net, config, prep, pipe):
    opts, prompt = prep.options, prep.options.prompt_token_ids
    spec = prep.draft_loader is not None
    if spec and config.get("record_top2"):
        raise ValueError("top-two diagnostics require the non-speculative target")
    draft = _draft_for(net, prep, prompt) if spec else None
    channel = PairChannel(net, opts.timeout, capture=spec)
    for _ in range(opts.warmup_spec_rounds):
        if pipe:
            pipe.warm_enabled = _keepwarm_phase(config) == "all"
        first = _prefill(net, pipe, draft, opts, prompt)
        if pipe:
            channel.serve(pipe, 800, opts.draft_depth)
            channel.serve(pipe, 801, opts.draft_depth)
            pipe.cache.reset()
        else:
            candidates = draft.extend(first, opts.draft_depth) if draft else []
            ids = [first, *candidates]
            for send in channel.dispatch(800, len(prompt), 0, ids):
                send.result(opts.timeout)
            channel.predictions(800, len(ids))
            keep = 1 if spec else 0
            for send in channel.dispatch(801, len(prompt) + 1, keep, []):
                send.result(opts.timeout)
            if draft:
                draft.commit(1, first)
                draft.stage.cache.reset()
                draft.inputs.clear()
                draft.predictions.clear()
                draft.confidences.clear()
    _ring_fence(net, opts.timeout)
    emitted, delivered = [], []
    stats = dict(rounds=[], accepted_tokens=0, drafted_tokens=0, prefetch_hits=0, prefetch_misses=0,
                 prefetch_ready_hits=0, verification_rounds=0)
    if draft is not None and config.get("profile_draft_steps"):
        # Time evaluated one-token forwards, including optimistic prefetch work.
        # Warm-up has finished. Prompt chunks have capture=False and are excluded.
        forward = draft.forward
        stats.update(draft_forward_ns=0, draft_forward_tokens=0)

        def timed_forward(ids, *, capture):
            if not capture:
                return forward(ids, capture=False)
            begin = perf_counter_ns()
            result = forward(ids, capture=True)
            stats["draft_forward_ns"] += perf_counter_ns() - begin
            stats["draft_forward_tokens"] += len(ids)
            return result

        draft.forward = timed_forward
    source = config.get("oracle_file")
    teacher = config.get("teacher_ids")
    if teacher is not None and (spec or len(teacher) != opts.decode_tokens):
        raise ValueError("teacher replay needs one baseline token per output position")
    if pipe:
        prev = (pipe.forward_ns, pipe.reduce.elapsed_ns, pipe.reduce.calls)
        pipe.commit_ns = pipe.commits = 0
    stream = Path(source).open("rb") if source and pipe and pipe.tail else nullcontext(None)
    with stream as oracle, _span(net, "compute", op="benchmark_request", case=prep.case):
        if pipe:
            pipe.oracle = oracle
            if pipe.tail and config.get("record_top2"):
                pipe.top2_records = []
        request_utc = time()
        start = perf_counter_ns()
        if pipe:
            pipe.warm_enabled = _keepwarm_phase(config) == "all"
        first = _prefill(net, pipe, draft, opts, prompt)
        if net.rank == 0:
            emitted.append(first)
            delivered.append(perf_counter_ns())
        if spec:
            _joint_tail(net, pipe, opts, prompt, emitted, stats, delivered, draft, channel)
        elif pipe:
            step = 1000
            while channel.serve(pipe, step, 0):
                step += 1
        else:
            for i in range(1, opts.decode_tokens):
                step = 999 + i
                token = teacher[i - 1] if teacher else emitted[-1]
                for send in channel.dispatch(step, len(prompt) + i - 1, 0, [token]):
                    send.result(opts.timeout)
                emitted.extend(channel.predictions(step, 1))
                delivered.append(perf_counter_ns())
            for send in channel.dispatch(999 + opts.decode_tokens, len(prompt) + opts.decode_tokens - 1, 0, []):
                send.result(opts.timeout)
    if pipe:
        stats.update(forward_ns=pipe.forward_ns-prev[0], reduction_ns=pipe.reduce.elapsed_ns-prev[1],
                     reduction_calls=pipe.reduce.calls-prev[2], commit_ns=pipe.commit_ns,
                     commit_count=pipe.commits, diagnostics=pipe.diagnostics, tp_socket=pipe.link.settings())
        if pipe.top2_records is not None:
            stats["top2_logit_records"] = pipe.top2_records
    else:
        stats.update(request_utc=request_utc, generated_token_ids=emitted, generated_tokens=len(emitted),
                     ttft_s=(delivered[0]-start)/1e9, decode_s=(delivered[-1]-delivered[0])/1e9)
    return stats
