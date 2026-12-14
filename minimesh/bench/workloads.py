"""Measured rank-local workloads. Only LM generation produces TTFT and decode rates."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from json import dumps
from math import isfinite
from operator import index
from pathlib import Path
from struct import Struct
from time import perf_counter_ns

from minimesh.bench import DENSE_CASES, EP_CASES
from minimesh.core.memory_governor import GovernorModel, compute_safe_shard_plan, full_native_stage_reservation
from minimesh.core.protocol import MsgType, QuantMode, WirePolicy
from minimesh.engine.async_speculator import AsyncSpeculator
from minimesh.engine.distributed import JointChainChannel, TreeSession, flush_tree_round, run_tree_round
from minimesh.engine.expert_placement import ExpertPlacementPlanner
from minimesh.engine.hybrid_dense import DenseStage
from minimesh.engine.hybrid_pipeline import HybridPipeline, PipelineLayout
from minimesh.engine.moe_ep import DenseExpertFFN, DistributedMoELayer
from minimesh.engine.paged_kv import PagedKVCache
from minimesh.engine.neural_draft import NeuralDraft
from minimesh.engine.joint_draft import JointDraft
from minimesh.engine.safetensors_shard import LazyShardLoader, ShardPlan
from minimesh.engine.speculative_tree import DraftConfidence, TokenTree, VerificationResult, supports_joint_chain, verify_greedy_chain


EP_EXPERTS, _WIDTH, _TOP_K = 64, 32, 4
_BLOCK, _TREE_NODES = 32, 6
_TOKEN = Struct("<I")


@dataclass(frozen=True)
class Options:
    prompt_length: int
    decode_tokens: int
    microbatch_size: int
    moe_tokens_per_rank: int
    seed: int
    timeout: float
    moe_hidden_width: int
    expert_intermediate_size: int
    ep_pairs: int
    ep_warmups: int
    ep_routing: str
    model_engine: str
    prompt_token_ids: tuple[int, ...] | None
    logits_output: str | None
    native_precision: str
    prefill_last_only: bool
    draft_model_dir: str | None
    draft_depth: int
    joint_verify: bool
    confidence: DraftConfidence | None = None
    ring_joint: bool = False
    warmup_spec_rounds: int = 0

    @classmethod
    def parse(cls, config):
        def integer(key, default):
            value = config.get(key, default)
            if isinstance(value, bool):
                raise ValueError(f"{key} must be an integer")
            return index(value)
        width = integer("moe_hidden_width", _WIDTH)
        intermediate = width if config.get("expert_intermediate_size") is None else integer("expert_intermediate_size", width)
        raw_prompt = config.get("prompt_token_ids")
        prompt = None if raw_prompt is None else tuple(index(token) for token in raw_prompt)
        if prompt is not None and (not prompt or any(token < 0 for token in prompt)):
            raise ValueError("prompt_token_ids must contain nonnegative token IDs")
        logits_output = config.get("logits_output")
        if logits_output is not None and (not isinstance(logits_output, str) or not Path(logits_output).is_absolute()):
            raise ValueError("logits_output must be an absolute file path")
        native_precision = config.get("native_precision", "native")
        if native_precision not in ("native", "float16"):
            raise ValueError("native_precision must be native or float16")
        last_only = config.get("prefill_last_only", False)
        draft_dir = config.get("draft_model_dir")
        depth = integer("draft_depth", 4)
        adaptive = config.get("adaptive_k", False)
        if not isinstance(adaptive, bool):
            raise ValueError("adaptive_k must be boolean")
        policy = None
        if adaptive or any(k in config for k in ("draft_conf_threshold", "min_draft_k", "max_draft_k")):
            policy = DraftConfidence(config.get("draft_conf_threshold", 0.55),
                                     integer("min_draft_k", 1), integer("max_draft_k", 6))
            depth = policy.max_k
        if not isinstance(config.get("ring_joint", False), bool):
            raise ValueError("ring_joint must be boolean")
        if not isinstance(config.get("joint_verify", False), bool):
            raise ValueError("joint_verify must be boolean")
        if not isinstance(last_only, bool) or not 1 <= depth <= _TREE_NODES:
            raise ValueError("invalid prefill_last_only or draft_depth")
        if draft_dir is not None and (not isinstance(draft_dir, str) or not Path(draft_dir).is_absolute()):
            raise ValueError("draft_model_dir must be an absolute path")
        options = cls(len(prompt) if prompt is not None else integer("prompt_length", 256), integer("decode_tokens", 10),
                      integer("microbatch_size", 128), integer("moe_tokens_per_rank", 32),
                      integer("seed", 5), float(config.get("timeout", 120)),
                      width, intermediate, integer("ep_pairs", 0),
                      integer("ep_warmups", 2), config.get("ep_routing", "dynamic"),
                      config.get("model_engine", "minimesh"), prompt, logits_output,
                      native_precision, last_only, draft_dir, depth, config.get("joint_verify", policy is not None), policy, config.get("ring_joint", False),
                      integer("warmup_spec_rounds", 0))
        if options.warmup_spec_rounds < 0:
            raise ValueError("warmup_spec_rounds must be nonnegative")
        if min(options.prompt_length, options.decode_tokens, options.microbatch_size,
               options.moe_tokens_per_rank, options.moe_hidden_width, options.expert_intermediate_size) < 1 or not isfinite(options.timeout) or options.timeout <= 0:
            raise ValueError("positive benchmark sizes and a finite positive timeout are required")
        if options.ep_routing not in ("dynamic", "agreed") or min(options.ep_pairs, options.ep_warmups) < 0:
            raise ValueError("invalid EP routing or repetition settings")
        if options.model_engine not in ("minimesh", "mlx_lm"):
            raise ValueError("model_engine must be minimesh or mlx_lm")
        return options


@dataclass(frozen=True)
class Prepared:
    case: str
    options: Options
    plan: object
    loader: LazyShardLoader | None
    signature: str
    draft_loader: LazyShardLoader | None = None
    draft_blocks: int = 0


def _routes(rank, token, options):
    hot = (token + rank + options.seed) % _TOP_K
    cold = _TOP_K + (rank * options.moe_tokens_per_rank + token + options.seed) % (EP_EXPERTS - _TOP_K)
    return (hot, (hot + 1) % _TOP_K, (hot + 2) % _TOP_K, cold)


def prepare_workload(net, config, case, node_profiles):
    """Construct a header-only memory plan before allocating weights, KV or activations."""
    if len(node_profiles) != net.world_size:
        raise ValueError("one memory profile per participating rank is required")
    opts = Options.parse(config)
    if case == "qwen35_tp_ring":
        from minimesh.bench.tp_ring import prepare
        return prepare(net, config, opts, node_profiles)
    if case == "ep_qwen35_moe":
        from minimesh.bench.qwen_ep import plan_request
        plan, signature = plan_request(net, Path(config["model_dir"]), opts, node_profiles,
                                       config.get("max_local_load_ratio", 1.15), config.get("ep_single_request", False))
        return Prepared(case, opts, plan, None, signature)
    loader = draft_loader = None
    draft_blocks = 0
    if opts.ring_joint and (case != "speculative" or not opts.joint_verify):
        raise ValueError("ring_joint requires joint speculative verification")
    if opts.warmup_spec_rounds and (case != "speculative" or not opts.draft_model_dir):
        raise ValueError("speculative warmup requires a joint neural draft")
    if opts.confidence and (not opts.joint_verify or case != "speculative"):
        raise ValueError("adaptive drafting requires joint speculative verification")
    if opts.joint_verify and (not opts.draft_model_dir or not opts.prefill_last_only or opts.logits_output
                              or opts.native_precision != "native"):
        raise ValueError("joint verification needs a native neural draft and last-only greedy prefill")
    if opts.draft_model_dir is not None and (case != "speculative" or opts.model_engine != "mlx_lm"):
        raise ValueError("a neural draft requires the speculative case with mlx_lm")
    if case in EP_CASES:
        histogram = [0] * EP_EXPERTS
        for rank in range(net.world_size):
            for row in range(opts.moe_tokens_per_rank):
                for expert in _routes(rank, row, opts):
                    histogram[expert] += 1
        # Worst case: a single destination receives the entire fleet's multicast rows.
        routed = net.world_size * opts.moe_tokens_per_rank * _TOP_K
        scratch = routed * (max(opts.moe_hidden_width, opts.expert_intermediate_size) * 32 + 64) + 128 * 1024
        model = GovernorModel.for_experts(EP_EXPERTS, 8 * opts.moe_hidden_width * opts.expert_intermediate_size, routing_histogram=histogram,
                                          top_h=_TOP_K, activation_scratch_bytes=scratch)
    elif case in DENSE_CASES:
        loader = LazyShardLoader(config["model_dir"], backend=net.backend, model_engine=opts.model_engine)
        cfg = loader.config
        loader.audit_schema().require_supported()
        if opts.model_engine == "mlx_lm":
            if net.backend.name != "mlx":
                raise ValueError("the mlx_lm worker engine requires the mlx tensor backend")
            from minimesh.engine.mlxlm_native import require_native_runtime
            require_native_runtime(net.backend, loader.raw_config)
        elif cfg.num_experts:
            raise ValueError("the dense generation benchmark requires a checkpoint without routed experts")
        spec = case == "speculative"
        if opts.draft_model_dir:
            draft_loader = LazyShardLoader(opts.draft_model_dir, backend=net.backend, model_engine="mlx_lm")
            draft_loader.audit_schema().require_supported()
            compatible = (not draft_loader.config.num_experts and
                          all(supports_joint_chain(model) and model.native_activation_dtype == "bfloat16"
                              for model in (loader, draft_loader)))
            if opts.joint_verify and not compatible:
                raise ValueError("joint verification requires a BF16 Qwen3.5 target and dense Qwen3.5 draft")
            if ("joint_verify" not in config and compatible and opts.native_precision == "native"
                    and not opts.logits_output and config.get("prefill_last_only", True)):
                opts = replace(opts, joint_verify=True, prefill_last_only=True)
        if opts.warmup_spec_rounds and not opts.joint_verify:
            raise ValueError("speculative warmup requires joint verification")
        tree_slots = _TREE_NODES if spec and not opts.joint_verify else 0
        chain_rows = opts.draft_depth + 1 if opts.joint_verify else 0
        if opts.prompt_token_ids is not None and max(opts.prompt_token_ids) >= cfg.vocab_size:
            raise ValueError("prompt token outside checkpoint vocabulary")
        context = opts.prompt_length + max(opts.decode_tokens, chain_rows if opts.warmup_spec_rounds else 0)
        if context > cfg.max_position_embeddings:
            raise ValueError("benchmark token window exceeds checkpoint context length")
        # The governor prices the checkpoint, temporary matrix promotion, attention,
        # logits, transfer buffers and cache. The draft additionally keeps token histories.
        scratch = 0
        if spec:
            # Primary + lookahead categorical laws can coexist with their private snapshots.
            scratch = (128 * 1024 + 48 * tree_slots * cfg.vocab_size + context * 128,
                       *([0] * (net.world_size - 1)))
        draft_weight = draft_kv = 0
        if opts.draft_model_dir:
            if (draft_loader.config.vocab_size != cfg.vocab_size
                    or context > draft_loader.config.max_position_embeddings):
                raise ValueError("draft vocabulary size or context differs from the target request")
            # A shared token ID must mean the same token on both checkpoints.
            draft_tokens = (Path(opts.draft_model_dir) / "tokenizer.json").read_bytes()
            target_tokens = (Path(config["model_dir"]) / "tokenizer.json").read_bytes()
            if draft_tokens != target_tokens:
                from json import loads
                draft_vocab = loads(draft_tokens)
                target_vocab = loads(target_tokens)
                if (draft_vocab.get("model"), draft_vocab.get("added_tokens")) != (
                        target_vocab.get("model"), target_vocab.get("added_tokens")):
                    raise ValueError("draft and target token IDs must use the same tokenizer vocabulary")
            draft_model = GovernorModel.from_checkpoint(
                draft_loader, block_size=_BLOCK, required_tokens=context + opts.draft_depth,
                chain_window=2 * opts.draft_depth + 1 if opts.joint_verify else 0,
                max_forward_tokens=opts.microbatch_size, microbatch_size=opts.microbatch_size)
            draft_weight, draft_active, draft_kv, draft_blocks = full_native_stage_reservation(draft_model)
            confidence_scratch = 8 * draft_loader.config.vocab_size if opts.confidence else 0
            scratch = (max(scratch[0], draft_active + confidence_scratch), *scratch[1:])
        model = GovernorModel.from_checkpoint(
            loader, block_size=_BLOCK, required_tokens=context + tree_slots, chain_window=chain_rows,
            max_tree_nodes=tree_slots, activation_scratch_bytes=scratch,
            draft_weight_bytes=draft_weight, draft_kv_bytes=draft_kv,
            max_forward_tokens=max(opts.microbatch_size if opts.prefill_last_only else opts.prompt_length, tree_slots, chain_rows),
            microbatch_size=max(tree_slots, chain_rows, opts.microbatch_size))
    else:
        raise ValueError(f"unknown benchmark case {case!r}")
    plan = compute_safe_shard_plan(node_profiles, model, case, layer_ranges=config.get("layer_ranges"),
                                   primary_by_expert=config.get("primary_by_expert"))
    if loader and loader.catalog_only and (case != "speculative" or net.rank != 0):
        raise ValueError("catalog-only metadata belongs on the speculative draft rank")
    if loader and loader.stage_range:
        resident_plan = plan.ranks[net.rank].shard_plan
        if resident_plan is None or loader.stage_range != (resident_plan.layer_start, resident_plan.layer_stop):
            raise ValueError("resident PP stage differs from the admitted rank partition")
    manifest = {"options": asdict(opts), "plan": plan.as_dict(),
                "checkpoint": loader.checkpoint_metadata() if loader else None,
                "draft_checkpoint": draft_loader.checkpoint_metadata() if draft_loader else None}
    digest = sha256(dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return Prepared(case, opts, plan, loader, digest, draft_loader, draft_blocks)


def _pipeline(net, prepared):
    rank_plan = prepared.plan.ranks[net.rank]
    if rank_plan.shard_plan is None:
        return None
    spec = prepared.case == "speculative"
    layout = PipelineLayout(net.world_size, draft=spec, layer_ranges=prepared.plan.layer_ranges)
    if prepared.options.model_engine == "mlx_lm":
        from minimesh.engine.mlxlm_bridge import MLXLMShardAdapter
        stage = MLXLMShardAdapter.from_checkpoint(
            prepared.loader, rank_plan.shard_plan, transport=net, backend=net.backend,
            num_blocks=rank_plan.num_blocks, block_size=_BLOCK, max_bytes=rank_plan.kv_bytes,
            max_tree_nodes=_TREE_NODES if spec and not prepared.options.joint_verify else 0, hidden_dtype=prepared.options.native_precision,
            chain_window=prepared.options.draft_depth + 1 if prepared.options.joint_verify else 0,
            append_only=((not spec or prepared.options.joint_verify) and net.backend.thread_local_graphs and prepared.options.native_precision == "native"
                         and prepared.loader.native_activation_dtype in ("float16", "bfloat16")),
        )
        return HybridPipeline(net, layout, stage, timeout=prepared.options.timeout)
    shard = prepared.loader.load(rank_plan.shard_plan)
    cfg, plan = shard.config, shard.plan
    cache = PagedKVCache(plan.layer_stop - plan.layer_start, rank_plan.num_blocks, _BLOCK,
                         cfg.num_key_value_heads, cfg.head_dim, max_bytes=rank_plan.kv_bytes,
                         max_tree_nodes=_TREE_NODES if spec else 0, backend=net.backend)
    stage = DenseStage(shard, cache, transport=net, tp_ranks=layout.tp_group(net.rank),
                       timeout=prepared.options.timeout, hidden_dtype="float16")
    return HybridPipeline(net, layout, stage, timeout=prepared.options.timeout)


def _expert_weights(expert, backend, width, intermediate):
    up = [[0.] * intermediate for _ in range(width)]
    down = [[0.] * width for _ in range(intermediate)]
    for channel in range(width):
        up[channel][channel % intermediate] += (1 + channel % 4) / 4
        up[channel][(channel + expert + 1) % intermediate] += (expert % 3 - 1) / 8
        primary = (channel - expert) % width
        down[primary % intermediate][channel] += ((primary + expert) % 5 - 2) / 4
        down[((channel - expert - 5) % width) % intermediate][channel] += 0.125
    return DenseExpertFFN(backend.array(up, "float32"), backend.array(down, "float32"), backend=backend)


def _moe_inputs(rank, options, backend):
    n = options.moe_tokens_per_rank
    hidden = [[(((rank + 1) * 17 + 13 * t + 5 * d + options.seed) % 67 - 33) / 16
               for d in range(options.moe_hidden_width)] for t in range(n)]
    ids = [_routes(rank, t, options) for t in range(n)]
    gates = [(0.5, 0.25, 0.125, 0.125)] * n
    return backend.array(hidden, "float16"), backend.array(ids, "int32"), backend.array(gates, "float32")


def _barrier(net, timeout):
    net.all_reduce_sum(net.backend.zeros((1,), "float16"), 50).result(timeout)


def _span(net, name, **args):
    return net.tracer.span(name, **args) if net.tracer is not None else nullcontext()


def _moe(net, prep):
    from minimesh.engine.shadow_routing import plan_shadow_routes

    placement, backend, opts = prep.plan.placement, net.backend, prep.options
    width, intermediate = opts.moe_hidden_width, opts.expert_intermediate_size
    weights = {e: _expert_weights(e, backend, width, intermediate) for e in placement.experts_for_rank(net.rank)}
    inputs = _moe_inputs(net.rank, opts, backend)
    counts = [Counter(e for t in range(opts.moe_tokens_per_rank) for e in _routes(src, t, opts))
              for src in range(net.world_size)]
    placements = {prep.case: placement}
    if opts.ep_pairs:
        if prep.case != "ep_shadow":
            raise ValueError("paired EP trials require admission for shadow weights")
        planner = ExpertPlacementPlanner(EP_EXPERTS, net.world_size, placement.bytes_per_rank, 8 * width * intermediate)
        placements["ep_uniform"] = planner.plan(primary_by_expert=placement.primaries)
    plans = {case: plan_shadow_routes(p, counts) for case, p in placements.items()}
    layers = {case: DistributedMoELayer(net, p, {e: weights[e] for e in p.experts_for_rank(net.rank)})
              for case, p in placements.items()}
    plan = plans[prep.case]
    details = {case: {"loads": list(q.loads), "remote_routes_by_source": list(q.remote_routes_by_source),
                      "overflow_routes": q.overflow_routes, "requested_cap": q.cap,
                      "minimum_feasible_cap": q.minimum_feasible_cap, "effective_cap": q.effective_cap}
               for case, q in plans.items()}

    def forward(case, step):
        output = layers[case].forward(*inputs, step_id=step, mode=QuantMode.FP16, timeout=opts.timeout,
                                      routing_plan=plans[case] if opts.ep_routing == "agreed" else None)
        backend.eval(output)
        return output

    if opts.ep_pairs:
        step, digest = 100, None
        for trial in range(-opts.ep_warmups, opts.ep_pairs):
            order = ("ep_uniform", "ep_shadow") if trial % 2 == 0 else ("ep_shadow", "ep_uniform")
            for case in order:
                _barrier(net, opts.timeout)
                with _span(net, "compute", op="ep_trial", case=case, trial=trial, step=step):
                    output = forward(case, step)
                actual = sha256(backend.to_bytes(output, "float16")).hexdigest()
                if digest is not None and actual != digest:
                    raise RuntimeError(f"EP output changed on rank {net.rank} at {case} trial {trial}")
                digest = actual
                step += 1
        elapsed = None
    else:
        _barrier(net, opts.timeout)
        with _span(net, "compute", op="benchmark_request", case=prep.case, step=100):
            start = perf_counter_ns()
            output = forward(prep.case, 100)
            elapsed = (perf_counter_ns() - start) / 1e9
        digest = sha256(backend.to_bytes(output, "float16")).hexdigest()
    rows = opts.moe_tokens_per_rank
    return {"workload_kind": "moe_layer", "input_source": "synthetic 64-expert Top-4 ReLU FFN",
            "elapsed_s": elapsed, "ttft_s": None, "decode_s": None, "generated_tokens": None,
            "accepted_tokens": None, "drafted_tokens": None, "routed_tokens": rows,
            "route_assignments": rows * _TOP_K, "remote_routes": plan.remote_routes_by_source[net.rank],
            "route_plans": details if net.rank == 0 else None, "routing": opts.ep_routing,
            "output_digest": digest, "output_shape": list(output.shape), "output_dtype": "float16",
            "output_sample": output.reshape(-1)[:16].tolist()}


def _broadcast_token(net, root, step, token, timeout):
    buf = net.backend.from_bytes(_TOKEN.pack(token), (4,), "uint8") if net.rank == root else None
    received = net.broadcast(buf, root, step, QuantMode.RAW).result(timeout)
    return _TOKEN.unpack(net.backend.to_bytes(received, "uint8"))[0]


class ContextDraft:
    """Bounded empirical bigram draft with recency tie-breaking and unigram backoff.

    Each ordered candidate is deterministic, so its *conditional proposal law* is
    a point mass. Only hypothetical prefixes are examined by the background worker.
    """

    def __init__(self, backend, vocab, final_length):
        self.backend, self.vocab, self.final_length = backend, vocab, final_length

    @staticmethod
    def _counts(prefix):
        window = prefix[-1024:]
        successors = Counter(nxt for prev, nxt in zip(reversed(window[:-1]), reversed(window[1:]))
                             if prev == window[-1])
        return successors, Counter(reversed(window))

    def choices(self, prefix):
        successors, unigrams = self._counts(prefix)
        choices = [token for token, _ in successors.most_common(2)]
        for token, _ in unigrams.most_common():
            if len(choices) >= 2:
                break
            if token not in choices:
                choices.append(token)
        if len(choices) == 1 and self.vocab > 1:
            choices.append((choices[0] + 1) % self.vocab)
        return choices

    def branch_probabilities(self, prefix, tree):
        """Score candidates by empirical next-token frequency before top-k selection."""
        contexts = {-1: prefix[-1024:]}
        distributions = {}
        scores = []
        for node, (parent, token) in enumerate(zip(tree.parent_indices, tree.token_ids)):
            parent_prefix = contexts[parent]
            if parent not in distributions:
                successors, unigrams = self._counts(parent_prefix)
                counts = successors or unigrams
                distributions[parent] = (counts, sum(counts.values()))
            counts, total = distributions[parent]
            scores.append(counts[token] / total if total else 1 / self.vocab)
            contexts[node] = parent_prefix[-1023:] + (token,)
        return scores

    def propose(self, prefix, *, step, rng):
        depth = min(2, self.final_length - len(prefix) - 1)
        tokens, parents = [], []
        if depth >= 1:
            tokens = self.choices(prefix)
            parents = [-1] * len(tokens)
        if depth == 2:
            for node, token in enumerate(tuple(tokens)):
                children = self.choices(prefix + (token,))
                tokens.extend(children)
                parents.extend([node] * len(children))
        return (TokenTree(parents, tokens, len(prefix)),
                self.backend.point_mass_rows(tokens, self.vocab))

    def bonus(self, prefix):
        return self.choices(prefix)[0]


def _verify_greedy(tree, next_token_ids):
    """Point-mass target verification; every rejection leaves the same target token."""
    parent, accepted = -1, []
    for node, p in enumerate(tree.parent_indices):
        if p == parent and tree.token_ids[node] == next_token_ids[parent + 1]:
            accepted.append(node)
            parent = node
    return VerificationResult(tuple(accepted), next_token_ids[parent + 1])


def _draft_for(net, prep, prompt):
    if net.rank != 0:
        return None
    o = prep.options
    final_length = len(prompt) + o.decode_tokens
    if prep.draft_loader is None:
        return ContextDraft(net.backend, prep.loader.config.vocab_size, final_length)
    from minimesh.engine.mlxlm_bridge import MLXLMShardAdapter
    loader = prep.draft_loader
    stage = MLXLMShardAdapter.from_checkpoint(
        loader, ShardPlan(0, loader.config.num_hidden_layers), backend=net.backend,
        num_blocks=prep.draft_blocks, block_size=_BLOCK, max_bytes=prep.plan.ranks[0].kv_bytes,
        max_tree_nodes=0, hidden_dtype=o.native_precision, append_only=o.joint_verify,
        chain_window=2 * o.draft_depth + 1 if o.joint_verify else 0,
    )
    if o.joint_verify:
        return JointDraft(stage, o.confidence)
    return NeuralDraft(stage, depth=o.draft_depth, final_length=final_length,
                       microbatch_size=o.microbatch_size)


def _speculative_tail(net, pipe, prep, prompt, first, emitted, stats, delivered, capture, draft):
    o = prep.options
    session = TreeSession()
    neural = isinstance(draft, NeuralDraft)
    stream = (AsyncSpeculator(draft.propose, seed=o.seed, backend=net.backend, tracer=net.tracer)
              if draft is not None else nullcontext(None))
    next_id, next_logits = None, None
    if pipe:
        row = pipe.forward([first], step_id=200, wire_mode=WirePolicy.ADAPTIVE)
        if net.rank == 1:
            next_logits = row[0]
            next_id = net.backend.greedy_tokens(row)[0]
    step = 1000
    with stream as spec:
        while True:
            if spec and len(emitted) == o.decode_tokens:
                flush_tree_round(net, step, None, session=session, timeout=o.timeout)
                break
            prefix = tuple(prompt) + tuple(emitted) if spec else ()
            tree, laws = spec.propose(prefix, step=step) if spec else (None, None)
            if neural:
                draft.synchronize(prefix)  # A prefetched chain may be a hit without running propose().

            tree_logits = None

            def target(proposal, mask, tag=step * 3):
                nonlocal tree_logits
                out = pipe.forward(proposal.token_ids, proposal.position_ids, mask, step_id=tag,
                                   speculative=True, wire_mode=WirePolicy.ADAPTIVE)
                if net.rank == 1:
                    tree_logits = out
                    return [next_id] + (net.backend.greedy_tokens(out) if proposal.token_ids else [])

            def verify(proposal, ids):
                decision = _verify_greedy(proposal, ids)
                if capture is not None:
                    row = next_logits
                    for node in decision.accepted_tree_indices:
                        capture(row)
                        row = tree_logits[node]
                    capture(row)
                return decision

            def bonus(token, tag=step * 3 + 1):
                nonlocal next_id, next_logits
                out = pipe.forward([token], step_id=tag, wire_mode=WirePolicy.ADAPTIVE)
                if net.rank == 1:
                    next_logits = out[0]
                    next_id = net.backend.greedy_tokens(out)[0]

            def lookahead(proposal):
                if neural:
                    if proposal.token_ids and len(prefix) + len(proposal.token_ids) + 1 < draft.final_length:
                        spec.prefetch(prefix, proposal, laws, step=step, bonus_argmax=None,
                                      predictor=draft.predict)
                elif len(prefix) + 1 < draft.final_length:
                    spec.prefetch(prefix, proposal, laws, step=step, bonus_argmax=draft.bonus,
                                  branch_probabilities=draft.branch_probabilities)

            decision = run_tree_round(net, step, pipe.cache if pipe else None, tree=tree,
                                      target_forward=target if pipe else None,
                                      verify=verify if net.rank == 1 else None,
                                      bonus_forward=bonus if pipe else None,
                                      on_draft_dispatched=lookahead if spec else None,
                                      accept_flush=net.rank != 0, session=session, timeout=o.timeout)
            if session.closed:
                break
            if spec:
                accepted = decision.accepted_tree_indices
                emitted.extend(tree.token_ids[i] for i in accepted)
                emitted.append(decision.bonus_token)
                delivered.append(perf_counter_ns())
                stats["rounds"].append({"proposed_token_ids": list(tree.token_ids),
                                        "parent_indices": list(tree.parent_indices),
                                        "accepted_indices": list(accepted), "bonus": decision.bonus_token})
                stats["accepted_tokens"] += len(accepted)
                stats["drafted_tokens"] += len(tree.token_ids)
            step += 1
    if neural:
        draft.synchronize(tuple(prompt) + tuple(emitted))
        stats.update(draft_cache_tokens=draft.cache.seq_len, draft_rollback_checks=draft.rollback_checks)
    if spec:
        stats.update(prefetch_hits=spec.hits, prefetch_misses=spec.misses,
                     prefetch_cold=spec.cold, prefetch_ready_hits=spec.ready_hits,
                     prefetch_worker_errors=spec.worker_errors)
        stats["verification_rounds"] = len(stats["rounds"])


def _joint_tail(net, pipe, opts, prompt, emitted, stats, delivered, draft, channel=None,
                on_commit=None, stop_ids=(), prefix_offset=0):
    channel = channel or JointChainChannel(net, opts.timeout, ring=opts.ring_joint)
    step = 1000
    if net.rank:
        while channel.serve(pipe, step, opts.draft_depth):
            step += 1
        return
    keep, base = 0, prefix_offset + len(prompt)
    with ThreadPoolExecutor(1, thread_name_prefix="chain-prefetch") as pool:
        while len(emitted) < opts.decode_tokens:
            remaining = opts.decode_tokens - len(emitted)
            depth = min(opts.draft_depth, remaining - 1)
            root = emitted[-1]
            with _span(net, "compute", op="draft_propose", step=step):
                candidates = draft.propose(root, depth)
            depth = len(candidates)
            leaf_confidence = draft.confidences[depth - 1] if depth else None
            sends = channel.dispatch(step, base, keep, [root, *candidates])
            stop = Event()
            # Materialize the last proposed input even for a full acceptance.
            # Further calls predict the next round only along this optimistic path.
            def lookahead():
                with _span(net, "compute", op="draft_prefetch", step=step):
                    draft.extend(root, depth + 1)
                    extra = min(opts.draft_depth, remaining - depth - 1)
                    draft.propose(root, extra, offset=depth + 1, stop=stop)
            attempted = remaining > depth + 1 and (
                opts.confidence is None or opts.confidence.allows_prefetch(leaf_confidence))
            future = pool.submit(lookahead) if attempted or opts.confidence is None else None
            predictions = channel.predictions(step, depth + 1)
            output = verify_greedy_chain(candidates, predictions)
            # The terminal prediction is visible to the caller, but only its
            # preceding input rows belong to the live recurrent and KV state.
            accepted = len(output) - 1
            terminal = next((i for i, token in enumerate(output) if token in stop_ids), None)
            if terminal is not None:
                output = output[:terminal + 1]
            emitted.extend(output)
            delivered.append(perf_counter_ns())
            stop.set()
            if future is not None:
                future.result()
            # On a full acceptance the leaf input still belongs to the committed
            # prefix. Materialize only this missing row when prefetch was gated.
            if len(draft.inputs) < len(output):
                draft.extend(root, len(output))
            for send in sends:
                send.result(opts.timeout)
            keep = len(output)
            base += keep
            with _span(net, "kv_prune", op="draft_commit", step=step):
                hit = draft.commit(keep, output[-1], allow_lookahead=terminal is None and len(emitted) < opts.decode_tokens)
            if attempted:
                stats["prefetch_hits" if hit else "prefetch_misses"] += 1
                next_depth = min(opts.draft_depth, opts.decode_tokens - len(emitted) - 1)
                if hit and len(draft.predictions) >= next_depth:
                    stats["prefetch_ready_hits"] += 1
            accepted = min(accepted, keep)
            stats["accepted_tokens"] += accepted
            stats["drafted_tokens"] += depth
            stats["rounds"].append(dict(proposed=candidates, predictions=predictions, emitted=output,
                                        leaf_confidence=leaf_confidence, prefetch=attempted))
            step += 1
            stopped = on_commit(output, depth, accepted) if on_commit else False
            if stopped or terminal is not None:
                break
    for send in channel.dispatch(step, base, keep, []):
        send.result(opts.timeout)
    stats["verification_rounds"] = len(stats["rounds"])
    stats["draft_cache_tokens"] = draft.stage.cache.seq_len


def _ring_fence(net, timeout):
    # Rank zero receives the marker only after every stage is ready.
    prev, nxt = (net.rank - 1) % net.world_size, (net.rank + 1) % net.world_size
    for step in (80, 81):
        if net.rank:
            net.recv(prev, step, msg_type=MsgType.WORKER_PULSE).result(timeout)
        net.send(net.backend.zeros((0,), "uint8"), nxt, step, QuantMode.RAW,
                 msg_type=MsgType.WORKER_PULSE).result(timeout)
        if not net.rank:
            net.recv(prev, step, msg_type=MsgType.WORKER_PULSE).result(timeout)


def _warmup_joint(net, pipe, draft, opts, prompt):
    channel = JointChainChannel(net, opts.timeout, ring=opts.ring_joint)
    leader = net.world_size - 1 if opts.ring_joint else 1
    step = 800
    with _span(net, "compute", op="warmup_spec_round"):
        if pipe is not None:
            logits = pipe.forward(prompt, step_id=70, microbatch_size=opts.microbatch_size,
                                  wire_mode=QuantMode.BF16, last_logits_only=True, tail_output=opts.ring_joint)
            if net.rank == leader:
                net.send(net.backend.greedy_token_bytes(logits[-1:]), 0, step, QuantMode.RAW,
                         msg_type=MsgType.PP_LOGITS).result(opts.timeout)
            channel.serve(pipe, step, opts.draft_depth)
            channel.serve(pipe, step + 1, opts.draft_depth)
            pipe.cache.reset()
        else:
            draft.prefill(prompt, opts.microbatch_size)
            data = net.recv(leader, step, msg_type=MsgType.PP_LOGITS).result(opts.timeout)
            root = _TOKEN.unpack(net.backend.to_bytes(data, "uint8"))[0]
            candidates = draft.extend(root, opts.draft_depth)
            sends = channel.dispatch(step, len(prompt), 0, [root, *candidates])
            predictions = channel.predictions(step, len(candidates) + 1)
            output = verify_greedy_chain(candidates, predictions)
            draft.extend(root, len(output))
            draft.commit(len(output), output[-1])
            for future in sends + channel.dispatch(step + 1, len(prompt) + len(output), len(output), []):
                future.result(opts.timeout)
            draft.stage.cache.reset()
            draft.inputs.clear()
            draft.predictions.clear()
            draft.confidences.clear()


def _dense(net, prep, *, record_gaps=False, one_hop_ring=False, tail_logit_file=None,
           warmup_pp=False, profile_router=False, record_top2=False):
    pipe = _pipeline(net, prep)
    if pipe is not None and record_gaps:
        pipe.greedy_gaps = []
    opts, case = prep.options, prep.case
    speculative, blocking = case == "speculative", case == "pp_blocking"
    leader = net.world_size - 1 if opts.ring_joint else int(speculative)
    vocab = prep.loader.config.vocab_size
    prompt = opts.prompt_token_ids
    if prompt is None:
        prompt = tuple((opts.seed + i + 3 * (i % 11 == 0)) % vocab for i in range(opts.prompt_length))
    native_bf16 = (opts.model_engine == "mlx_lm" and opts.native_precision == "native"
                   and prep.loader.native_activation_dtype == "bfloat16")
    raw_wire = QuantMode.BF16 if native_bf16 else QuantMode.FP16
    wire = raw_wire if blocking or opts.joint_verify or case == "pp_overlap_bf16" else WirePolicy.ADAPTIVE
    compact = not speculative and opts.model_engine == "mlx_lm" and not opts.logits_output
    draft = _draft_for(net, prep, prompt) if speculative and (opts.decode_tokens > 1 or opts.warmup_spec_rounds) else None
    emitted, delivered = [], []
    stats = {"workload_kind": "dense_decode", "model_engine": opts.model_engine,
             "prompt_tokens": len(prompt), "rounds": [],
             "accepted_tokens": 0 if speculative and net.rank == 0 else None,
             "drafted_tokens": 0 if speculative and net.rank == 0 else None,
             "verification_rounds": 0 if speculative and net.rank == 0 else None}
    if net.rank == 0:
        cfg = prep.loader.config
        stats["model_config"] = {key: getattr(cfg, key) for key in
                                 ("model_type", "num_hidden_layers", "hidden_size", "vocab_size")}
        if speculative:
            stats.update(prefetch_hits=0, prefetch_misses=0, prefetch_cold=0,
                         prefetch_ready_hits=0, prefetch_worker_errors=0)
    if warmup_pp:
        pipe.forward(prompt, step_id=72, microbatch_size=opts.microbatch_size, overlap=True,
                     wire_mode=wire, last_logits_only=True)
        pipe.forward([0], step_id=73, overlap=True, wire_mode=wire, greedy_only=True)
        pipe.cache.reset()
    if profile_router:
        from collections import Counter
        from functools import partial
        counts = {}
        def observe(switch, counter, x, indices):
            counter.update(indices.reshape(-1).tolist())
            return switch(x, indices)
        for layer_id, layer in pipe.stage.runtime.layers.items():
            counts[layer_id] = Counter()
            layer.mlp.switch_mlp = partial(observe, layer.mlp.switch_mlp, counts[layer_id])
        def take_histogram():
            data = {i: [row[e] for e in range(prep.loader.config.num_experts)] for i, row in counts.items()}
            for row in counts.values():
                row.clear()
            return data
    for _ in range(opts.warmup_spec_rounds):
        _warmup_joint(net, pipe, draft, opts, prompt)
    if opts.ring_joint or one_hop_ring:
        _ring_fence(net, opts.timeout)
    else:
        _barrier(net, opts.timeout)
    logit_file = (Path(opts.logits_output).open("xb")
                  if opts.logits_output and net.rank == leader else nullcontext(None))
    tail_file = (Path(tail_logit_file).open("xb") if tail_logit_file and net.rank == net.world_size - 1
                 else nullcontext(None))
    with tail_file as tail, logit_file as output, _span(net, "compute", op="benchmark_request", case=case):
        if net.rank == net.world_size - 1 and (tail is not None or record_top2):
            if record_top2:
                stats["top2_logit_records"] = []

            def observe(logits):
                if tail is not None:
                    tail.write(net.backend.to_bytes(logits[-1], "float32"))
                if record_top2:
                    stats["top2_logit_records"].append(net.backend.top2_logit_record(logits))

            pipe.observe_last_logits = observe
        def write_row(row):
            output.write(net.backend.to_bytes(row, "float32"))

        capture = write_row if output is not None else None
        start = perf_counter_ns()
        if isinstance(draft, JointDraft):
            draft.prefill(prompt, opts.microbatch_size)
        elif isinstance(draft, NeuralDraft):
            with _span(net, "compute", op="draft_prefill", case=case):
                draft.synchronize(tuple(prompt))
        logits = (pipe.forward(prompt, step_id=100, microbatch_size=opts.microbatch_size,
                               overlap=not blocking, wire_mode=wire,
                               last_logits_only=opts.prefill_last_only, tail_output=opts.ring_joint) if pipe else None)
        if profile_router:
            stats["prefill_histogram"] = take_histogram()
        if net.rank == leader:
            stats["prefill_s"] = (perf_counter_ns() - start) / 1e9
        # Keep the complete tiny-model row, and bound diagnostics for large vocabularies.
        sample = logits[-1, :64] if net.rank == leader else None
        first = net.backend.greedy_tokens(logits[-1:])[0] if net.rank == leader else None
        if capture is not None:
            capture(logits[-1])
        if net.rank == leader == 0:
            delivered.append(perf_counter_ns())
        # Only ingress embeds IDs. Other ranks need the row count, not a token broadcast.
        if opts.ring_joint:
            token = None
            if net.rank == leader:
                data = net.backend.from_bytes(_TOKEN.pack(first), (4,), "uint8")
                net.send(data, 0, 101, QuantMode.RAW, msg_type=MsgType.PP_LOGITS).result(opts.timeout)
            elif net.rank == 0:
                data = net.recv(leader, 101, msg_type=MsgType.PP_LOGITS).result(opts.timeout)
                token = _TOKEN.unpack(net.backend.to_bytes(data, "uint8"))[0]
        else:
            token = (first if net.rank == 0 else 0) if compact else _broadcast_token(net, leader, 101, first, opts.timeout)
        if net.rank == 0:
            if speculative:
                delivered.append(perf_counter_ns())
            emitted.append(token)
        if opts.joint_verify and opts.decode_tokens > 1:
            _joint_tail(net, pipe, opts, prompt, emitted, stats, delivered, draft)
        elif speculative and opts.decode_tokens > 1:
            _speculative_tail(net, pipe, prep, prompt, token, emitted, stats, delivered, capture, draft)
        elif not speculative:
            for i in range(1, opts.decode_tokens):
                logits = pipe.forward([token], step_id=150 + i, overlap=not blocking, wire_mode=wire,
                                      greedy_only=compact)
                chosen = None
                if net.rank == 0:
                    chosen = logits if compact else net.backend.greedy_tokens(logits)[0]
                    if capture is not None:
                        capture(logits[0])
                    emitted.append(chosen)
                    delivered.append(perf_counter_ns())
                if i + 1 < opts.decode_tokens:
                    if compact:
                        token = chosen if net.rank == 0 else 0
                    else:
                        token = _broadcast_token(net, 0, 2000 + i, chosen, opts.timeout)
        elapsed = (perf_counter_ns() - start) / 1e9
    stats.update(elapsed_s=elapsed, prompt_token_ids=list(prompt) if net.rank == 0 else None,
                 generated_token_ids=emitted if net.rank == 0 else None,
                 generated_tokens=len(emitted) if net.rank == 0 else None,
                 ttft_s=(delivered[0] - start) / 1e9 if delivered else None,
                 decode_s=(delivered[-1] - delivered[0]) / 1e9 if delivered else None,
                 per_step_s=[(b - a) / 1e9 for a, b in zip([start] + delivered, delivered)],
                 prefill_last_logits=sample.tolist() if sample is not None else None,
                 prefill_logits_shape=[vocab] if sample is not None else None,
                 prefill_logits_dtype="float32" if sample is not None else None)
    if profile_router:
        stats["decode_histogram"] = take_histogram()
    if record_gaps and pipe is not None:
        stats["top2_gaps"] = pipe.greedy_gaps
    return stats


def run_workload(net, config, case, *, prepared):
    """Run exactly one admitted workload; durations are wall seconds on the local rank."""
    if prepared.case != case:
        raise ValueError("workload does not match its admission plan")
    record_top2 = config.get("record_top2", False)
    if record_top2 and case not in ("qwen35_tp_ring", "pp_overlap_bf16"):
        raise ValueError("top-two diagnostics require a non-speculative PP or TP target")
    if case == "qwen35_tp_ring":
        from minimesh.bench.tp_ring import generate
        result = generate(net, config, prepared)
    elif case == "ep_qwen35_moe":
        from minimesh.bench.qwen_ep import generate
        result = generate(net, config, prepared)
    else:
        result = _moe(net, prepared) if case in EP_CASES else _dense(net, prepared, record_gaps=config.get("record_gaps", False),
                         one_hop_ring=config.get("one_hop_ring", False), tail_logit_file=config.get("tail_logit_file"),
                         warmup_pp=config.get("warmup_pp", False), profile_router=config.get("profile_router", False),
                         record_top2=record_top2)
    if net.rank == 0:
        if case in EP_CASES or case == "ep_qwen35_moe":
            result["primary_by_expert"] = list(prepared.plan.placement.primaries)
        else:
            result["layer_ranges"] = list(prepared.plan.layer_ranges)
    return {**result, "rank": net.rank, "case": case,
            "admission": prepared.plan.ranks[net.rank].as_dict(),
            "admission_signature": prepared.signature}
