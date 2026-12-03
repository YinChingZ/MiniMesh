"""Admission and request path for a text-only, fully replicated-attention Qwen3.5 EP fleet."""

from dataclasses import asdict
from hashlib import sha256
import json
from math import ceil, isfinite
from time import perf_counter

from minimesh.core.memory_governor import RankMemoryPlan, SafeShardPlan, UnsafeShardPlan
from minimesh.engine.ep_shard import ep_directories, read_rank_manifest, shadow_layout
from minimesh.engine.mlxlm_native import require_native_runtime
from minimesh.engine.mlxlm_bridge import Qwen35MoEEPRunner


def plan_request(net, directory, opts, profiles, ratio, single_request=False):
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not isfinite(ratio) or ratio < 1:
        raise ValueError("max_local_load_ratio must be finite and >= 1")
    base, shadow = ep_directories(directory)
    cfg = json.loads((base / "config.json").read_text())
    if cfg["model_type"] != "qwen3_5_moe" or opts.prompt_token_ids is None:
        raise ValueError("EP requires a qwen3_5_moe shard directory and prompt_token_ids")
    require_native_runtime(net.backend, cfg)
    t = cfg["text_config"]
    world = net.world_size
    shadow_layout(directory, shadow, net.rank, world, t["num_hidden_layers"], t["num_experts"])
    placement = read_rank_manifest(base, net.rank, world, t["num_experts"])
    manifest = json.loads((base / "ep_shard_manifest.json").read_text())
    fleet = manifest["rank_weights"]
    if (
        len(fleet) != world
        or fleet[net.rank] != manifest["files"]["model.safetensors"]
        or (base / "model.safetensors").stat().st_size != fleet[net.rank]["size"]
    ):
        raise ValueError("rank weight inventory disagrees with the shard")
    length = opts.prompt_length + opts.decode_tokens
    if length > t.get("max_position_embeddings", 131072) or max(opts.prompt_token_ids) >= t["vocab_size"]:
        raise ValueError("prompt/output exceeds checkpoint vocabulary or context")
    # Native KVCache extends by 256 positions. Each linear layer owns a conv
    # window and a full FP32 gated-delta matrix per value head.
    layers = t["num_hidden_layers"]
    full = layers // t.get("full_attention_interval", 4)
    h, heads = t["hidden_size"], t["num_attention_heads"]
    dim = t.get("head_dim") or h // heads
    hk, hv, dk, dv = (
        t[k]
        for k in (
            "linear_num_key_heads",
            "linear_num_value_heads",
            "linear_key_head_dim",
            "linear_value_head_dim",
        )
    )
    conv = (t.get("linear_conv_kernel_dim", 4) - 1) * (2 * hk * dk + hv * dv)
    cache = full * ceil(length / 256) * 256 * t["num_key_value_heads"] * dim * 4 + (layers - full) * 4 * (
        conv + hv * dk * dv
    )
    rows = min(opts.microbatch_size, opts.prompt_length)
    # Price the worst destination gathering every source's top-k activations,
    # including grouped QMM intermediates and both directions of the BF16 wire.
    slots = world * rows * t["num_experts_per_tok"]
    scratch = (
        slots * (16 * h + 16 * t["moe_intermediate_size"])
        + 8 * rows * length * heads
        + 32 * rows * (h + 2 * hk * dk + 2 * hv * dv)
        + 8 * t["vocab_size"]
        + 128 * 2**20
    )
    ranks = []
    for i, (f, profile) in enumerate(zip(fleet, profiles, strict=True)):
        delta = shadow["fleet"][i]["size"] if shadow else 0
        rank = RankMemoryPlan(
            i, None, placement.experts_for_rank(i), f["size"] + delta, scratch + delta, cache,
            0, 0, profile.safe_bytes
        )
        if rank.total_bytes > rank.safe_bytes:
            raise UnsafeShardPlan(f"rank {i} needs {rank.total_bytes} bytes; safe budget {rank.safe_bytes}")
        ranks.append(rank)
    plan = SafeShardPlan("qwen35_moe_ep", tuple(ranks), (), placement)

    overlay = [shadow["fleet"], shadow["hot"]] if shadow else None
    spec = [cfg, fleet, overlay, asdict(opts), ratio, single_request, plan.as_dict()]
    sig = sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    return plan, sig


def generate(net, config, prepared):
    opts = prepared.options
    runner = Qwen35MoEEPRunner(
        net, config["model_dir"], max_local_load_ratio=config.get("max_local_load_ratio", 1.15)
    )
    serving = config.get("ep_single_request", False) and net.rank != 0
    cache = None if serving else runner.make_cache()
    step, stride = 1000, len(runner.layers)
    prompt = opts.prompt_token_ids
    from minimesh.bench.workloads import _barrier, _span

    _barrier(net, opts.timeout)
    profile = config.get("profile_forwards", False)
    forwards = []

    def forward(tokens, phase):
        nonlocal step
        begin = perf_counter()
        with _span(net, "compute", op="ep_forward", phase=phase, first_step=step):
            value = None
            if serving:
                runner.serve_experts(step)
            else:
                ids = net.backend.array([tokens], "int32")
                value = runner.forward(ids, step_id=step, cache=cache, last_only=True)
                net.backend.eval(value)
            if profile:
                totals = net.tracer.compact_forward(step, step + stride)
                forwards.append(dict(phase=phase, rows=0 if serving else len(tokens), wall_s=perf_counter() - begin, **totals))
        step += stride
        return value

    start = perf_counter()
    for offset in range(0, len(prompt), opts.microbatch_size):
        logits = forward(prompt[offset : offset + opts.microbatch_size], "prefill")
    prefill_s = perf_counter() - start
    output = [] if serving else [net.backend.greedy_tokens(logits[0, -1:])[0]]
    first = perf_counter()
    prefill_hist = runner.activation_histograms()
    gaps = []
    for _ in range(opts.decode_tokens - 1):
        if profile and net.rank == 0:
            gaps.append(net.backend.logit_gap(logits))
        logits = forward(output[-1:], "decode")
        if not serving:
            output.append(net.backend.greedy_tokens(logits[0, -1:])[0])
    end = perf_counter()
    if profile and net.rank == 0:
        gaps.append(net.backend.logit_gap(logits))
    return dict(
        generated_token_ids=output, prompt_tokens=0 if serving else len(prompt), generated_tokens=len(output),
        expert_histograms=runner.activation_histograms(), prefill_histograms=prefill_hist,
        prefill_s=prefill_s, ttft_s=first - start, decode_s=end - first,
        forwards=forwards, top2_gaps=gaps,
    )
