"""Real checkpoint to PP/TP logits, with a linear full-weight HF-equation oracle."""

from dataclasses import dataclass
import json
import multiprocessing as mp
from pathlib import Path
import traceback

import numpy as np
import pytest

from minimesh.core.protocol import QuantMode
from minimesh.engine.paged_kv import PagedKVCache
from minimesh.engine.speculative_tree import TokenTree
from minimesh.profiler.tracer import Tracer
from minimesh.transport.local_sim import GIGE_1G, LinkProfile, LocalSimTransport, local_listeners
from tests.safetensors_fixture import build_fixture


PROMPT = tuple((3 + i * 7) % 32 for i in range(24))
ADAPTIVE_PROMPT = tuple((5 + 11 * i) % 32 for i in range(1027))
PARENTS = (-1, -1, 0, 1, 1)
PATHS = ((1, 4), (0,), (), (1, 3))
TRIALS = 3
WAIT = 45
TRACES = Path(__file__).resolve().parents[1] / "traces"


class SequentialGQA:
    """Single token at a time, with full dense weights and FP16 KV at every layer."""

    def __init__(self, config, weights, precision="float16"):
        self.c, self.w, self.precision = config, weights, precision
        self.d = config["head_dim"]
        self.heads = config["num_attention_heads"]
        self.groups = config["num_key_value_heads"]

    def empty(self):
        return tuple((np.empty((0, self.groups, self.d), np.float16),
                      np.empty((0, self.groups, self.d), np.float16))
                     for _ in range(self.c["num_hidden_layers"]))

    def norm(self, x, name):
        mean_sq = np.mean(x * x, axis=-1, keepdims=True)
        return x / np.sqrt(mean_sq + np.float32(self.c["rms_norm_eps"])) * self.w[name + ".weight"]

    def linear(self, x, name):
        out = self.w[name + ".weight"] @ x
        if name + ".bias" in self.w:
            out += self.w[name + ".bias"]
        return out

    def rotate(self, x, position):
        half = self.d // 2
        freq = np.float32(self.c["rope_theta"]) ** (-np.arange(half, dtype=np.float32) / half)
        cos, sin = np.cos(position * freq), np.sin(position * freq)
        return np.concatenate((x[:, :half] * cos - x[:, half:] * sin,
                               x[:, :half] * sin + x[:, half:] * cos), axis=1)

    def step(self, token, cache, after_layer=None):
        h = self.w["model.embed_tokens.weight"][token]
        new_cache = []
        for layer, (old_k, old_v) in enumerate(cache):
            base = f"model.layers.{layer}"
            attn = base + ".self_attn"
            x = self.norm(h, base + ".input_layernorm")
            q, k, v = (self.linear(x, attn + "." + name + "_proj").reshape(-1, self.d)
                       for name in ("q", "k", "v"))
            if attn + ".q_norm.weight" in self.w:
                q = self.norm(q, attn + ".q_norm")
                k = self.norm(k, attn + ".k_norm")
            q = self.rotate(q, len(old_k))
            k = self.rotate(k, len(old_k)).astype(np.float16)
            keys = np.concatenate((old_k, k[None]))
            vals = np.concatenate((old_v, v.astype(np.float16)[None]))
            new_cache.append((keys, vals))
            heads = []
            for i, query in enumerate(q):
                group = i // (self.heads // self.groups)
                scores = keys[:, group].astype(np.float32) @ query / np.sqrt(np.float32(self.d))
                exp = np.exp(scores - scores.max())
                heads.append((exp / exp.sum()) @ vals[:, group].astype(np.float32))
            h = h + self.linear(np.concatenate(heads), attn + ".o_proj")
            x = self.norm(h, base + ".post_attention_layernorm")
            gate = self.linear(x, base + ".mlp.gate_proj")
            mlp = gate / (1 + np.exp(-gate)) * self.linear(x, base + ".mlp.up_proj")
            h = h + self.linear(mlp, base + ".mlp.down_proj")
            h = h.astype(self.precision).astype(np.float32)
            if after_layer is not None:
                h = after_layer(layer, len(old_k), h)
        return self.linear(self.norm(h, "model.norm"), "lm_head"), tuple(new_cache)

    def sequence(self, tokens, after_layer=None):
        cache = self.empty()
        rows = []
        for token in tokens:
            logits, cache = self.step(token, cache, after_layer)
            rows.append(logits)
        return np.stack(rows), cache


@dataclass
class OracleRound:
    tokens: tuple
    base: int
    accepted: tuple
    bonus: int
    logits: np.ndarray


def _reference_rounds(model):
    rows, cache = model.sequence(PROMPT[:6])
    head = rows[-1]
    result = []
    for path in PATHS:
        base = len(cache[0][0])
        greedy = []
        logits, prefix = head, cache
        for _ in range(3):
            greedy.append(int(logits.argmax()))
            logits, prefix = model.step(greedy[-1], prefix)
        tokens, states, branch_logits = [], [], []
        for node, parent in enumerate(PARENTS):
            gold = greedy[0 if parent == -1 else 1]
            tokens.append(gold if node in path else (1 + node + gold) % model.c["vocab_size"])
            logits, state = model.step(tokens[-1], cache if parent == -1 else states[parent])
            states.append(state)
            branch_logits.append(logits)
        if path:
            head, cache = branch_logits[path[-1]], states[path[-1]]
        bonus = int(head.argmax())
        head, cache = model.step(bonus, cache)
        result.append(OracleRound(tuple(tokens), base, path, bonus, np.stack(branch_logits)))
    return result, head, cache


def _make_pipeline(net, layout, shard, precision):
    from minimesh.engine.hybrid_dense import DenseStage
    from minimesh.engine.hybrid_pipeline import HybridPipeline
    plan, c = shard.plan, shard.config
    cache = PagedKVCache(plan.layer_stop - plan.layer_start, 16, 4,
                         max(1, c.num_key_value_heads // plan.tp_size), c.head_dim,
                         max_bytes=2 << 20, max_tree_nodes=8)
    first = net.rank - plan.tp_rank
    stage = DenseStage(shard, cache, transport=net, tp_ranks=tuple(range(first, first + plan.tp_size)),
                       hidden_dtype=precision, timeout=WAIT)
    return HybridPipeline(net, layout, stage), cache


def _schedule(a, b):
    for trial in range(-1, TRIALS):
        cases = (a, b) if trial % 2 == 0 else (b, a)
        for case in cases:
            yield case, trial


def _prefill(net, layout, shard, sync):
    results = []
    for index, (case, trial) in enumerate(_schedule("sequential", "overlapped")):
        pipe, cache = _make_pipeline(net, layout, shard, "float16")
        sync.wait(WAIT)
        with net.tracer.span("compute", op="pack4_trial", suite="prefill", case=case, trial=trial):
            out = pipe.forward(PROMPT, step_id=100 + index, microbatch_size=4,
                               overlap=(case == "overlapped"), wire_mode=QuantMode.FP16)
        assert cache.seq_len == len(PROMPT) and not cache.has_staged
        results.append(np.asarray(out) if out is not None else None)
    return results


def _prune(net, layout, shard, sync, plans, benchmark):
    from minimesh.engine.distributed import TreeSession, flush_tree_round, run_tree_round
    results = []
    cases = _schedule("strict_2pc", "piggyback") if benchmark else [("piggyback", 0)]
    for index, (case, trial) in enumerate(cases):
        pipe, cache = _make_pipeline(net, layout, shard, "float16") if net.rank else (None, None)
        session = TreeSession()
        start = 1000 + index * 100
        forward = None if not net.rank else pipe.forward
        prefix_logits = None
        if forward:
            prefix = forward(PROMPT[:6], step_id=start, wire_mode=QuantMode.FP16)
            if net.rank == 1:
                prefix_logits = np.asarray(prefix)[-1]
        sync.wait(WAIT)
        observed = []
        decisions = []
        with net.tracer.span("compute", op="pack4_trial", suite="prune", case=case, trial=trial):
            for j, (base, tokens) in enumerate(plans):
                step = start + 3 * j + 1
                tree = TokenTree(PARENTS, tokens, prefix_len=base) if not net.rank else None

                def target(proposal, mask, operation=step + 1):
                    out = forward(proposal.token_ids, proposal.position_ids, mask,
                                  step_id=operation, microbatch_size=2, speculative=True,
                                  wire_mode=QuantMode.FP16)
                    if net.rank == 1:
                        rows = np.asarray(out)
                        observed.append(rows)
                        ids = np.vstack((prefix_logits, rows)).argmax(axis=1)
                        return np.eye(rows.shape[-1], dtype=np.float32)[ids]

                def bonus(token, operation=step + 2):
                    nonlocal prefix_logits
                    out = forward([token], step_id=operation, wire_mode=QuantMode.FP16)
                    if net.rank == 1:
                        prefix_logits = np.asarray(out)[0]

                q = np.eye(32, dtype=np.float32)[list(tokens)] if net.rank == 0 else None
                with net.tracer.span("compute", op="pack4_draft_step", step=step, case=case, trial=trial):
                    d = run_tree_round(net, step, cache, tree=tree, draft_probs=q,
                                       rng=np.random.default_rng(71 + j) if net.rank == 1 else None,
                                       target_forward=target if forward else None, session=session,
                                       prune_mode=case, bonus_forward=bonus if forward else None, timeout=WAIT)
                if d is not None:
                    decisions.append((tuple(d.accepted_tree_indices), d.bonus_token))
            if case == "piggyback":
                flush_tree_round(net, start + 80, cache, session=session, timeout=WAIT)
            # Include deferred publication + bonus compute in complete workload latency.
            sync.wait(WAIT)
        local_kv = None
        if net.rank:
            assert not cache.has_staged
            pages_per_layer = (cache.seq_len + cache.block_size - 1) // cache.block_size
            assert cache.used_blocks == cache.num_layers * pages_per_layer
            assert cache.free_blocks == cache.num_layers * (cache.num_blocks - pages_per_layer)
            local_kv = tuple(cache.read_layer(layer) for layer in range(cache.num_layers))
        results.append((case, observed, decisions, prefix_logits, local_kv))
    return results


def _rank_worker(rank, listeners_address, listener, size, tp, suite, checkpoint, plans, sync, output, profile):
    try:
        from minimesh.engine.hybrid_pipeline import HybridPipeline, PipelineLayout
        from minimesh.engine.safetensors_shard import LazyShardLoader
        tracer = Tracer(rank)
        draft = suite in ("prune", "prune_smoke")
        layout = PipelineLayout(size, tp_size=tp, draft=draft)
        with LocalSimTransport(rank, listeners_address, listener=listener, tracer=tracer, profile=profile) as net:
            tracer.calibrate(net, samples=3)
            shard = None
            if suite == "pure_pp":
                pipe = HybridPipeline.from_checkpoint(net, layout, checkpoint, num_blocks=16,
                                                      block_size=4, max_bytes=2 << 20,
                                                      hidden_dtype="float32", timeout=WAIT)
                logits = pipe.forward(PROMPT[:7], step_id=23, wire_mode=QuantMode.FP32)
                values = [np.asarray(logits) if logits is not None else None]
            elif suite == "adaptive_pp":
                pipe = HybridPipeline.from_checkpoint(net, layout, checkpoint, num_blocks=33,
                                                      block_size=32, max_tree_nodes=0,
                                                      max_bytes=1 << 20, timeout=WAIT)
                logits = pipe.forward(ADAPTIVE_PROMPT, step_id=24, microbatch_size=1024)
                values = [np.asarray(logits) if logits is not None else None]
            elif not draft or rank:
                plan = layout.shard_plan(rank, 4)
                shard = LazyShardLoader(checkpoint).load(plan)
            if draft:
                values = _prune(net, layout, shard, sync, plans, suite == "prune")
            elif suite == "prefill":
                values = _prefill(net, layout, shard, sync)
        output.put((rank, values, tracer.snapshot(), None))
    except BaseException:
        import sys
        detail = traceback.format_exc()
        print(detail, file=sys.stderr, flush=True)
        sync.abort()
        output.put((rank, None, None, detail))


def _cluster(size, tp, suite, checkpoint, rounds=(), *, profile=GIGE_1G):
    ctx = mp.get_context("spawn")
    sync, out = ctx.Barrier(size), ctx.Queue()
    workers = []
    results = [None] * size
    try:
        with local_listeners(size) as listeners, pytest.MonkeyPatch.context() as env:
            env.setenv("OPENBLAS_NUM_THREADS", "1")
            env.setenv("OMP_NUM_THREADS", "1")
            endpoints = [s.getsockname() for s in listeners]
            for rank, listener in enumerate(listeners):
                plan = [(r.base, r.tokens if not rank else ()) for r in rounds]
                proc = ctx.Process(target=_rank_worker, args=(rank, endpoints, listener, size, tp, suite,
                                                              checkpoint, plan, sync, out, profile))
                proc.start()
                workers.append(proc)
            for _ in workers:
                rank, values, snap, failure = out.get(timeout=150)
                assert failure is None, f"Rank {rank}: {failure}"
                results[rank] = values, snap
            for proc in workers:
                proc.join(WAIT)
                assert proc.exitcode == 0
    finally:
        for proc in workers:
            if proc.is_alive():
                proc.terminate()
            proc.join()
            proc.close()
        out.close()
        out.join_thread()
    return [r[0] for r in results], [r[1] for r in results]


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("qwen2")
    config, weights = build_fixture(path)
    return path, SequentialGQA(config, weights)


def _assert_logits(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype == np.float32
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-4)
    return float(np.abs(actual - expected).max())


def test_tp2_pp3_prefill(checkpoint):
    from tests.pack4_trace import export_benchmarks
    path, oracle = checkpoint
    # Tiny four-token packets can finish within thread scheduling jitter on
    # localhost. Preserve gigabit serialization and give this concurrency
    # fixture enough modeled propagation time to observe actual overlap.
    profile = LinkProfile(6.0, GIGE_1G.bandwidth_mbps)
    outputs, snapshots = _cluster(6, 2, "prefill", path, profile=profile)
    expected, _ = oracle.sequence(PROMPT)
    assert all(all(x is None for x in rank) for rank in outputs[1:])
    max_error = max(_assert_logits(rows, expected) for rows in outputs[0])
    metrics = export_benchmarks(
        TRACES / "sim_pack4_prefill.json", snapshots, suite="prefill", target_ranks=range(6),
        reference_rank=0, workload={"tp": 2, "pp": 3, "prompt_tokens": len(PROMPT),
                                    "microbatch_tokens": 4, "profile": profile._asdict(),
                                    "max_abs_logit_error": max_error, "hidden_dtype": "float16",
                                    "activation_wire": "FP16"})
    trials = metrics["cases"]["overlapped"]["trials"]
    assert any(row["same_rank_send_compute_overlap_us"] > 0 for row in trials)


@pytest.mark.parametrize("size", (5, 7), ids=("tp2_pp2", "tp2_pp3"))
def test_hybrid_tree_decode_and_deferred_flush(checkpoint, size):
    from tests.pack4_trace import export_benchmarks
    path, oracle = checkpoint
    gold, final_logits, final_kv = _reference_rounds(oracle)
    outputs, snapshots = _cluster(size, 2, "prune" if size == 7 else "prune_smoke", path, gold)
    max_error = 0.
    for rank, cases in enumerate(outputs):
        for case, rows, picks, final, local_kv in cases:
            if rank in (0, 1) or case == "strict_2pc":
                assert picks == [(r.accepted, r.bonus) for r in gold]
            else:
                assert picks == []
            if rank == 1:
                assert len(rows) == len(gold)
                for a, r in zip(rows, gold, strict=True):
                    max_error = max(max_error, _assert_logits(a, r.logits))
                max_error = max(max_error, _assert_logits(final, final_logits))
            if rank:
                stage, lane = divmod(rank - 1, 2)
                layer_groups = np.array_split(np.arange(len(final_kv)), (size - 1) // 2)
                heads = np.array_split(np.arange(oracle.groups), 2)[lane]
                for (k, v), layer in zip(local_kv, layer_groups[stage], strict=True):
                    for field, reference in zip((k, v), final_kv[layer]):
                        assert np.asarray(field).dtype == np.float16
                        np.testing.assert_allclose(field, reference[:, heads], atol=1e-4, rtol=0)
    if size == 7:
        metrics = export_benchmarks(
            TRACES / "sim_pack4_prune.json", snapshots, suite="prune",
            target_ranks=range(1, size), reference_rank=0,
            workload={"tp": 2, "pp": 3, "profile": GIGE_1G._asdict(),
                      "prompt_tokens": 6, "nodes_per_tree": len(PARENTS), "microbatch_nodes": 2,
                      "accepted_lengths": [len(r.accepted) for r in gold],
                      "max_abs_logit_error": max_error, "activation_wire": "FP16",
                      "complete_workload_includes": "final bonus KV, flush, and rank barrier"})
        for case, count in (("strict_2pc", 2), ("piggyback", 0)):
            for trial in metrics["cases"][case]["trials"]:
                exchanges = trial["standalone_prune_exchanges_per_step"]
                assert len(exchanges) >= len(gold) and set(exchanges.values()) == {count}


def test_four_stage_pure_pp_quantized_checkpoint(tmp_path):
    c, w = build_fixture(tmp_path, family="qwen3", quantized=True)
    outputs, _ = _cluster(4, 1, "pure_pp", tmp_path)
    expected, _ = SequentialGQA(c, w, precision="float32").sequence(PROMPT[:7])
    _assert_logits(outputs[0][0], expected)


def test_default_adaptive_wire_switches_between_pipeline_microbatches(tmp_path):
    cfg, weights = build_fixture(tmp_path)
    cfg["max_position_embeddings"] = 1056
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    outputs, snapshots = _cluster(2, 1, "adaptive_pp", tmp_path)
    packets = [e["args"] for e in snapshots[0]["events"]
               if e["name"] == "net_send" and e["args"]["msg_type"] == "PP_ACTIVATION"]
    packets.sort(key=lambda p: p["step"])
    assert [(tuple(p["shape"]), p["mode"]) for p in packets] == [
        ((1024, 64), "INT8"), ((3, 64), "FP16")]

    def reference_boundary(layer, position, hidden):
        if layer != 1 or position >= 1024:
            return hidden
        # The first PP stage ends after layer 1. Round each token separately,
        # including the decode back to its logical FP16 dtype on the receiver.
        peak = np.max(np.abs(hidden))
        scale = peak / np.float32(127) if peak else np.float32(1)
        return (np.rint(hidden / scale).clip(-127, 127) * scale).astype(np.float16).astype(np.float32)

    model = SequentialGQA(cfg, weights)
    expected, _ = model.sequence(ADAPTIVE_PROMPT, reference_boundary)
    plain, _ = model.sequence(ADAPTIVE_PROMPT)
    actual = outputs[0][0]
    _assert_logits(actual, expected)
    uncompressed_error = np.max(np.abs(actual - plain))
    assert 1e-4 < uncompressed_error < 1e-3
