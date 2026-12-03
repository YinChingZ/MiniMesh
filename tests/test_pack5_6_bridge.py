"""A four-layer mixed decoder, its independent token-at-a-time oracle, and real PP."""

from concurrent.futures import ThreadPoolExecutor
import json
from math import ceil
import platform

import numpy as np
import pytest

from minimesh.core.protocol import WirePolicy
from minimesh.engine.distributed import TreeSession, flush_tree_round, run_tree_round
from minimesh.engine.hybrid_pipeline import HybridPipeline, PipelineLayout
from minimesh.engine.speculative_tree import TokenTree, VerificationResult, build_tree_attention_mask
from minimesh.profiler.tracer import Tracer, export_trace
from minimesh.transport.local_sim import GIGE_1G
from tests.safetensors_fixture import write_safetensors_file
from tests.test_pack1_foundation import _local_pool

H, D, VOCAB = 128, 32, 12
KINDS = ("linear_attention", "full_attention", "linear_attention", "full_attention")
PARENTS = (-1, -1, 0, 1, 3, 2)
PATHS = ((1, 3, 4), (), (0,), (0, 2, 5))
PROMPT = tuple((5 * i + 2) % VOCAB for i in range(514))


def _checkpoint(path):
    """Real hybrid safetensors shapes. A separate shard holds each decoder layer."""
    cfg = dict(model_type="qwen3_5", vocab_size=VOCAB, hidden_size=H, head_dim=D,
               num_key_value_heads=1, num_attention_heads=H // D, num_hidden_layers=len(KINDS),
               intermediate_size=16, max_position_embeddings=576, attention_bias=False,
               tie_word_embeddings=False, rms_norm_eps=1e-6, rope_theta=10000.0,
               rope_parameters={"type": "default", "partial_rotary_factor": 1.0, "rope_theta": 10000.0},
               layer_types=list(KINDS), full_attention_interval=2, linear_conv_kernel_dim=3,
               linear_num_key_heads=1, linear_num_value_heads=1, linear_key_head_dim=D,
               linear_value_head_dim=D)
    (path / "config.json").write_text(json.dumps(cfg))
    rng = np.random.default_rng(843)
    embedding = rng.integers(-19, 20, (VOCAB, H)).astype(np.float16) / np.float16(32)
    head = rng.choice(np.array([-1, 0, 1], np.float16), size=(VOCAB, H)) / np.float16(16)
    index = {}

    def store(file, weights):
        write_safetensors_file(path / file, weights.items())
        index.update(dict.fromkeys(weights, file))

    store("endpoints.safetensors", {"model.embed_tokens.weight": embedding,
                                     "model.norm.weight": np.ones(H, np.float16),
                                     "lm_head.weight": head})
    for layer, kind in enumerate(KINDS):
        shapes = {"input_layernorm.weight": (H,), "post_attention_layernorm.weight": (H,),
                  "mlp.gate_proj.weight": (16, H), "mlp.up_proj.weight": (16, H),
                  "mlp.down_proj.weight": (H, 16)}
        if kind == "full_attention":
            shapes.update({"self_attn.q_proj.weight": (2 * H, H), "self_attn.k_proj.weight": (D, H),
                           "self_attn.v_proj.weight": (D, H), "self_attn.o_proj.weight": (H, H),
                           "self_attn.q_norm.weight": (D,), "self_attn.k_norm.weight": (D,)})
        else:
            shapes.update({"linear_attn.in_proj_qkv.weight": (3 * D, H),
                           "linear_attn.in_proj_z.weight": (D, H), "linear_attn.in_proj_b.weight": (1, H),
                           "linear_attn.in_proj_a.weight": (1, H), "linear_attn.out_proj.weight": (H, D),
                           "linear_attn.norm.weight": (D,), "linear_attn.conv1d.weight": (3 * D, 3, 1),
                           "linear_attn.A_log": (1,), "linear_attn.dt_bias": (1,)})
        weights = {}
        for suffix, shape in shapes.items():
            value = (np.full(shape, (layer + 1) / 8, np.float16) if len(shape) == 1 else
                     rng.uniform(-1/16, 1/16, shape).astype(np.float16))
            weights[f"model.layers.{layer}.{suffix}"] = value
        store(f"layer-{layer}.safetensors", weights)
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    return embedding, head


class _FakeNative:
    """Injected layer runtime. Attention consumes a visible sequence and recurrence has two carries."""

    def __init__(self, shard):
        self.shard = shard
        self.layer_types = {i: KINDS[i] for i in range(shard.plan.layer_start, shard.plan.layer_stop)}
        self.gains = {}
        for layer in self.layer_types:
            self.gains[layer] = np.asarray(shard.tensors[f"model.layers.{layer}.input_layernorm.weight"])[0]
        expected = set(self.layer_types)
        observed = {int(k.split(".")[2]) for k in shard.tensors if k.startswith("model.layers.")}
        assert observed == expected
        assert ("model.embed_tokens.weight" in shard.tensors) == (0 in expected)
        assert ("lm_head.weight" in shard.tensors) == (len(KINDS) - 1 in expected)

    def embed(self, ids):
        return np.asarray(self.shard.tensors["model.embed_tokens.weight"])[np.asarray(ids)]

    def logits(self, hidden):
        return np.asarray(hidden, dtype=np.float32) @ np.asarray(self.shard.tensors["lm_head.weight"], dtype=np.float32).T

    def initial_recurrent_state(self, layer, dtype="float16"):
        return np.zeros((2, D), np.float32), np.zeros(D, np.float32)

    def linear(self, layer, hidden, *, state):
        delay, memory = state
        out = np.array(hidden, dtype=np.float32, copy=True)
        for row in out:
            current = row[:D].copy()
            memory = .5 * memory + self.gains[layer] * (delay[0] + current)
            delay = np.stack((delay[1], current))
            row[:D] += memory
        return out.astype(np.float16), (delay, memory)

    def full(self, layer, hidden, *, prefix_k, prefix_v, offset, mask=None):
        # Uniform softmax over allowed keys. Values depend on the absolute positions.
        x = np.array(hidden, dtype=np.float32, copy=True)
        positions = (np.arange(offset, offset + len(hidden)) % 7).astype(np.float32)
        keys = (x[:, :D] + positions[:, None] / 32).astype(np.float16)[:, None, :]
        values = (x[:, :D] * self.gains[layer] + positions[:, None] / 64).astype(np.float16)[:, None, :]
        past = np.concatenate((prefix_v, values)) if prefix_v is not None else values
        if mask is None:
            mask = np.arange(len(past))[None, :] <= offset + np.arange(len(hidden))[:, None]
        assert mask.shape == (len(hidden), len(past))
        total = np.where(mask[..., None], past[None, :, 0, :].astype(np.float32), 0).sum(axis=1)
        x[:, :D] += total / mask.sum(axis=1, dtype=np.float32)[:, None]
        return x.astype(np.float16), keys, values


class _Reference:
    """Independent, unbatched four-layer forward. Each branch restarts from its parent's history."""

    def __init__(self, embeddings, head):
        self.embeddings = embeddings
        self.head = head.astype(np.float32)

    def empty(self):
        return tuple((np.zeros((2, D), np.float32), np.zeros(D, np.float32)) if kind == "linear_attention"
                     else ((), ()) for kind in KINDS)

    def step(self, token, history, *, int8=False):
        x = self.embeddings[token].copy()
        updated = []
        for layer, prior in enumerate(history):
            gain = np.float32((layer + 1) / 8)
            row = x.astype(np.float32)
            if layer in (0, 2):
                two, carry = prior
                new_carry = carry / 2 + (row[:D] + two[0]) * gain
                updated.append((np.array([two[-1], row[:D]]), new_carry))
                row[:D] += new_carry
            else:
                prev_keys, prev_values = prior
                pos = len(prev_values) % 7
                key = (row[:D] + np.float32(pos / 32)).astype(np.float16)
                val = (row[:D] * gain + np.float32(pos / 64)).astype(np.float16)
                values = (*prev_values, val)
                updated.append(((*prev_keys, key), values))
                row[:D] += np.mean(np.stack(values).astype(np.float32), axis=0)
            x = row.astype(np.float16)
            if layer == 1 and int8:
                wide = x.astype(np.float32)
                scale = np.abs(wide).max() / np.float32(127)
                x = (np.rint(wide / scale).clip(-127, 127) * scale).astype(np.float16)
        return self.head @ x.astype(np.float32), tuple(updated)


def _same(value, expected):
    value = np.asarray(value)
    assert value.dtype == expected.dtype and value.shape == expected.shape
    np.testing.assert_allclose(value, expected, rtol=0, atol=1e-6)


def _cache_matches(cache, first_layer, history, seq_len):
    assert cache.seq_len == seq_len and not cache.has_staged
    assert cache.used_blocks == ceil(seq_len / 8)  # One paged (full-attention) layer on this stage.
    for i in (first_layer, first_layer + 1):
        if KINDS[i] == "linear_attention":
            for actual, ref in zip(cache.recurrent_state(i), history[i], strict=True):
                _same(actual, ref)
        else:
            for actual, ref in zip(cache.read_layer(i), history[i], strict=True):
                _same(actual, np.stack(ref)[:, None, :])


def test_mixed_delegate_pipeline_tree_rollback_and_adaptive_wire(tmp_path):
    reference = _Reference(*_checkpoint(tmp_path))
    prefix, expected_prefill = reference.empty(), []
    for i, token in enumerate(PROMPT):
        row, prefix = reference.step(token, prefix, int8=i < 512)
        expected_prefill.append(row)
    rounds, count = [], len(PROMPT)
    for iteration, path in enumerate(PATHS):
        tokens = tuple((3 * j + iteration + 1) % VOCAB for j in range(len(PARENTS)))
        tree = TokenTree(PARENTS, tokens, count)
        states, rows = [], []
        for parent, token in zip(PARENTS, tokens):
            row, state = reference.step(token, prefix if parent == -1 else states[parent])
            rows.append(row)
            states.append(state)
        bonus = (iteration + 6) % VOCAB
        rounds.append((tree, path, bonus, prefix, np.stack(rows)))
        _, prefix = reference.step(bonus, states[path[-1]] if path else prefix)
        count += len(path) + 1
    final, final_state = reference.step(10, prefix)
    layout = PipelineLayout(3, draft=True)
    with _local_pool(layout.world_size, GIGE_1G) as nets, ThreadPoolExecutor(layout.world_size) as workers:
        def run(rank):
            net = nets[rank]
            net.tracer = Tracer(rank)
            net.tracer.calibrate(net, samples=1)
            pipe = None
            if rank in layout.targets:
                pipe = HybridPipeline.from_checkpoint(
                    net, layout, tmp_path, model_engine="mlx_lm", native_provider=_FakeNative,
                    num_blocks=72, block_size=8, max_bytes=2 << 20, max_tree_nodes=8)
                actual = pipe.forward(PROMPT, step_id=1, microbatch_size=512, overlap=True,
                                      wire_mode=WirePolicy.ADAPTIVE)
                if rank == layout.targets.start:
                    _same(actual, np.stack(expected_prefill))
                else:
                    assert actual is None
            session = TreeSession()
            selected = []
            for i, (tree, path, bonus, before, expected) in enumerate(rounds):
                step = 10 * (i + 1)

                def target(proposal, mask):
                    _cache_matches(pipe.cache, 2 * (rank - 1), before, proposal.prefix_len)
                    return pipe.forward(proposal.token_ids, proposal.position_ids, mask, step_id=step + 1,
                                        microbatch_size=2, overlap=True, speculative=True)

                def verify(proposal, output):
                    assert tuple(proposal.parent_indices) == PARENTS
                    _same(output, expected)
                    return VerificationResult(path, bonus)

                def append_bonus(token, tag=step + 2):
                    pipe.forward([token], step_id=tag)

                decision = run_tree_round(net, step, pipe.cache if pipe else None, tree=tree if rank == 0 else None,
                                          session=session, target_forward=target if pipe else None, verify=verify,
                                          bonus_forward=append_bonus if pipe else None, timeout=10)
                if decision is not None:
                    selected.append((tuple(decision.accepted_tree_indices), decision.bonus_token))
            flush_tree_round(net, 100, pipe.cache if pipe else None, session=session, timeout=10)
            if pipe:
                base = 2 * (rank - 1)
                _cache_matches(pipe.cache, base, prefix, count)
                actual = pipe.forward([10], step_id=101)
                if rank == layout.targets.start:
                    _same(actual[0], final)
                _cache_matches(pipe.cache, base, final_state, count + 1)
            return selected, net.tracer.snapshot()

        results = [workers.submit(run, rank) for rank in range(layout.world_size)]
        outputs = [job.result(45) for job in results]
    decisions = [(path, bonus) for _, path, bonus, _, _ in rounds]
    assert [choices for choices, _ in outputs] == [decisions, decisions, []]
    path = tmp_path / "mixed.json"
    export_trace(path, [snapshot for _, snapshot in outputs])
    events = json.loads(path.read_bytes())["traceEvents"]
    data = [e for e in events if e.get("name") == "net_send"
            and e["args"].get("msg_type") == "PP_ACTIVATION"]
    assert {e["pid"] for e in data} == {1}
    assert {e["args"]["mode"] for e in data} == {"FP16", "INT8"}
    assert any(e.get("name") == "kv_prune" for e in events)
    stages = [e for e in events if e.get("args", {}).get("op") == "pipeline_stage"]
    assert {e["pid"] for e in stages} == set(layout.targets)
    prefill = {e["args"]["step"]: (e["args"]["mode"], tuple(e["args"]["shape"])) for e in data
               if e["args"]["step"] >> 16 == 1}
    assert prefill == {1 << 16: ("INT8", (512, H)), (1 << 16) + 1: ("FP16", (2, H))}
    assert {(e["pid"], e["args"]["microbatch"]) for e in stages if e["args"]["step"] == 1} == {
        (rank, batch) for rank in layout.targets for batch in range(2)}


def test_delegate_stage_reads_only_its_two_layer_payloads(tmp_path, monkeypatch):
    from tests.safetensors_fixture import read_full_checkpoint
    from tests.test_pack4_loader import _observe_file_reads

    _checkpoint(tmp_path)
    _, extents = read_full_checkpoint(tmp_path)
    paths = {file for file, _, _, _ in extents.values()}
    header_ends = {file: end for file, _, _, end in extents.values()}
    layout = PipelineLayout(2)
    with _local_pool(layout.world_size) as nets:
        for net in nets:
            created = []

            def factory(shard):
                module = _FakeNative(shard)
                created.append(tuple(module.layer_types))
                return module

            with monkeypatch.context() as patch:
                reads = _observe_file_reads(patch, paths)
                HybridPipeline.from_checkpoint(net, layout, tmp_path, model_engine="mlx_lm",
                                               native_provider=factory, num_blocks=8, block_size=8,
                                               max_bytes=2 << 20, max_tree_nodes=6)
            owned = layout.shard_plan(net.rank, len(KINDS))
            assert created == [tuple(range(owned.layer_start, owned.layer_stop))]
            # Embed and final head share one file. Compare physical coverage at byte resolution.
            actual = {p: np.zeros(p.stat().st_size, dtype=bool) for p in paths}
            expected = {p: np.zeros_like(mask) for p, mask in actual.items()}
            for file, lo, hi in reads:
                actual[file][max(lo, header_ends[file]):hi] = True
            for name, (file, lo, hi, _) in extents.items():
                if name.startswith("model.layers."):
                    if int(name.split(".")[2]) not in created[0]:
                        continue
                elif (name.startswith("model.embed_tokens.")) != (net.rank == 0):
                    continue
                expected[file][lo:hi] = True
            for file in paths:
                np.testing.assert_array_equal(actual[file], expected[file], err_msg=file.name)


@pytest.mark.skipif((platform.system(), platform.machine()) != ("Darwin", "arm64"),
                    reason="native gated-delta parity requires Apple Silicon and pinned mlx-lm")
def test_pinned_native_qwen35_mixed_logits_against_unsharded_model(tmp_path, monkeypatch):
    mx = pytest.importorskip("mlx.core")
    upstream = pytest.importorskip("mlx_lm.models.qwen3_5")
    from minimesh.engine.mlxlm_native import check_native_installation
    from tests.safetensors_fixture import read_full_checkpoint

    check_native_installation()
    monkeypatch.setenv("MINIMESH_BACKEND", "mlx")
    _checkpoint(tmp_path)
    config = json.loads((tmp_path / "config.json").read_text())
    full = upstream.TextModel(upstream.TextModelArgs.from_dict(config))
    physical, _ = read_full_checkpoint(tmp_path)
    full.load_weights(list(full.sanitize({k: mx.array(v) for k, v in physical.items()}).items()), strict=True)
    full.eval()

    def oracle(tokens):
        native_cache = full.make_cache()
        logits = []
        for token in tokens:
            row = full(mx.array([[token]], dtype=mx.int32), cache=native_cache)[0, 0]
            mx.eval(row)
            logits.append(np.asarray(row).astype(np.float32))
        return np.stack(logits)

    # A sole target owns all four tiny layers. The oracle uses pinned mlx-lm's
    # own cache and evaluates each branch independently, one token at a time.
    prompt = (2, 7, 4)
    nodes = (5, 6, 10, 8, 1, 9)
    tree = TokenTree(PARENTS, nodes, len(prompt))
    with _local_pool(2) as (_, target):
        pipe = HybridPipeline.from_checkpoint(target, PipelineLayout(2, draft=True), tmp_path,
                                              model_engine="mlx_lm", block_size=4, num_blocks=8,
                                              max_bytes=2 << 20, max_tree_nodes=8)
        actual = pipe.forward(prompt, microbatch_size=1, step_id=0)
        np.testing.assert_allclose(np.asarray(actual), oracle(prompt), atol=1e-4, rtol=0)
        mask = build_tree_attention_mask(len(prompt), PARENTS, backend=pipe.backend)
        branches = []
        for parent, token in zip(PARENTS, nodes):
            branches.append((prompt if parent == -1 else branches[parent]) + (token,))
        actual = pipe.forward(nodes, tree.position_ids, mask, microbatch_size=2, speculative=True, step_id=1)
        np.testing.assert_allclose(np.asarray(actual), np.stack([oracle(path)[-1] for path in branches]),
                                   atol=1e-4, rtol=0)
        pipe.cache.commit_accepted_path((1, 3, 4), len(prompt))
        followup = pipe.forward([3], step_id=2)
        np.testing.assert_allclose(np.asarray(followup)[0], oracle(branches[4] + (3,))[-1], atol=1e-4, rtol=0)
