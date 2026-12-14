import struct

import pytest

from minimesh.core.backend import get_backend
from minimesh.engine.mlxlm_bridge import NativePPCache
from minimesh.engine.speculative_tree import verify_greedy_chain


@pytest.mark.parametrize("draft,predictions,output", [
    ([], [7], [7]), ([1, 2], [7, 2, 3], [7]),
    ([1, 2], [1, 7, 3], [1, 7]), ([1, 2], [1, 2, 7], [1, 2, 7])])
def test_greedy_prefix(draft, predictions, output):
    assert verify_greedy_chain(draft, predictions) == output
    with pytest.raises(ValueError):
        verify_greedy_chain(draft, predictions[:-1])


def test_chain_wire():
    be = get_backend()
    packed = be.greedy_chain_bytes(be.array([[0., 4.], [3., 1.]]))
    assert be.to_bytes(packed, "uint8") == struct.pack("<II", 1, 0)


@pytest.mark.parametrize("keep", [1, 2, 5])
def test_captured_prefix_matches_independent_native_block(keep):
    mx = pytest.importorskip("mlx.core")
    from mlx_lm.models.qwen3_5 import TextModelArgs, DecoderLayer
    from mlx_lm.models.cache import ArraysCache, KVCache

    be = get_backend("mlx")
    args = TextModelArgs(hidden_size=32, num_attention_heads=1, intermediate_size=48,
                         linear_num_key_heads=1, linear_num_value_heads=2,
                         linear_key_head_dim=32, linear_value_head_dim=32)
    block = DecoderLayer(args, 0)
    block.eval()
    x = mx.random.normal((1, 9, 32))
    actual, expected = ArraysCache(2), ArraysCache(2)
    for c in (actual, expected):
        mx.eval(block(x[:, :3], cache=c), c.state)
    out, checkpoints = be.qwen35_chain_block(block, x[:, 3:8], actual)
    ref = block(x[:, 3:3+keep], cache=expected)
    kv = KVCache()
    kv.offset = 8
    cache = NativePPCache.__new__(NativePPCache)
    cache.blocks, cache.seq_len = [(None, actual, True), (None, kv, False)], 8
    cache.history = [[pair] for pair in checkpoints]
    mx.eval(out, cache.history, ref, expected.state)
    cache.commit_chain(keep)
    assert kv.offset == cache.seq_len == 3 + keep and cache.history == []
    for observed, wanted in ((out[:, :keep], ref), (actual[0], expected[0]), (actual[1], expected[1]),
                             (block(x[:, 8:], cache=actual), block(x[:, 8:], cache=expected))):
        assert mx.allclose(observed, wanted, atol=1e-5).item()


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("rows", [4, 5, 7])
def test_joint_affine_preserves_native_single_row_rounding(bits, rows):
    mx = pytest.importorskip("mlx.core")
    from mlx import nn

    be = get_backend("mlx")
    layer = nn.QuantizedLinear.from_linear(nn.Linear(5120, 256, bias=False), group_size=64, bits=bits)
    layer.scales = layer.scales.astype(mx.bfloat16)
    layer.biases = layer.biases.astype(mx.bfloat16)
    x = mx.random.normal((1, rows, 5120)).astype(mx.bfloat16)
    expected = mx.concatenate([layer(x[:, i:i+1]) for i in range(rows)], axis=1)
    assert mx.array_equal(be.chain_projection(layer, x), expected).item()


def test_confidence_is_stable_fp32_softmax():
    be = get_backend()
    row = be.array([[1001., 1001., 1000.]], "float32")
    import math
    assert be.top1_probability(row).item() == pytest.approx(1 / (2 + math.exp(-1)))


@pytest.mark.parametrize("threshold,lo,hi", [(1.1, 1, 6), (float("nan"), 1, 6),
                                              (0.5, 0, 6), (0.5, 5, 4), (0.5, 1, 7)])
def test_adaptive_bounds(threshold, lo, hi):
    from minimesh.engine.speculative_tree import DraftConfidence
    with pytest.raises(ValueError):
        DraftConfidence(threshold, lo, hi)


def test_adaptive_history_applies_floor_and_rechecks_retained_rows():
    from types import SimpleNamespace
    from minimesh.engine.joint_draft import JointDraft
    from minimesh.engine.speculative_tree import DraftConfidence

    cache = NativePPCache.__new__(NativePPCache)
    cache.blocks, cache.history, cache.seq_len = [], [], 0
    draft = JointDraft(SimpleNamespace(cache=cache), DraftConfidence(.55, 2, 4))
    reads = []

    def forward(ids, *, capture):
        token, = ids
        reads.append(token)
        cache.history.append([])
        cache.seq_len += 1
        return token + 1, .55 if token < 2 else .3

    draft.forward = forward
    assert draft.propose(0, 4) == [1, 2, 3]
    assert not draft.policy.allows_prefetch(draft.confidences[-1])
    assert draft.policy.allows_prefetch(.55)
    # An optimistic history can contain rows after a new round's stop point.
    draft.extend(0, 5)
    before = reads.copy()
    assert draft.commit(1, 1)
    assert draft.propose(1, 4) == [2, 3]
    assert not draft.commit(1, 99)
    assert reads == before and cache.seq_len == 2 and not cache.history
    assert not draft.confidences and draft.propose(99, 1) == [100]


def test_adaptive_rounds_match_independent_greedy_with_gated_prefetch(monkeypatch):
    from collections import defaultdict
    from contextlib import nullcontext
    from types import SimpleNamespace
    from minimesh.bench import workloads
    from minimesh.engine.joint_draft import JointDraft
    from minimesh.engine.speculative_tree import DraftConfidence

    # Target increments every token. The draft disagrees on every fifth input.
    class Channel:
        def dispatch(self, step, base, keep, ids):
            self.rows = ids
            return []

        def predictions(self, step, rows):
            assert len(self.rows) == rows
            return [i + 1 for i in self.rows]

    monkeypatch.setattr(workloads, "JointChainChannel", lambda *args, **kwargs: Channel())
    monkeypatch.setattr(workloads, "_span", lambda *args, **kwargs: nullcontext())
    cache = NativePPCache.__new__(NativePPCache)
    cache.blocks, cache.history, cache.seq_len = [], [], 1
    policy = DraftConfidence(.60, 1, 3)
    draft = JointDraft(SimpleNamespace(cache=cache), policy)

    def forward(ids, *, capture):
        i, = ids
        cache.history.append([])
        cache.seq_len += 1
        return i + (2 if i % 5 == 0 else 1), .4 if i % 7 == 1 else .9

    draft.forward = forward
    opts = SimpleNamespace(timeout=3, draft_depth=3, decode_tokens=32, confidence=policy, ring_joint=False)
    stats = defaultdict(int, rounds=[])
    emitted = [1]
    workloads._joint_tail(SimpleNamespace(rank=0), None, opts, [0], emitted, stats, [], draft)
    assert emitted == list(range(1, 33))
    assert cache.seq_len == 32 and not cache.history
    rounds = stats["rounds"]
    assert any(r["prefetch"] for r in rounds)
    assert any(r["leaf_confidence"] == .4 for r in rounds)
    assert all(not r["prefetch"] for r in rounds if r["leaf_confidence"] == .4)
    assert stats["drafted_tokens"] == sum(len(r["proposed"]) for r in rounds)


@pytest.mark.parametrize("keep", [1, 3, 5])
def test_moe_chain_restores_native_greedy_prefix_without_weight_access(keep):
    from time import perf_counter_ns
    from types import SimpleNamespace
    mx = pytest.importorskip("mlx.core")
    from mlx import nn
    from mlx_lm.models.qwen3_5_moe import Model, ModelArgs
    from minimesh.engine.mlxlm_bridge import MLXLMShardAdapter

    mx.random.seed(81)
    model = Model(ModelArgs("qwen3_5_moe", dict(
        hidden_size=64, num_hidden_layers=2, full_attention_interval=2, vocab_size=128,
        num_attention_heads=2, num_key_value_heads=1, head_dim=32,
        linear_num_key_heads=1, linear_num_value_heads=2, linear_key_head_dim=32,
        linear_value_head_dim=32, num_experts=4, num_experts_per_tok=2,
        moe_intermediate_size=64, shared_expert_intermediate_size=64)))
    model.set_dtype(mx.bfloat16)
    nn.quantize(model, bits=4, group_size=32, class_predicate=lambda _, m:
                hasattr(m, "to_quantized") and m.weight.shape[-1] % 32 == 0)
    text = model.language_model
    reference, working = model.make_cache(), model.make_cache()
    cache = NativePPCache.__new__(NativePPCache)
    cache.blocks = [(layer, state, layer.is_linear) for layer, state in zip(text.layers, working)]
    cache.capacity, cache.seq_len, cache.chain_window, cache.history = 72, 0, 5, []
    be = get_backend("mlx")
    stage = MLXLMShardAdapter.__new__(MLXLMShardAdapter)
    stage.backend, stage.cache, stage.config, stage.hidden_dtype = be, cache, text.args, "bfloat16"
    stage.runtime = SimpleNamespace(args=text.args)

    def stage_ids(ids, capture=False):
        hidden = text.model.embed_tokens(mx.array(ids))
        out = stage.committed_hidden(hidden, range(cache.seq_len, cache.seq_len + len(ids)), None, capture=capture)
        logits = be.chain_projection(text.lm_head, text.model.norm(out))
        mx.eval(logits, cache.evaluation_state(), cache.history)
        return mx.argmax(logits, axis=-1).tolist()

    prompt, rows = [3, 8, 9], [12, 16, 22, 40, 3]
    mx.eval(model(mx.array([prompt]), cache=reference))
    stage_ids(prompt)
    candidates = stage_ids(rows, capture=True)
    for i in range(keep):
        actual = mx.argmax(model(mx.array([[rows[i]]]), cache=reference), axis=-1).item()
        assert actual == candidates[i]

    class ForbiddenWeights:
        def __getattribute__(self, name):
            raise AssertionError(f"weight access during commit: {name}")

        def __call__(self, *args):
            raise AssertionError("bonus forward during commit")

    blocks = cache.blocks
    cache.blocks = [(ForbiddenWeights(), state, linear) for _, state, linear in blocks]
    start = perf_counter_ns()
    cache.commit_chain(keep)
    elapsed = (perf_counter_ns() - start) / 1e6
    assert elapsed < 2 and cache.seq_len == len(prompt) + keep
    print(f"MoE keep={keep}: commit {elapsed:.4f} ms")
    cache.blocks = blocks
    token = candidates[keep - 1]
    for _ in range(64):
        expected = mx.argmax(model(mx.array([[token]]), cache=reference), axis=-1).item()
        assert stage_ids([token]) == [expected]
        token = expected
