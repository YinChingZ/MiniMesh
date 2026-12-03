"""Independent cached Transformer oracle and a real seven-process tree decode."""

from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass
from math import ceil

import numpy as np
import pytest

from minimesh.engine.speculative_tree import (
    DraftProposals, TokenTree, build_tree_attention_mask, verify_tree_lossless,
)
from minimesh.transport.local_sim import GIGE_1G, LocalSimTransport, local_listeners


VOCAB = 17
HEAD_DIM = 4
BLOCK = 3
PROMPT = (4, 2, 9, 1)
PARENTS = (-1, -1, 0, 1, 1, 3, 4)
# Ordered siblings require noncontiguous gathers. The final round ends mid-branch.
PATHS = ((1, 4, 6), (0,), (), (1, 3, 5), (1, 4))
WAIT = 30


class TinyTransformer:
    """One multi-head causal block with a head-local residual MLP and vocabulary readout.

    The model stores KV in FP16. It sums FP32 head contributions in the mask oracle.
    The sharded oracle rounds each contribution to the FP16 wire dtype first.
    Attention and projections use FP64 internally.
    """

    def __init__(self, heads, readout_dtype):
        self.heads = heads
        self.readout_dtype = readout_dtype
        rng = np.random.default_rng(2026)
        width = 8
        self.embedding = rng.normal(0, 0.6, (VOCAB, width))
        self.position = rng.normal(0, 0.5, (128, width))
        self.q, self.k, self.v, self.skip = rng.normal(0, 0.5, (4, heads, width, HEAD_DIM))
        self.ff1 = rng.normal(0, 0.4, (heads, HEAD_DIM, 2 * HEAD_DIM))
        self.ff2 = rng.normal(0, 0.4, (heads, 2 * HEAD_DIM, HEAD_DIM))
        self.output = rng.normal(0, 0.45, (heads, HEAD_DIM, VOCAB))

    def empty(self):
        shape = (0, self.heads, HEAD_DIM)
        return np.empty(shape, np.float16), np.empty(shape, np.float16)

    def sequential_step(self, token, prefix, attention_kv=None):
        """Append exactly one token, using only the linear prefix and its length."""
        old_k, old_v = prefix
        x = self.embedding[token] + self.position[len(old_k)]
        key = np.array([x @ w for w in self.k], np.float16)[None]
        val = np.array([x @ w for w in self.v], np.float16)[None]
        if attention_kv is not None:
            key, val = attention_kv(key, val, [len(old_k)])
        keys = np.append(old_k, key, axis=0)
        vals = np.append(old_v, val, axis=0)
        logits = np.zeros(VOCAB, dtype=np.float32)
        for h in range(self.heads):
            scores = keys[:, h].astype(np.float64) @ (x @ self.q[h]) / np.sqrt(HEAD_DIM)
            weights = np.exp(scores - scores.max())
            attn = (weights / weights.sum()) @ vals[:, h].astype(np.float64)
            hidden = x @ self.skip[h] + attn
            hidden += np.tanh(hidden @ self.ff1[h]) @ self.ff2[h]
            logits += (hidden @ self.output[h]).astype(self.readout_dtype)
        return logits, (keys, vals)

    def parallel(self, tokens, positions, visible, prefix, heads, attention_kv=None):
        """A single attention matrix multiplication for all query nodes of each local head."""
        x = self.embedding[list(tokens)] + self.position[list(positions)]
        query = np.einsum("nd,hdf->nhf", x, self.q[heads])
        keys = np.einsum("nd,hdf->nhf", x, self.k[heads]).astype(np.float16)
        vals = np.einsum("nd,hdf->nhf", x, self.v[heads]).astype(np.float16)
        visible_k, visible_v = (keys, vals) if attention_kv is None else attention_kv(keys, vals, positions)
        all_k = np.concatenate((prefix[0], visible_k)).astype(np.float64)
        all_v = np.concatenate((prefix[1], visible_v)).astype(np.float64)
        scores = np.einsum("nhd,shd->hns", query, all_k) / np.sqrt(HEAD_DIM)
        scores = np.where(visible[None], scores, -np.inf)
        exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
        attn = np.einsum("hns,shd->nhd", exp / exp.sum(axis=-1, keepdims=True), all_v)
        hidden = attn + np.einsum("nd,hdf->nhf", x, self.skip[heads])
        ff = np.tanh(np.einsum("nhd,hdf->nhf", hidden, self.ff1[heads]))
        hidden += np.einsum("nhf,hfd->nhd", ff, self.ff2[heads])
        parts = np.einsum("nhd,hdv->nhv", hidden, self.output[heads]).astype(self.readout_dtype)
        return parts, (keys, vals)


def tiny_reference_model(heads=3, readout_dtype=np.float32):
    return TinyTransformer(heads, readout_dtype)


def _prefill(model, tokens):
    prefix = model.empty()
    logits = None
    for token in tokens:
        logits, prefix = model.sequential_step(token, prefix)
    return logits, prefix


def _ancestry(parents, node):
    indices = []
    while node >= 0:
        indices.append(node)
        node = parents[node]
    return indices[::-1]


def _branch_logits(model, prefix, tokens, parents, attention_kv=None):
    rows = []
    for i in range(len(parents)):
        cache = prefix
        for ancestor in _ancestry(parents, i):
            logits, cache = model.sequential_step(tokens[ancestor], cache, attention_kv)
        rows.append(logits)
    return np.stack(rows)


def _assert_logits(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype == np.float32
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=0)


@pytest.mark.parametrize("prompt", [(), PROMPT])
def test_one_tree_pass_matches_every_sequential_branch(prompt):
    model = tiny_reference_model()
    _, prefix = _prefill(model, prompt)
    tokens = (5, 6, 7, 8, 9, 10, 11)
    tree = TokenTree(PARENTS, tokens, prefix_len=len(prompt))
    mask = np.asarray(build_tree_attention_mask(len(prompt), tree.parent_indices))
    expected_mask = np.zeros((len(tokens), len(prompt) + len(tokens)), dtype=bool)
    expected_mask[:, :len(prompt)] = True
    for i in range(len(tokens)):
        path = _ancestry(PARENTS, i)
        expected_mask[i, len(prompt) + np.array(path)] = True
        assert tree.position_ids[i] == len(prompt) + len(path) - 1
    assert mask.dtype == np.bool_
    np.testing.assert_array_equal(mask, expected_mask)

    parts, _ = model.parallel(tokens, tree.position_ids, mask, prefix, slice(None))
    logits = parts.sum(axis=1, dtype=np.float32)
    expected = _branch_logits(model, prefix, tokens, PARENTS)
    _assert_logits(logits, expected)


def test_quantized_tree_attention_and_partial_commit_at_sink_boundary():
    from minimesh.engine.paged_kv import PagedKVCache

    model = tiny_reference_model()
    sink = 4
    prompt = PROMPT[:sink - 1]
    cache = PagedKVCache(1, 6, BLOCK, model.heads, HEAD_DIM, max_bytes=1 << 16,
                         quantize=True, sink_tokens=sink)

    def reference_precision(keys, vals, positions):
        # Linear oracle: store one scale per head and field, decode the codes
        # before attention, including for the token currently querying itself.
        result = []
        for field in (keys, vals):
            stored = field.copy()
            for i, position in enumerate(positions):
                if position >= sink:
                    row = field[i].astype(np.float32)
                    peak = np.max(np.abs(row), axis=-1, keepdims=True)
                    scale = np.where(peak == 0, 1, peak / 127)
                    code = np.clip(np.rint(row / scale), -127, 127).astype(np.int8)
                    stored[i] = code.astype(np.float32) * scale
            result.append(stored)
        return tuple(result)

    root_logits, prefix = _prefill(model, prompt)
    cache.append(prefix[0][None], prefix[1][None])
    path = (1, 4)
    gold = []
    step_logits, accepted_kv = root_logits, prefix
    for _ in path:
        gold.append(int(step_logits.argmax()))
        step_logits, accepted_kv = model.sequential_step(gold[-1], accepted_kv, reference_precision)
    gold_bonus = int(step_logits.argmax())
    gold.append(gold_bonus)
    tokens = []
    for i in range(len(PARENTS)):
        depth = len(_ancestry(PARENTS, i)) - 1
        tokens.append(gold[depth] if i in path else (gold[depth] + 1 + i) % VOCAB)
    tree = TokenTree(PARENTS, tokens, prefix_len=len(prompt))
    mask = np.asarray(build_tree_attention_mask(tree.prefix_len, tree.parent_indices))
    parts, raw = model.parallel(tokens, tree.position_ids, mask, cache.read_layer(0),
                                slice(None), cache.attention_kv)
    logits = parts.sum(axis=1, dtype=np.float32)
    expected = _branch_logits(model, prefix, tokens, PARENTS, reference_precision)
    _assert_logits(logits, expected)
    # A sibling at staged index 1 belongs to the last FP16 sink position.
    assert tree.prefix_len + path[0] == sink and tree.position_ids[path[0]] == sink - 1
    wrong_precision = reference_precision(raw[0][1:2], raw[1][1:2], [sink])
    assert any(np.any(field[1] != wrong[0]) for field, wrong in zip(raw, wrong_precision))
    assert np.max(np.abs(expected - _branch_logits(model, prefix, tokens, PARENTS))) > 1e-5

    cache.append_speculative(raw[0][None], raw[1][None])
    target = np.eye(VOCAB)[np.vstack([root_logits, logits]).argmax(axis=1)]
    decision = verify_tree_lossless(np.eye(VOCAB)[tokens], target, tree, np.random.default_rng(17))
    assert decision.accepted_tree_indices == path and decision.bonus_token == gold_bonus
    cache.commit_accepted_path(decision.accepted_tree_indices, tree.prefix_len)
    for actual, reference in zip(cache.read_layer(0), accepted_kv):
        np.testing.assert_array_equal(actual, reference)
    assert cache.used_blocks == ceil((len(prompt) + len(path)) / BLOCK)

    # The bonus's next-token prediction tests a read of the compacted INT8 page.
    seq_len = cache.seq_len
    parts, _ = model.parallel([gold_bonus], [seq_len], np.ones((1, seq_len + 1), bool),
                              cache.read_layer(0), slice(None), cache.attention_kv)
    next_logits, _ = model.sequential_step(gold_bonus, accepted_kv, reference_precision)
    _assert_logits(parts[0].sum(axis=0, dtype=np.float32), next_logits)


@dataclass
class RoundOracle:
    candidates: tuple
    path: tuple
    bonus: int
    logits: np.ndarray
    committed_kv: tuple
    final_kv: tuple
    next_logits: np.ndarray


def _reference_rounds(heads):
    """Construct adversarially ordered draft proposals for a linear greedy target."""
    model = tiny_reference_model(heads, readout_dtype=np.float16)
    logits, prefix = _prefill(model, PROMPT)
    rounds = []
    for path in PATHS:
        # Controlled point-mass proposals let the tests prescribe acceptance length.
        # Only the draft process is given the resulting candidate tokens.
        greedy = []
        future_logits, future_prefix = logits, prefix
        for _ in range(4):
            greedy.append(int(future_logits.argmax()))
            future_logits, future_prefix = model.sequential_step(greedy[-1], future_prefix)
        candidates = []
        for i in range(len(PARENTS)):
            depth = len(_ancestry(PARENTS, i)) - 1
            token = greedy[depth] if i in path else (greedy[depth] + i + 1) % VOCAB
            candidates.append(token)
        all_logits = np.vstack([logits, _branch_logits(model, prefix, candidates, PARENTS)])
        for i in path:
            assert candidates[i] == logits.argmax()
            logits, prefix = model.sequential_step(candidates[i], prefix)
        bonus = int(logits.argmax())
        committed_kv = prefix
        logits, prefix = model.sequential_step(bonus, prefix)
        rounds.append(RoundOracle(tuple(candidates), path, bonus, all_logits,
                                  committed_kv, prefix, logits))
    return rounds


def _run_shard(rank, endpoints, listener, rounds, proposals):
    """One process owns one entire shard and never reads any other process's cache."""
    from minimesh.engine.distributed import run_tree_round
    from minimesh.engine.paged_kv import PagedKVCache

    size = len(endpoints)
    members = tuple(range(1, size))
    model = tiny_reference_model(len(members), readout_dtype=np.float16)
    # For the test, the draft maintains target head zero's KV as its own small model.
    head = slice(max(0, rank - 1), max(0, rank - 1) + 1)
    cache = PagedKVCache(1, 12, BLOCK, 1, HEAD_DIM, max_bytes=1 << 20)
    rng = np.random.default_rng(47)
    records = []
    with LocalSimTransport(rank, endpoints, listener=listener, profile=GIGE_1G) as net:
        def reduce_logits(parts, step):
            return np.asarray(net.all_reduce_sum(parts[:, 0, :], step, ranks=members).result(WAIT))

        def stage(tokens, positions, mask, speculative=False):
            parts, kv = model.parallel(tokens, positions, np.asarray(mask), cache.read_layer(0), head)
            append = cache.append_speculative if speculative else cache.append
            append(kv[0][None], kv[1][None])
            return parts

        def snapshot():
            # Read fixed-size model-facing pages, checking padding on the tail page.
            result = tuple(np.empty((cache.seq_len, 1, HEAD_DIM), np.float16) for _ in range(2))
            for page in range(ceil(cache.seq_len / BLOCK)):
                keys, values, count = cache.read_page(0, page)
                start = page * BLOCK
                assert count == min(BLOCK, cache.seq_len - start)
                for field, packed in zip(result, (keys, values)):
                    packed = np.asarray(packed)
                    assert packed.dtype == np.float16 and packed.shape == (BLOCK, 1, HEAD_DIM)
                    assert not np.any(packed[count:])
                    field[start:start + count] = packed[:count]
            return result

        prompt_mask = np.tri(len(PROMPT), dtype=bool)
        parts = stage(PROMPT, range(len(PROMPT)), prompt_mask)
        prefix_logits = reduce_logits(parts[-1:], 100) if rank else None
        for i in range(rounds):
            tree = TokenTree(PARENTS, proposals[i], prefix_len=cache.seq_len) if rank == 0 else None
            draft = np.eye(VOCAB, dtype=np.float32)[list(tree.token_ids)] if rank == 0 else None
            observed = []

            def forward(proposal, mask):
                parts = stage(proposal.token_ids, proposal.position_ids, mask, speculative=True)
                if rank:
                    logits = np.vstack([prefix_logits, reduce_logits(parts, 200 + i)])
                    observed.append(logits.copy())
                    return np.eye(VOCAB, dtype=np.float32)[logits.argmax(axis=1)]
                observed.append(None)

            result = run_tree_round(net, i, cache, prune_mode="strict_2pc", tree=tree, draft_probs=draft,
                                    target_forward=forward if rank else None,
                                    draft_forward=forward if rank == 0 else None,
                                    rng=rng if rank == 1 else None, timeout=WAIT)
            assert len(observed) == 1
            stats = (cache.seq_len, cache.staged_len, cache.used_blocks, cache.free_blocks)
            committed = snapshot()
            # Sampling emits one additional token. Its KV comes from its own forward.
            bonus = result.bonus_token
            parts = stage((bonus,), (cache.seq_len,), np.ones((1, cache.seq_len + 1), bool))
            prefix_logits = reduce_logits(parts, 300 + i) if rank else None
            final = snapshot()
            records.append((tuple(result.accepted_tree_indices), bonus, observed[0], committed,
                            final, stats, prefix_logits))
    return rank, records


@pytest.mark.parametrize("size", (2, 7), ids=("one-target", "six-targets"))
def test_five_distributed_rounds_match_sequential_decode(monkeypatch, size):
    expected = _reference_rounds(size - 1)
    proposals = [r.candidates for r in expected]
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    ctx = mp.get_context("spawn")
    with local_listeners(size) as listeners, ctx.Pool(size) as workers:
        addresses = [s.getsockname() for s in listeners]
        jobs = [workers.apply_async(_run_shard, (rank, addresses, listener, len(expected),
                                                 proposals if rank == 0 else None))
                for rank, listener in enumerate(listeners)]
        for job in jobs:
            rank, records = job.get(timeout=90)
            h = max(0, rank - 1)
            assert len(records) == len(expected)
            for actual, ref in zip(records, expected):
                path, bonus, observed, committed, final, stats, next_logits = actual
                assert path == ref.path and bonus == ref.bonus
                if rank:
                    _assert_logits(observed, ref.logits)
                    _assert_logits(next_logits[0], ref.next_logits)
                    assert next_logits[0].argmax() == ref.next_logits.argmax()
                for result, gold in ((committed, ref.committed_kv), (final, ref.final_kv)):
                    for field, oracle in zip(result, gold):
                        assert field.dtype == np.float16
                        np.testing.assert_array_equal(field, oracle[:, h:h + 1, :])
                length = len(ref.committed_kv[0])
                allocated = ceil(length / BLOCK)
                assert stats == (length, 0, allocated, 12 - allocated)


def test_lossless_tree_monte_carlo_2000():
    """Joint two-token law with stochastic siblings drawn without replacement."""
    samples = 2000
    proposal_rng = np.random.default_rng(734)
    verify_rng = np.random.default_rng(1357)
    continuation_rng = np.random.default_rng(201)
    target_first = np.array([.17, .31, .52])
    draft_first = np.array([.72, .22, .06])
    target_next = np.array([[.58, .12, .30], [.14, .19, .67], [.21, .62, .17]])
    draft_next = np.array([[.09, .72, .19], [.72, .22, .06], [.55, .35, .10]])
    parents = (-1, -1, 0, 0, 1, 1)

    def siblings(first):
        a = proposal_rng.choice(3, p=first)
        second = first.copy()
        second[a] = 0
        second /= second.sum()
        b = proposal_rng.choice(3, p=second)
        return [a, b], [first, second]

    histogram = np.zeros((3, 3), np.int64)
    path_lengths = np.zeros(3, np.int64)
    second_sibling_accepts = 0
    for _ in range(samples):
        roots, q = siblings(draft_first)
        tokens = roots.copy()
        for root in roots:
            branch, child_q = siblings(draft_next[root])
            tokens.extend(branch)
            q.extend(child_q)
        target = np.vstack([target_first, target_next[tokens]])
        result = verify_tree_lossless(DraftProposals(tokens, q), target, parents, verify_rng)
        path = result.accepted_tree_indices
        path_lengths[len(path)] += 1
        second_sibling_accepts += bool(path and path[0] == 1)
        output = [tokens[i] for i in path] + [result.bonus_token]
        if len(output) == 1:
            # Complete this two-token observation using an ordinary target draw.
            output.append(continuation_rng.choice(3, p=target_next[output[0]]))
        histogram[output[0], output[1]] += 1

    expected = samples * target_first[:, None] * target_next
    joint_tvd = np.abs(histogram - expected).sum() / (2 * samples)
    chi_square = np.sum((histogram - expected) ** 2 / expected)
    first_tvd = np.abs(histogram.sum(axis=1) / samples - target_first).sum() / 2
    assert np.all(path_lengths > 0) and second_sibling_accepts > 0
    assert first_tvd < .035, first_tvd
    assert joint_tvd < .045, joint_tvd
    assert chi_square < 27, chi_square  # 8 degrees of freedom
