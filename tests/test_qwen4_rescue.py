"""Native Qwen4 batch and piggyback settlement regression tests."""

from unittest.mock import patch

import pytest

from minimesh.core.backend import Qwen4Stage
from minimesh.engine.qwen4_pipeline import Qwen4Pipeline, fast_reply_bytes, fast_reply_ids
from tests.test_qwen4_pipeline import full_checkpoint


@pytest.mark.parametrize("k", range(1, 6))
def test_piggyback_reply(k):
    terminal = fast_reply_bytes(k + 1, [724])
    assert fast_reply_ids(terminal, k + 1, k + 1, k) == (k + 1, [724])
    following = list(range(724, 725+k))
    reply = fast_reply_bytes(1, following)
    assert fast_reply_ids(reply, k + 1, 2*k + 1, k) == (1, following)
    with pytest.raises(ValueError, match="width"):
        fast_reply_ids(reply[:-1], k + 1, 2*k + 1, k)
    with pytest.raises(ValueError, match="acceptance"):
        fast_reply_ids(bytes([7])+reply[1:], k + 1, 2*k + 1, k)


def test_piggyback_forward_control():
    pipeline = object.__new__(Qwen4Pipeline)
    pipeline._raw = bytes
    pipeline.mtp_k = 5
    pipeline.fast_mtp = True
    command = dict(op="mtp_verify", ids=[[40, 50, 60]], project=True,
                   previous_retained=4, remaining=12)
    wire = pipeline._encode_control(command)
    assert len(wire) == 18
    assert pipeline._decode_control(wire) == command


@pytest.mark.parametrize("k, keep", [(1, 1), (1, 2), (2, 2), (3, 2), (4, 4), (5, 1), (5, 4), (5, 6)])
def test_native_batch_four_state_settlement(full_checkpoint, k, keep):
    from mlx_vlm.speculative.cache_state import start_speculative_cache

    mx, _, directories, stock = full_checkpoint
    stages = [Qwen4Stage(path) for path in directories]
    baseline = stock.make_cache()
    live = [stage.fresh_state() for stage in stages]
    draft = stages[-1].load_mtp()
    oracle_draft = stages[-1].load_mtp()
    prompt = list(range(1, 32))
    def forward(ids, offset, batch=False):
        hidden = None
        for stage, caches in zip(stages, live, strict=True):
            hidden = stage.forward([ids], hidden, caches, offset, verification=batch,
                                   native_batch=batch, capture_hidden=stage.last)
        return hidden

    stock_prefill = stock(mx.array([prompt]), cache=baseline, logits_to_keep=1, return_hidden=True)
    logits, prefill = forward(prompt, 0)
    assert mx.array_equal(stock_prefill.logits, logits).item()
    bonus = mx.argmax(logits, axis=-1).item()
    draft.prefill(prompt, prefill, bonus)
    oracle_draft.prefill(prompt, stock_prefill.hidden_states[0], bonus)
    ids = draft.propose(bonus, k)
    reference_tx = start_speculative_cache(baseline, len(ids))
    expected = stock(mx.array([ids]), cache=baseline, logits_to_keep=0, return_hidden=True)
    tx = [stage.begin_verification(caches, len(ids)) for stage, caches in zip(stages, live, strict=True)]
    embedding = next(layer.ple.ple_embedding.ngram_embedding
                     for layer in stages[0].layers if "ple" in layer)
    lookup = type(embedding).__call__
    widths = []

    def observe_lookup(store, keys):
        widths.append(keys.shape[1])
        return lookup(store, keys)

    with patch.object(type(embedding), "__call__", observe_lookup):
        logits, hidden = forward(ids, len(prompt), True)
    assert widths == [k + 1]
    assert mx.array_equal(expected.logits, logits).item()

    all_live = [cache for rank in live for cache in rank]
    indexes = {i: (c.index_block_keys, c.index_block_ratio) for i, c in enumerate(baseline)
               if hasattr(c, "index_block_keys")}
    before = [tuple(c.state) for c in all_live]
    reference_tx.commit(keep)
    for i, (keys, ratio) in indexes.items():
        if keys is not None and keep < len(ids):
            baseline[i].index_block_keys = keys[:, :, :(len(prompt)+keep)//ratio]
            baseline[i].index_block_ratio = ratio
    for stage, caches, transaction in zip(stages, live, tx, strict=True):
        stage.commit_verification(caches, transaction, keep, fast=True)
    reward = mx.argmax(expected.logits[:, keep-1], axis=-1).item()
    draft.settle(ids, keep, reward, hidden, sync=False)
    # Independent continuous MTP appends only verified pairs.
    for i, token in enumerate(ids[1:keep]+[reward]):
        oracle_draft.offset += 1
        oracle_draft._seed(token, expected.hidden_states[0][:, i:i+1])

    def equal(left, right):
        for a,b in zip(left.state, right.state, strict=True):
            if isinstance(a, mx.array):
                assert a.shape == b.shape and a.dtype == b.dtype and mx.array_equal(a, b).item()
            else:
                assert a == b

    for actual, target in zip(all_live, baseline, strict=True):
        equal(actual, target)
    if keep == len(ids):
        for cache,state in zip(all_live, before, strict=True):
            if isinstance(cache.state, list):
                assert all(a is b for a,b in zip(cache.state,state,strict=True))
    equal(draft.model._cache[0], oracle_draft.model._cache[0])
    assert draft.model._next_position == oracle_draft.model._next_position
    assert mx.array_equal(draft.seed_hidden, oracle_draft.seed_hidden).item()
