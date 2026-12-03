"""Real TCP rounds checking deferred publication, retries and request identity."""

from functools import partial
import struct

import numpy as np
import pytest

from minimesh.core import tree_protocol as wire
from minimesh.engine import distributed
from minimesh.engine.distributed import RoundAborted, RoundInDoubt, TreeSession, flush_tree_round, run_tree_round
from minimesh.engine.paged_kv import PagedKVCache
from minimesh.engine.speculative_tree import TokenTree, VerificationResult
from minimesh.profiler.tracer import Tracer
from tests.test_round_protocol import _cluster


def _rows(tokens):
    return np.asarray(tokens, dtype=np.float16).reshape(1, -1, 1, 1)


def _state(cache):
    return cache.read_layer(0)[0][:, 0, 0].tolist()


def _run(workers, nets, caches, sessions, step, tree, path, bonus, *, next_prefix=None):
    def rank_work(i):
        cache = caches[i]

        def stage(proposal, mask):
            if next_prefix is not None:
                assert _state(cache) == next_prefix
            values = _rows(proposal.token_ids)
            cache.append_speculative(values, values)

        def append_bonus(token):
            row = _rows([token])
            cache.append(row, row)

        return run_tree_round(nets[i], step, cache, tree=tree if i == 0 else None,
                              target_forward=stage, draft_forward=stage, bonus_forward=append_bonus,
                              verify=lambda *_: VerificationResult(path, bonus), session=sessions[i],
                              timeout=4)
    return [workers.submit(rank_work, i) for i in range(len(nets))]


def test_fast_path_defers_targets_piggybacks_on_next_request_and_flushes():
    size = 3
    with _cluster(size) as (workers, nets):
        caches = [PagedKVCache(1, 8, 2, 1, 1, max_bytes=1024) for _ in nets]
        sessions = [None] * size  # Ordinary API keeps a persistent session per rank.
        for rank, net in enumerate(nets):
            net.tracer = Tracer(rank)
        t1 = TokenTree((-1, -1, 1), (9, 4, 5))
        futures = _run(workers, nets, caches, sessions, 10, t1, (1, 2), 6)
        decision = VerificationResult((1, 2), 6)
        assert [f.result(10) for f in futures] == [decision, decision, None]
        assert [_state(c) for c in caches] == [[4, 5, 6], [], []]
        assert [c.has_staged for c in caches] == [False, True, True]
        # Admission rejects on all ranks before consuming the deferred commit.
        too_large = TokenTree((-1,) * 14, (2,) * 14, 3)
        for future in _run(workers, nets, caches, sessions, 11, too_large, (), 0):
            with pytest.raises(RoundAborted):
                future.result(10)
        assert [_state(c) for c in caches] == [[4, 5, 6], [], []]
        t2 = TokenTree((-1, 0), (1, 2), 3)
        decision = VerificationResult((), 8)
        futures = _run(workers, nets, caches, sessions, 12, t2, (), 8, next_prefix=[4, 5, 6])
        assert [f.result(10) for f in futures] == [decision, decision, None]
        assert [_state(c) for c in caches] == [[4, 5, 6, 8], [4, 5, 6], [4, 5, 6]]
        # Duplicate app requests never touch the transport or cache.
        for net, cache in zip(nets, caches):
            with pytest.raises(ValueError, match="fresh increasing"):
                flush_tree_round(net, 12, cache)
        futures = [workers.submit(flush_tree_round, net, 13, cache, timeout=4)
                   for net, cache in zip(nets, caches)]
        assert [f.result(10) for f in futures] == [decision] * size
        for net, cache in zip(nets, caches):
            assert _state(cache) == [4, 5, 6, 8]
            assert not cache.has_staged and cache.used_blocks == 2
            with pytest.raises(ValueError, match="flushed"):
                flush_tree_round(net, 14, cache)

        sends = [(rank, e["args"]["peer"], e["args"]["step"], e["args"]["msg_type"])
                 for rank, net in enumerate(nets) for e in net.tracer.snapshot()["events"]
                 if e["name"] == "net_send"]
        assert {kind for *_, kind in sends} == {"TREE_PROPOSAL", "TREE_DECISION", "TREE_CAPACITY"}
        assert [step for *_, step, kind in sends if kind == "TREE_CAPACITY"] == [10, 10]
        assert sorted(frame[:3] for frame in sends if frame[3] == "TREE_DECISION") == [(1, 0, 10), (1, 0, 12)]
        assert sorted(frame[:2] for frame in sends if frame[2] == 12) == [(0, 1), (0, 2), (1, 0)]


@pytest.mark.parametrize("corrupt", ["session", "previous_step"])
def test_stale_or_cross_session_envelopes_cannot_publish_target_kv(monkeypatch, corrupt):
    with _cluster(2) as (workers, nets):
        caches = [PagedKVCache(1, 4, 2, 1, 1, max_bytes=512) for _ in nets]
        sessions = [TreeSession(73) for _ in nets]
        tree = TokenTree((-1,), (5,))
        for future in _run(workers, nets, caches, sessions, 100, tree, (0,), 2):
            assert future.result(10) == VerificationResult((0,), 2)
        with pytest.raises(ValueError, match="one transport and cache"):
            flush_tree_round(nets[0], 101, caches[1], session=sessions[0])
        original = wire.encode_tree_request

        def wrong(session_id, previous_step, *args):
            return original(session_id + int(corrupt == "session"),
                            previous_step - int(corrupt == "previous_step"), *args)

        monkeypatch.setattr(distributed, "encode_tree_request", wrong)
        flush = partial(flush_tree_round, step_id=101, timeout=4)
        jobs = [workers.submit(flush, net, cache=cache, session=session)
                for net, cache, session in zip(nets, caches, sessions)]
        for job in jobs:
            with pytest.raises(RoundInDoubt):
                job.result(10)
        assert _state(caches[1]) == [] and caches[1].staged_len == 1
        for net, cache, session in zip(nets, caches, sessions):
            with pytest.raises(RoundInDoubt, match="resynchronize"):
                flush_tree_round(net, 102, cache, session=session)


def test_compact_request_wire_rejects_inconsistent_envelopes():
    tree = TokenTree((-1,), (12,), 8)
    proposal = wire.encode_tree(tree)
    prior = wire.encode_decision(tree, (0,), 3)
    packet = wire.encode_tree_request(321, 4, prior, proposal, True)
    assert wire.decode_tree_request(packet) == (321, 4, prior, tree, True)
    for bad in (b"", packet[:9], packet[:18], packet[:-1],
                packet[:8] + b"\xff" + packet[9:], struct.pack("!QB", 1, 2)):
        with pytest.raises(ValueError):
            wire.decode_tree_request(bad)


def test_closed_link_preserves_deferred_kv_and_poisons_session():
    with _cluster(2) as (workers, nets):
        caches = [PagedKVCache(1, 3, 2, 1, 1, max_bytes=512) for _ in nets]
        sessions = [TreeSession() for _ in nets]
        tree = TokenTree((-1,), (5,))
        with pytest.raises(ValueError, match="without a pending"):
            flush_tree_round(nets[0], 3, caches[0], session=sessions[0])
        for future in _run(workers, nets, caches, sessions, 3, tree, (0,), 7):
            assert future.result(10) == VerificationResult((0,), 7)
        nets[1].close()
        with pytest.raises(ConnectionError):
            nets[0].recv(1, 99).result(5)
        with pytest.raises(RoundInDoubt):
            flush_tree_round(nets[0], 4, caches[0], session=sessions[0])
        with pytest.raises(RoundInDoubt, match="resynchronize"):
            flush_tree_round(nets[0], 5, caches[0], session=sessions[0])
        assert _state(caches[0]) == [5, 7]
        assert _state(caches[1]) == [] and caches[1].staged_len == 1


def test_verifier_error_after_stage_requires_resync_on_both_ranks():
    with _cluster(2) as (workers, nets):
        cache = PagedKVCache(1, 3, 2, 1, 1, max_bytes=512)
        tree = TokenTree((-1,), (5,))

        def stage(proposal, _):
            rows = _rows(proposal.token_ids)
            cache.append_speculative(rows, rows)

        def fail(*_):
            raise RoundAborted("local model veto")

        source = workers.submit(run_tree_round, nets[0], 3, None, tree=tree, timeout=2)
        with pytest.raises(RoundInDoubt):
            run_tree_round(nets[1], 3, cache, target_forward=stage, verify=fail, timeout=2)
        with pytest.raises(RoundInDoubt):
            source.result(5)
        for net, owned in zip(nets, (None, cache)):
            with pytest.raises(RoundInDoubt, match="resynchronize"):
                run_tree_round(net, 4, owned)
        assert cache.has_staged and cache.seq_len == 0


def test_default_session_retains_only_live_proposal_and_releases_after_flush():
    import gc
    import weakref

    with _cluster(2) as (workers, nets):
        cache = PagedKVCache(1, 1, 1, 1, 1, max_bytes=512)
        trees = []

        def stage(proposal, _):
            trees.append(weakref.ref(proposal))
            values = _rows(proposal.token_ids)
            cache.append_speculative(values, values)

        # No bonus callback here. Only accepted paths are committed, allowing
        # us to keep the cache size constant and isolate round-state lifetimes.
        for i in range(16):
            source = workers.submit(run_tree_round, nets[0], i, None, tree=TokenTree((-1,), (i,)))
            assert run_tree_round(nets[1], i, cache, target_forward=stage,
                                  verify=lambda *_: VerificationResult((), 0)) == source.result(5)
        gc.collect()
        assert [ref() is not None for ref in trees] == [False] * 15 + [True]
        source = workers.submit(flush_tree_round, nets[0], 16, None)
        assert flush_tree_round(nets[1], 16, cache) == source.result(5)
        gc.collect()
        assert all(ref() is None for ref in trees)
        cache_ref = weakref.ref(cache)
        del cache
        gc.collect()
        assert cache_ref() is None


def test_consecutive_sequences_reuse_one_tcp_pool_without_explicit_sessions():
    with _cluster(2) as (workers, nets):
        for start, accepted in ((1, 8), (3, 2)):
            caches = [PagedKVCache(1, 2, 2, 1, 1, max_bytes=512) for _ in nets]
            tree = TokenTree((-1,), (accepted,))
            result = VerificationResult((0,), accepted + 1)
            for f in _run(workers, nets, caches, [None, None], start, tree, (0,), accepted + 1):
                assert f.result(5) == result
            jobs = [workers.submit(flush_tree_round, net, start + 1, cache)
                    for net, cache in zip(nets, caches)]
            assert [job.result(5) for job in jobs] == [result, result]
            assert [_state(c) for c in caches] == [[accepted, accepted + 1]] * 2
