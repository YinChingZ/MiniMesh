"""Speculative draft equivalence and actual rank-zero/target execution overlap."""

from threading import Event, get_ident

import numpy as np
import pytest

from minimesh.engine.async_speculator import AsyncSpeculator, most_probable_leaf
from minimesh.engine.distributed import TreeSession, flush_tree_round, run_tree_round
from minimesh.engine.paged_kv import PagedKVCache
from minimesh.engine.speculative_tree import DraftProposals, TokenTree, VerificationResult
from minimesh.profiler.tracer import Tracer
from tests.test_round_protocol import _cluster


def _proposal(prefix, *, step, rng):
    token = rng.randrange(5)
    tree = TokenTree((-1,), (token,), len(prefix))
    return tree, DraftProposals(tree.token_ids, np.full((1, 5), .2, dtype=np.float32))


def _branch(prefix=()):
    tree = TokenTree((-1, -1, 0, 1), (0, 1, 2, 3), len(prefix))
    # The second sibling was sampled conditionally after excluding the first.
    laws = np.array([[.8, .2, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
    return tree, DraftProposals(tree.token_ids, laws)


def test_branch_scoring_uses_joint_probability_and_original_sibling_law():
    tree, draft = _branch()
    assert most_probable_leaf(tree, draft) == (0, 2)
    # The first root remains more likely, but its only sampled child is unlikely.
    draft.probabilities[2] = [.875, 0, .125, 0]
    assert most_probable_leaf(tree, draft) == (1, 3)


def test_replayable_hit_miss_and_budgeted_queue():
    trace = Tracer(0)
    with AsyncSpeculator(_proposal, seed=19, tracer=trace) as prefetched, AsyncSpeculator(
        _proposal, seed=19, enabled=False
    ) as synchronous:
        for expected_hit, emitted in [(True, (0, 2, 1)), (False, (1, 3, 1)), (False, (0, 2, 3))]:
            prefix = (3, 2)
            tree, laws = _branch(prefix)
            prefetched.prefetch(prefix, tree, laws, step=4, next_step=11, bonus_argmax=lambda _: 1)
            with pytest.raises(RuntimeError, match="outstanding"):
                prefetched.prefetch(prefix, tree, laws, step=4, bonus_argmax=lambda _: 1)
            hits = prefetched.hits
            actual_tree, actual_laws = prefetched.propose(prefix + emitted, step=11)
            ref_tree, ref_laws = synchronous.propose(prefix + emitted, step=11)
            assert prefetched.hits == hits + int(expected_hit)
            assert actual_tree == ref_tree
            np.testing.assert_array_equal(actual_laws.probabilities, ref_laws.probabilities)
        assert (prefetched.hits, prefetched.misses) == (1, 2)
        ops = [e["args"].get("op") for e in trace.snapshot()["events"]]
        assert ops.count("draft_prefetch_hit") == 1 and ops.count("draft_prefetch_miss") == 2


def test_worker_failure_falls_back_and_builder_scratch_is_private():
    source = np.zeros((1, 3), dtype=np.float32)
    def build(prefix, *, step, rng):
        source[:] = 0
        source[0, step % 3] = 1
        return TokenTree([-1], [step % 3], len(prefix)), source
    def failed_prediction(_):
        raise RuntimeError("hypothetical context unavailable")
    with AsyncSpeculator(build) as spec:
        first, first_q = spec.propose((), step=0)
        spec.prefetch((), first, first_q, step=0, bonus_argmax=failed_prediction)
        second, second_q = spec.propose((0, 2), step=1)
        assert spec.worker_errors == spec.misses == 1
        assert second.token_ids == (1,)
        np.testing.assert_array_equal(first_q, [[1, 0, 0]])
        np.testing.assert_array_equal(second_q, [[0, 1, 0]])


@pytest.mark.parametrize("mode", ["strict_2pc", "piggyback"])
def test_worker_overlaps_target_stage_on_live_wire_and_terminal_flush(mode):
    # Both ranks must enter their spans before either can finish; no timing sleeps.
    inside_target, built = Event(), Event()
    identities = {}
    targets, source_trace = Tracer(1), Tracer(0)
    sessions = [TreeSession(7), TreeSession(7)]
    cache = PagedKVCache(1, 8, 2, 1, 1, max_bytes=2048)
    tree, laws = _branch()

    def background(prefix, *, step, rng):
        identities["worker"] = get_ident()
        assert inside_target.wait(5)
        result = _proposal(prefix, step=step, rng=rng)
        built.set()
        return result

    def target_forward(candidate, mask):
        with targets.span("compute", op="target_tree"):
            inside_target.set()
            assert built.wait(5)
            kv = np.asarray(candidate.token_ids, np.float16).reshape(1, -1, 1, 1)
            cache.append_speculative(kv, kv)

    with _cluster(2) as (workers, (draft, verifier)), AsyncSpeculator(
        _proposal, seed=21, tracer=source_trace, speculative_builder=background
    ) as spec, AsyncSpeculator(_proposal, enabled=False, seed=21) as reference:
        def dispatch(candidate):
            identities["draft"] = get_ident()
            spec.prefetch((), candidate, laws, step=3, bonus_argmax=lambda _: 1)

        source = workers.submit(run_tree_round, draft, 3, None, tree=tree,
                                session=sessions[0], prune_mode=mode,
                                on_draft_dispatched=dispatch, timeout=7)
        decision = run_tree_round(verifier, 3, cache, target_forward=target_forward,
                                  verify=lambda *_: VerificationResult((0, 2), 1),
                                  session=sessions[1], prune_mode=mode, timeout=7)
        assert source.result(9) == decision
        assert identities["draft"] != identities["worker"]
        actual = tuple(tree.token_ids[i] for i in decision.accepted_tree_indices) + (decision.bonus_token,)
        proposal, q = spec.propose(actual, step=4)
        reference_tree, reference_q = reference.propose(actual, step=4)
        assert spec.hits == 1 and proposal == reference_tree
        np.testing.assert_array_equal(q.probabilities, reference_q.probabilities)
        if mode == "piggyback":
            assert cache.has_staged and not sessions[1].closed
            flush = workers.submit(flush_tree_round, draft, 4, None, session=sessions[0], timeout=7)
            final = run_tree_round(verifier, 4, cache, target_forward=target_forward,
                                   session=sessions[1], accept_flush=True, timeout=7)
            assert flush.result(9) == final == decision and all(s.closed for s in sessions)
        assert not cache.has_staged and cache.seq_len == 2

    launch, = [e for e in source_trace.snapshot()["events"] if e["args"].get("op") == "draft_prefetch"]
    verify, = targets.snapshot()["events"]
    assert min(launch["ts"] + launch["dur"], verify["ts"] + verify["dur"]) > max(launch["ts"], verify["ts"])


def test_lookahead_launch_failure_keeps_visible_sequence_and_flush_healthy(caplog):
    sessions = [TreeSession(19), TreeSession(19)]
    cache = PagedKVCache(1, 2, 4, 1, 1, max_bytes=1024)
    tree = TokenTree((-1,), (4,))
    def bad_hook(_):
        raise RuntimeError("lookahead scheduler is closed")
    def stage(_tree, _mask):
        row = np.array([[[[4]]]], np.float16)
        cache.append_speculative(row, row)

    with _cluster(2) as (workers, (a, b)):
        source = workers.submit(run_tree_round, a, 12, None, tree=tree, session=sessions[0],
                                on_draft_dispatched=bad_hook, timeout=5)
        verified = run_tree_round(b, 12, cache, target_forward=stage, session=sessions[1],
                                  verify=lambda *_: VerificationResult((0,), 0), timeout=5)
        assert source.result(6) == verified == VerificationResult((0,), 0)
        source = workers.submit(flush_tree_round, a, 13, None, session=sessions[0], timeout=5)
        assert run_tree_round(b, 13, cache, accept_flush=True, session=sessions[1], timeout=5) == verified
        assert source.result(6) == verified and sessions[1].closed
    assert cache.seq_len == 1 and not cache.has_staged
    assert "draft lookahead launch failed at step 12" in caplog.text


def test_empirical_bigram_predicts_joint_leaf_independently_of_point_mass_proposals():
    from minimesh.bench.workloads import ContextDraft
    from minimesh.core.backend import get_backend

    prefix = (0, 1, 0, 1, 1, 2)
    draft = ContextDraft(get_backend("numpy"), 4, 24)
    with AsyncSpeculator(draft.propose, backend=draft.backend) as spec:
        tree, laws = spec.propose(prefix, step=3)
        np.testing.assert_array_equal(laws.argmax(axis=1), tree.token_ids)
        np.testing.assert_array_equal(laws.sum(axis=1), np.ones(len(tree.token_ids)))
        # The first root is more frequent. Its best continuation has mass 1/6,
        # whereas the second root plus its first continuation has mass 1/3.
        scores = draft.branch_probabilities(prefix, tree)
        np.testing.assert_allclose(scores, [.5, 1/3, 1/3, 1/3, 1., 0.])
        assert most_probable_leaf(tree, laws, edge_probabilities=scores) == (1, 4)
        spec.prefetch(prefix, tree, laws, step=3, bonus_argmax=draft.bonus,
                      branch_probabilities=draft.branch_probabilities)
        accepted = prefix + (tree.token_ids[1], tree.token_ids[4])
        next_tree, _ = spec.propose(accepted + (draft.bonus(accepted),), step=4)
        assert spec.hits == 1 and next_tree.prefix_len == len(prefix) + 3
