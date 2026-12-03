"""Topology and probability oracles for stochastic token-tree verification."""

import numpy as np
import pytest

from minimesh.engine.speculative_tree import (
    DraftProposals,
    TokenTree,
    build_tree_attention_mask,
    sample_draft_tree,
    verify_tree_lossless,
)


class Uniforms:
    def __init__(self, *values):
        self.values = iter(values)

    def random(self):
        return next(self.values)


def test_mask_interleaved_forest_and_empty_tree():
    tree = TokenTree((-1, -1, 0, 1, 2, 0), (8, 5, 7, 6, 3, 2), 3)
    assert tree.depth == (0, 0, 1, 1, 2, 1)
    assert tree.position_ids == (3, 3, 4, 4, 5, 4)
    visible_nodes = ((0,), (1,), (0, 2), (1, 3), (0, 2, 4), (0, 5))
    expected = np.zeros((6, 9), dtype=bool)
    expected[:, :3] = True
    for row, nodes in enumerate(visible_nodes):
        expected[row, 3 + np.array(nodes)] = True
    mask = np.asarray(build_tree_attention_mask(3, tree.parent_indices))
    assert mask.dtype == np.bool_
    np.testing.assert_array_equal(mask, expected)
    assert build_tree_attention_mask(4, []).shape == (0, 4)
    np.testing.assert_array_equal(build_tree_attention_mask(0, [-1]), [[True]])


def test_bonus_after_two_rejections_and_after_leaf_acceptance():
    parents = (-1, -1)
    draft = DraftProposals((0, 2), [[.8, .2, 0, 0], [0, .0625, .9375, 0]])
    targets = [[0, .25, .35, .4], [1, 0, 0, 0], [0, 0, 1, 0]]
    # Residual after first rejection: [0, 1/16, 7/16, 1/2].
    # Residual after second rejection is concentrated on token 3.
    result = verify_tree_lossless(draft, targets, parents, Uniforms(0., .9, .01))
    assert result.accepted_tree_indices == () and result.bonus_token == 3
    result = verify_tree_lossless(draft, targets, parents, Uniforms(0., .25, 0.))
    assert result.accepted_tree_indices == (1,) and result.bonus_token == 2
    result = verify_tree_lossless(DraftProposals((), []), [[0, 1]], [], Uniforms(0.))
    assert result.accepted_tree_indices == () and result.bonus_token == 1


@pytest.mark.parametrize("parents", [(0,), (-2,), (-1, 2), (0.5,)])
def test_invalid_topologies(parents):
    with pytest.raises(ValueError):
        build_tree_attention_mask(0, parents)


def test_invalid_observations_and_probabilities():
    tree = TokenTree([-1], [1])
    target = [[1, 0], [1, 0]]
    for q in ([[1, 0]], [[.3, .3]], [[.6996, .3]], [[np.nan, 1]], [[-1, 2]], [[1]]):
        with pytest.raises(ValueError):
            verify_tree_lossless(q, target, tree, Uniforms(0.))
    with pytest.raises(ValueError, match="observed token IDs"):
        verify_tree_lossless([[0, 1]], target, [-1], Uniforms(0.))
    with pytest.raises(ValueError, match="disagree"):
        verify_tree_lossless(DraftProposals([0], [[1, 0]]), target, tree, Uniforms(0.))


def test_draft_producer_records_actual_conditionals_from_reused_output_buffer():
    parents = [-1, -1, 0, 1, 0]
    contexts = []
    scratch = np.empty(3)
    gold_rows = []

    def draft(path, earlier_siblings):
        contexts.append((path, earlier_siblings))
        scratch[:] = [.5, .3, .2] if not path else [.1, .7, .2]
        for token in earlier_siblings:
            scratch[token] = 0
        scratch[:] /= scratch.sum()
        gold_rows.append(scratch.copy())
        return scratch

    tree, proposal = sample_draft_tree(parents, draft, Uniforms(.1, .9, .5, .99, .02),
                                       vocab_size=3, prefix_len=3)
    assert tree.token_ids == proposal.token_ids == (0, 2, 1, 2, 0)
    assert contexts == [((), ()), ((), (0,)), ((0,), ()), ((2,), ()), ((0,), (1,))]
    np.testing.assert_allclose(proposal.probabilities, gold_rows, rtol=1e-7)
    target = np.vstack([gold_rows[0], gold_rows[2], np.tile([0, 0, 1], (4, 1))])
    result = verify_tree_lossless(proposal, target, tree, Uniforms(.4, .8, 0.))
    assert result.accepted_tree_indices == (0, 2) and result.bonus_token == 2
    empty, proposal = sample_draft_tree([], draft, Uniforms(), vocab_size=3)
    assert proposal.probabilities.shape == (0, 3) and empty.token_ids == ()


def test_roundoff_in_fp16_rows_and_small_final_mass():
    tree = TokenTree([-1], [0])
    q = np.array([[.7, .3]], dtype=np.float16)
    target = np.vstack([q, q])
    result = verify_tree_lossless(q, target, tree, Uniforms(.8, .8))
    assert result.accepted_tree_indices == (0,) and result.bonus_token == 1
    # The small tail survives FP32 accumulation near a unit leading probability.
    result = verify_tree_lossless(DraftProposals([], []), np.array([[1., 1e-9, 0]], np.float32),
                                  [], Uniforms(1 - 5e-10))
    assert result.bonus_token == 1
