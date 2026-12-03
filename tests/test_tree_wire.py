import struct

import numpy as np
import pytest

from minimesh.core.backend import ArrayBackend, get_backend
from minimesh.core.protocol import Frame, MsgType, QuantMode, decode_tensor, encode_tensor
from minimesh.core.tree_protocol import (decode_decision, decode_draft_probs, decode_tree,
                                    encode_decision, encode_draft_probs, encode_tree)
from minimesh.engine.speculative_tree import DraftProposals, TokenTree


def test_tree_proposal_byte_layout_and_shared_raw_frame():
    tree = TokenTree(parent_indices=(-1, -1, 0), token_ids=(16_777_217, 0, 125_999), prefix_len=9)
    expected = struct.pack("!I", 9) + b"".join(
        struct.pack("!IiI", *row) for row in ((16_777_217, -1, 9), (0, -1, 9), (125_999, 0, 10))
    )
    packet = encode_tree(tree)
    assert packet == expected
    be = get_backend("numpy")
    raw = be.from_bytes(packet, (len(packet),), "uint8")
    frame = encode_tensor(raw, rank_src=0, step_id=100, msg_type=MsgType.TREE_PROPOSAL,
                          mode=QuantMode.RAW, backend=be)
    received = Frame.from_bytes(frame.to_bytes())
    assert received.header.msg_type == MsgType.TREE_PROPOSAL
    assert received.header.step_id == 100
    assert decode_tree(be.to_bytes(decode_tensor(received, backend=be), "uint8")) == tree


def test_decision_uses_one_bit_per_node_and_preserves_large_ids():
    tree = TokenTree(parent_indices=(-1,) + (0,) * 9, token_ids=tuple(range(10)), prefix_len=0)
    packet = encode_decision(tree, (0, 9), 0xFFFFFFFF)
    assert packet == bytes.fromhex("ff ff ff ff 01 02")
    decision = decode_decision(packet, tree)
    assert decision.accepted_tree_indices == (0, 9)
    assert decision.bonus_token == 0xFFFFFFFF
    empty = decode_decision(encode_decision(tree, (), 0), tree)
    assert empty.accepted_tree_indices == () and empty.bonus_token == 0


def test_empty_tree_and_prefix_boundary():
    tree = TokenTree((), (), 0xFFFFFFFF)
    assert encode_tree(tree) == bytes.fromhex("ff ff ff ff")
    assert decode_tree(encode_tree(tree)) == tree
    packet = encode_decision(tree, (), 2)
    assert len(packet) == 4 and decode_decision(packet, tree).bonus_token == 2
    for overflow in (TokenTree((-1, 0), (0, 1), 0xFFFFFFFF),
                     TokenTree((-1,), (2**32,), 0)):
        with pytest.raises(ValueError, match="u32 wire range"):
            encode_tree(overflow)


@pytest.mark.parametrize("parents,positions", [
    ((-2, 0), (7, 8)),     # unknown parent sentinel
    ((1, -1), (8, 7)),     # forward reference
    ((-1, 1), (7, 8)),     # cycle
    ((-1, 0), (7, 7)),     # child given its parent's position
    ((-1, -1), (7, 8)),    # sibling gets another branch's depth
])
def test_rejects_invalid_proposal_topology_and_positions(parents, positions):
    packet = struct.pack("!I", 7) + b"".join(
        struct.pack("!IiI", i, parent, pos) for i, (parent, pos) in enumerate(zip(parents, positions))
    )
    with pytest.raises(ValueError):
        decode_tree(packet)


def test_rejects_invalid_decisions_and_payload_lengths():
    tree = TokenTree(parent_indices=(-1, 0, 0), token_ids=(8, 2, 3), prefix_len=0)
    for bad_path in ((0, 1, 2), (1,), (0, 0), (-1,), (3,), (0, 1.5), (False,)):
        with pytest.raises(ValueError):
            encode_decision(tree, bad_path, 3)
    for bad_bonus in (-1, 2**32, 2.5):
        with pytest.raises(ValueError):
            encode_decision(tree, (), bad_bonus)
    for mask in (b"", bytes([8]), bytes([2]), bytes([7]), b"\x00\x00"):
        with pytest.raises(ValueError):
            decode_decision(struct.pack("!I", 3) + mask, tree)
    for packet in (b"", b"\x00" * 3, encode_tree(tree)[:-1], encode_tree(tree) + b"X"):
        with pytest.raises(ValueError):
            decode_tree(packet)


@pytest.mark.parametrize("dtype", ["float16", "float32", "float64"])
def test_exact_proposal_law_roundtrip(dtype):
    be = get_backend("numpy")
    tree = TokenTree((-1, 0), (0, 1), 19)
    delta = np.finfo(dtype).eps
    rows = np.asarray([[.5 - delta, .5 + delta], [.25, .75]], dtype=dtype)
    packet = encode_draft_probs(DraftProposals(tree.token_ids, rows), tree, be)
    assert packet == struct.pack("!BI", rows.itemsize, 2) + rows.astype(f"<f{rows.itemsize}").tobytes()
    received = decode_draft_probs(packet, tree, be)
    assert received.dtype == rows.dtype and received.shape == rows.shape
    np.testing.assert_array_equal(received, rows)
    if dtype == "float64":
        # Backends with a 32-bit verification accumulator refuse a wider law before conversion.
        single = ArrayBackend(np)
        single.name = "single precision"
        with pytest.raises(ValueError, match="wire precision"):
            encode_draft_probs(rows, tree, single)
        with pytest.raises(ValueError, match="wire precision"):
            decode_draft_probs(packet, tree, single)


def test_absent_and_malformed_proposal_laws():
    be = get_backend("numpy")
    tree = TokenTree((-1,), (0,))
    rows = np.asarray([[.5, .5]], np.float32)
    assert encode_draft_probs(None, tree, be) == b""
    assert decode_draft_probs(b"", tree, be) is None
    with pytest.raises(ValueError, match="tokens"):
        encode_draft_probs(DraftProposals((1,), rows), tree, be)
    with pytest.raises(ValueError, match="row"):
        encode_draft_probs(rows[0], tree, be)
    with pytest.raises(ValueError, match="precision"):
        encode_draft_probs(rows.astype("int32"), tree, be)
    data = encode_draft_probs(rows, tree, be)
    for malformed in (data[:1], b"\x07" + data[1:], struct.pack("!BI", 4, 0),
                      data[:-1], data + b"x"):
        with pytest.raises(ValueError):
            decode_draft_probs(malformed, tree, be)
