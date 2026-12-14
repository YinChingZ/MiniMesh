"""Payloads for the step-tagged RAW frames in the shared MiniMesh protocol.

A proposal contains a u32 prefix length followed by (u32 token, i32 parent,
u32 absolute position) records. A decision contains a u32 bonus token followed
by one bit per node of this step's proposal, least significant bit first.
Control integers use network byte order. The optional draft-law table carries
an item size, u32 vocabulary width and exact little-endian floating-point rows. The
outer frame carries the payload length.
"""

from collections.abc import Iterable
from operator import index
import struct

from minimesh.core.backend import ArrayBackend
from minimesh.core.protocol import MAX_BYTES, MsgType
from minimesh.engine.speculative_tree import DraftProposals, TokenTree, VerificationResult

__all__ = ["MsgType", "encode_tree", "decode_tree", "encode_decision", "decode_decision",
           "encode_draft_probs", "decode_draft_probs", "encode_tree_request", "decode_tree_request"]

_U32 = struct.Struct("!I")
_NODE = struct.Struct("!IiI")
_LAW = struct.Struct("!BI")
_FLOAT_SIZES = {"float16": 2, "float32": 4, "float64": 8}
_FLOAT_NAMES = {size: name for name, size in _FLOAT_SIZES.items()}


def _integer(value, field):
    if isinstance(value, bool):
        raise ValueError(f"{field} must be an integer")
    try:
        return index(value)
    except TypeError as exc:
        raise ValueError(f"{field} must be an integer") from exc


def _u32(value, field):
    integer = _integer(value, field)
    if not 0 <= integer <= 0xFFFFFFFF:
        raise ValueError(f"{field} exceeds the u32 wire range")
    return integer


def encode_tree(tree: TokenTree) -> bytes:
    size = _U32.size + len(tree.token_ids) * _NODE.size
    if size > MAX_BYTES:
        raise ValueError("proposal exceeds the frame size limit")
    packet = bytearray(size)
    _U32.pack_into(packet, 0, _u32(tree.prefix_len, "prefix length"))
    rows = zip(tree.token_ids, tree.parent_indices, tree.position_ids, strict=True)
    offset = _U32.size
    for token, parent, position in rows:
        # TokenTree validates parents against their topological index. The frame
        # size limit keeps every nonnegative index within signed 32-bit range.
        _NODE.pack_into(packet, offset, _u32(token, "token ID"), parent, _u32(position, "position"))
        offset += _NODE.size
    return bytes(packet)


def decode_tree(data: bytes) -> TokenTree:
    size = len(data)
    if size < _U32.size or size > MAX_BYTES or (size - _U32.size) % _NODE.size:
        raise ValueError("invalid proposal payload length")
    prefix_len, = _U32.unpack_from(data)
    tokens, parents, positions = [], [], []
    for token, parent, position in _NODE.iter_unpack(memoryview(data)[_U32.size:]):
        tokens.append(token)
        parents.append(parent)
        positions.append(position)
    tree = TokenTree(parent_indices=parents, token_ids=tokens, prefix_len=prefix_len)
    if tree.position_ids != tuple(positions):
        raise ValueError("proposal positions disagree with the prefix and tree depths")
    return tree


def encode_draft_probs(draft_probs, tree: TokenTree, backend: ArrayBackend) -> bytes:
    """Serialize the original proposal law for each node without normalization."""
    if draft_probs is None:
        return b""
    if isinstance(draft_probs, DraftProposals):
        if draft_probs.token_ids != tree.token_ids:
            raise ValueError("proposal tokens disagree with the tree")
        draft_probs = draft_probs.probabilities
    rows, dtype = backend.probability_wire_array(draft_probs)
    if rows.ndim != 2 or rows.shape[0] != len(tree.token_ids) or rows.shape[1] < 1:
        raise ValueError("expected one draft probability row per tree node and a nonempty vocabulary")
    width = _u32(rows.shape[1], "vocabulary width")
    itemsize = _FLOAT_SIZES[dtype]
    if _LAW.size + rows.size * itemsize > MAX_BYTES:
        raise ValueError("draft laws exceed the frame size limit")
    return _LAW.pack(itemsize, width) + backend.to_bytes(rows, dtype)


def decode_draft_probs(data: bytes, tree: TokenTree, backend: ArrayBackend):
    """Return the exact conditional rows, or None for an omitted table."""
    if not data:
        return None
    if not _LAW.size <= len(data) <= MAX_BYTES:
        raise ValueError("invalid draft probability payload length")
    itemsize, width = _LAW.unpack_from(data)
    count = len(tree.token_ids)
    if itemsize not in _FLOAT_NAMES or not width or len(data) != _LAW.size + count * width * itemsize:
        raise ValueError("draft probability layout disagrees with this tree")
    dtype = _FLOAT_NAMES[itemsize]
    backend.require_probability_wire_dtype(dtype)
    return backend.from_bytes(memoryview(data)[_LAW.size:], (count, width), dtype)


def _checked_path(tree, indices):
    path = []
    parent = -1
    for candidate in indices:
        node = _integer(candidate, "accepted tree index")
        if not 0 <= node < len(tree.parent_indices) or tree.parent_indices[node] != parent:
            raise ValueError("accepted tree indices must form a root-to-node path")
        path.append(node)
        parent = node
    return tuple(path)


def encode_decision(tree: TokenTree, accepted_tree_indices: Iterable[int], bonus_token: int) -> bytes:
    path = _checked_path(tree, accepted_tree_indices)
    mask = bytearray((len(tree.token_ids) + 7) // 8)
    for node in path:
        mask[node // 8] |= 1 << (node % 8)
    return _U32.pack(_u32(bonus_token, "bonus token")) + mask


def decode_decision(data: bytes, tree: TokenTree) -> VerificationResult:
    count = len(tree.token_ids)
    if len(data) != _U32.size + (count + 7) // 8:
        raise ValueError("decision payload length disagrees with this tree")
    bonus, = _U32.unpack_from(data)
    mask = memoryview(data)[_U32.size:]
    if count % 8 and mask[-1] >> (count % 8):
        raise ValueError("nonzero unused decision bits")
    nodes = (i for i in range(count) if mask[i // 8] & (1 << (i % 8)))
    return VerificationResult(accepted_tree_indices=_checked_path(tree, nodes), bonus_token=bonus)


# Outer frame step_id identifies this request. The session and previous frame
# step bind a prune mask to the exact staged tree. A flush has no proposal body.
_REQUEST = struct.Struct("!QB")  # session ID, flags (previous, tree, draft laws)
_PRIOR = struct.Struct("!QI")    # previous step, byte length of packed decision


def encode_tree_request(session_id, previous_step, previous_decision, proposal, has_laws=False):
    """Frame one new proposal (or terminal flush) with its predecessor's decision."""
    session_id = _integer(session_id, "session ID")
    if not 0 <= session_id < 2**64:
        raise ValueError("session ID must fit u64")
    if (previous_step is None) != (not previous_decision):
        raise ValueError("a previous step and decision must be supplied together")
    if previous_step is not None:
        previous_step = _integer(previous_step, "previous step")
        if not 0 <= previous_step < 2**64 or not _U32.size <= len(previous_decision) <= MAX_BYTES:
            raise ValueError("invalid prior step or decision length")
    if not proposal and (previous_step is None or has_laws):
        raise ValueError("flush requires a previous decision and no draft laws")
    flags = bool(previous_decision) | (bool(proposal) << 1) | (bool(has_laws) << 2)
    header = _REQUEST.pack(session_id, flags)
    if previous_decision:
        header += _PRIOR.pack(previous_step, len(previous_decision))
    if len(header) + len(previous_decision) + len(proposal) > MAX_BYTES:
        raise ValueError("tree request exceeds the frame size limit")
    return header + previous_decision + proposal


def decode_tree_request(data):
    if not _REQUEST.size <= len(data) <= MAX_BYTES:
        raise ValueError("invalid tree request size")
    session_id, flags = _REQUEST.unpack_from(data)
    if flags not in (1, 2, 3, 6, 7):
        raise ValueError("invalid tree request flags")
    offset = _REQUEST.size
    previous_step, decision = None, b""
    if flags & 1:
        if len(data) < offset + _PRIOR.size:
            raise ValueError("truncated prior round header")
        previous_step, length = _PRIOR.unpack_from(data, offset)
        offset += _PRIOR.size
        if length < _U32.size or length > len(data) - offset:
            raise ValueError("invalid prior decision length")
        decision = data[offset:offset + length]
        offset += length
    if bool(flags & 2) != (len(data) > offset):
        raise ValueError("tree request body disagrees with flags")
    tree = decode_tree(data[offset:]) if flags & 2 else None
    return session_id, previous_step, decision, tree, bool(flags & 4)
