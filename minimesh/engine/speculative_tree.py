"""Token-tree topology, parallel attention visibility and stochastic verification."""

from __future__ import annotations

from dataclasses import dataclass, field
from operator import index

from minimesh.core.backend import Array, ArrayBackend, get_backend


def _integer(value):
    if isinstance(value, bool):
        raise ValueError("expected an integer index")
    try:
        return index(value)
    except TypeError as exc:
        raise ValueError("expected an integer index") from exc


def _parents(parent_indices):
    parents = tuple(_integer(p) for p in parent_indices)
    for node, parent in enumerate(parents):
        if not -1 <= parent < node:
            raise ValueError("each parent must be -1 (prefix) or an earlier node")
    return parents


def _prefix_length(value):
    length = _integer(value)
    if length < 0:
        raise ValueError("prefix_len must be nonnegative")
    return length


def _tokens(token_ids):
    tokens = tuple(_integer(token) for token in token_ids)
    if any(t < 0 for t in tokens):
        raise ValueError("token IDs must be nonnegative")
    return tokens


def _children(parents):
    # Slot zero represents the prefix; node i owns slot i+1.
    children = [[] for _ in range(len(parents) + 1)]
    for node, parent in enumerate(parents):
        children[parent + 1].append(node)
    return children


@dataclass(frozen=True)
class TokenTree:
    """Topologically ordered candidates. Prefix children have depth zero."""

    parent_indices: tuple[int, ...]
    token_ids: tuple[int, ...]
    prefix_len: int = 0
    depth: tuple[int, ...] = field(init=False)
    position_ids: tuple[int, ...] = field(init=False)

    def __post_init__(self):
        parents = _parents(self.parent_indices)
        tokens = _tokens(self.token_ids)
        prefix_len = _prefix_length(self.prefix_len)
        if len(tokens) != len(parents):
            raise ValueError("one token ID is required for each tree node")
        depths = []
        for parent in parents:
            depths.append(0 if parent == -1 else depths[parent] + 1)
        object.__setattr__(self, "parent_indices", parents)
        object.__setattr__(self, "token_ids", tokens)
        object.__setattr__(self, "prefix_len", prefix_len)
        object.__setattr__(self, "depth", tuple(depths))
        object.__setattr__(self, "position_ids", tuple(prefix_len + depth for depth in depths))


def build_tree_attention_mask(prefix_len, parent_indices, *, backend: ArrayBackend | None = None):
    """Boolean [candidate, prefix + candidate] mask. True means attend.

    Each candidate sees the entire committed prefix, itself and its ancestors.
    DFS preorder maps each subtree to one interval, including when siblings'
    descendants are interleaved in the original tensor.
    """
    prefix_len = _prefix_length(prefix_len)
    parents = _parents(parent_indices)
    children = _children(parents)
    starts = [0] * len(parents)
    ends = [0] * len(parents)
    stack = list(reversed(children[0]))
    time = 0
    while stack:
        node = stack.pop()
        if node < 0:
            ends[~node] = time
            continue
        starts[node] = time
        time += 1
        stack.append(~node)  # Exit after visiting every descendant.
        stack.extend(reversed(children[node + 1]))
    backend = backend if backend is not None else get_backend()
    return backend.tree_attention_mask_from_intervals(prefix_len, starts, ends)


@dataclass(frozen=True)
class DraftProposals:
    """Observed token for each node and the conditional categorical law that produced it."""

    token_ids: tuple[int, ...]
    probabilities: Array

    def __post_init__(self):
        object.__setattr__(self, "token_ids", _tokens(self.token_ids))


@dataclass(frozen=True)
class VerificationResult:
    accepted_tree_indices: tuple[int, ...]
    bonus_token: int


def _uniform(rng):
    uniform = float(rng.random())
    if not 0 <= uniform < 1:
        raise ValueError("rng.random() must return a uniform variate in [0, 1)")
    return uniform


def sample_draft_tree(parent_indices, next_probabilities, rng, *, vocab_size, prefix_len=0,
                      backend: ArrayBackend | None = None) -> tuple[TokenTree, DraftProposals]:
    """Draw one proposal per supplied node and retain its conditional law.

    next_probabilities(path_tokens, earlier_siblings) returns a vocabulary
    probability vector, conditional on these tuples. The path starts just
    after the committed prefix. A without-replacement draft must zero prior
    sibling tokens and renormalize before returning the vector. An independent
    sibling proposal can ignore the second tuple. The callback can close over
    the draft model's prefix KV. Use an independent uniform stream to verify.
    """
    parents = _parents(parent_indices)
    prefix_len = _prefix_length(prefix_len)
    width = _integer(vocab_size)
    if width < 1:
        raise ValueError("vocab_size must be positive")
    backend = backend if backend is not None else get_backend()
    siblings = [[] for _ in range(len(parents) + 1)]
    tokens, rows = [], []
    for parent in parents:
        path = []
        ancestor = parent
        while ancestor >= 0:
            path.append(tokens[ancestor])
            ancestor = parents[ancestor]
        seen = siblings[parent + 1]
        row = next_probabilities(tuple(reversed(path)), tuple(seen))
        stored, law = backend.prepare_draft_row(row, width)
        token = backend.categorical_index(law, _uniform(rng))
        seen.append(token)
        tokens.append(token)
        rows.append(stored)
    probabilities = backend.stack(rows) if rows else backend.zeros((0, width), "float32")
    tree = TokenTree(parents, tokens, prefix_len)
    return tree, DraftProposals(tree.token_ids, probabilities)


def verify_tree_lossless(draft_probs, target_probs, parent_indices, rng, *,
                         token_ids=None, backend: ArrayBackend | None = None) -> VerificationResult:
    """Verify one candidate tree and emit one additional target-distributed token.

    Supply DraftProposals(tokens, q) with raw parents, or pass a plain q matrix
    and a TokenTree (or the token_ids keyword). q[i] is the actual probability
    law of the observed token at node i given the history exposed to the
    verifier. Siblings are tried in array order. For sampling without
    replacement, supply the successive conditional, renormalized rows. For a
    deterministic top-k list each trial has a point-mass proposal. The
    verifier's uniforms must be independent of the draft draws.

    target_probs[0] predicts after the prefix; target_probs[i+1] predicts
    after node i. Both tables have the same vocabulary columns. On a sibling
    trial, acceptance contributes mass min(r, q) at the proposed tokens. Its
    complement has mass sum((r-q)_+), so sampling the normalized positive
    residual after rejection exactly restores r. Retrying another proposal
    against this residual preserves the same identity. After acceptance,
    verification restarts with that child's target row.

    A leaf samples its target row as the bonus. Exhausting siblings samples
    their final residual. The caller appends the bonus separately to the cache.
    """
    if isinstance(draft_probs, DraftProposals):
        if token_ids is not None:
            raise ValueError("supply token IDs only once")
        token_ids = draft_probs.token_ids
        draft_probs = draft_probs.probabilities
    if isinstance(parent_indices, TokenTree):
        tree = parent_indices
        if token_ids is not None and _tokens(token_ids) != tree.token_ids:
            raise ValueError("draft token IDs disagree with tree")
        parents, tokens = tree.parent_indices, tree.token_ids
    else:
        if token_ids is None:
            raise ValueError("observed token IDs are required to verify a sampled proposal")
        parents, tokens = _parents(parent_indices), _tokens(token_ids)
    if len(tokens) != len(parents):
        raise ValueError("one observed proposal is required per node")

    backend = backend if backend is not None else get_backend()
    target = backend.probability_rows(target_probs, len(parents) + 1)
    vocab = target.shape[1]
    draft = backend.probability_rows(draft_probs, len(parents), vocab)
    if any(t >= vocab for t in tokens) or not backend.observed_proposals_supported(draft, tokens):
        raise ValueError("observed token must have positive probability in its draft row")

    children = _children(parents)
    accepted = []
    slot = 0
    while True:
        remaining = target[slot]
        for node in children[slot]:
            token = tokens[node]
            p = float(remaining[token].item())
            q = float(draft[node, token].item())
            if _uniform(rng) < min(1.0, p / q):
                accepted.append(node)
                slot = node + 1
                break
            remaining = backend.positive_residual(remaining, draft[node])
        else:
            bonus = backend.categorical_index(remaining, _uniform(rng))
            return VerificationResult(tuple(accepted), bonus)


@dataclass(frozen=True)
class DraftConfidence:
    threshold: float = 0.55
    min_k: int = 1
    max_k: int = 6

    def __post_init__(self):
        if isinstance(self.threshold, bool) or not 0 <= self.threshold <= 1:
            raise ValueError("draft confidence threshold must be in [0, 1]")
        if not 1 <= _integer(self.min_k) <= _integer(self.max_k) <= 6:
            raise ValueError("adaptive draft bounds must satisfy 1 <= min <= max <= 6")

    def allows_prefetch(self, probability):
        return probability is not None and probability >= self.threshold


def supports_joint_chain(loader):
    """Families sharing the native Qwen3.5 full and gated-delta cache journal."""
    return loader.config.model_type.removesuffix("_text") in ("qwen3_5", "qwen3_5_moe")


def verify_greedy_chain(draft, predictions):
    """Return the accepted candidates followed by the target's correction or bonus."""
    if len(predictions) != len(draft) + 1:
        raise ValueError("a chain needs one target prediction per input, including its root")
    accepted = next((i for i, token in enumerate(draft) if token != predictions[i]), len(draft))
    return [*draft[:accepted], predictions[accepted]]
