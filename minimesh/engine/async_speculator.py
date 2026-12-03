"""Rank-zero lookahead drafting with one bounded, discardable prediction."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from hashlib import blake2b
from math import log
from operator import index
from random import Random
from struct import Struct

from minimesh.core.backend import get_backend
from minimesh.engine.speculative_tree import DraftProposals, TokenTree


_TOKEN = Struct("!I")
_STEP = Struct("!Q")


def _tokens(prefix):
    tokens = tuple(index(t) for t in prefix)
    if any(t < 0 or t > 0xffffffff for t in tokens):
        raise ValueError("draft context tokens must fit u32")
    return tokens


def _step(value):
    step = index(value)
    if not 0 <= step < 2**64:
        raise ValueError("draft step must fit u64")
    return step


def most_probable_leaf(tree, draft_probs, *, backend=None, edge_probabilities=None):
    """Return a root-to-leaf index path under the draft's base next-token laws.

    For ordered siblings drawn without replacement, the first trial's row is
    the distribution before earlier siblings were excluded. Score every sibling
    at that context using this row. Maximize path log probability and prefer
    the earlier leaf on ties. Deterministic ranked proposals have point-mass
    sampling laws. For those, pass the model's probability of each tree edge
    separately to score the hypothetical path under the underlying model.
    """
    if not tree.token_ids:
        return ()
    if edge_probabilities is not None:
        scores = tuple(float(p) for p in edge_probabilities)
        if len(scores) != len(tree.token_ids) or any(not 0 <= p <= 1 for p in scores):
            raise ValueError("provide one finite probability in [0,1] per tree edge")
    else:
        backend = backend if backend is not None else get_backend()
        if isinstance(draft_probs, DraftProposals):
            if draft_probs.token_ids != tree.token_ids:
                raise ValueError("draft probabilities belong to a different token tree")
            draft_probs = draft_probs.probabilities
        q = backend.probability_rows(draft_probs, len(tree.token_ids))
        if max(tree.token_ids) >= q.shape[1]:
            raise ValueError("candidate token outside draft vocabulary")
        first_trial = {}
        base = [first_trial.setdefault(parent, i) for i, parent in enumerate(tree.parent_indices)]
        # Only branch scores are transferred to the host for the topology decision.
        scores = q[backend.array(base, "int32"), backend.array(tree.token_ids, "int32")].tolist()
    internal = set(tree.parent_indices)
    totals = []
    for parent, p in zip(tree.parent_indices, scores):
        totals.append((totals[parent] if parent >= 0 else 0) + (log(p) if p > 0 else -float("inf")))
    leaf = max((i for i in range(len(totals)) if i not in internal), key=totals.__getitem__)
    path = []
    while leaf != -1:
        path.append(leaf)
        leaf = tree.parent_indices[leaf]
    return tuple(reversed(path))


class AsyncSpeculator:
    """One draft stream for one sequence, owned by the rank-zero driver thread.

    build_proposal(prefix_tuple, *, step, rng) constructs a fresh (TokenTree,
    draft_laws) from immutable context and a private RNG. It can share read-only
    model weights. Model callbacks must reconstruct or privately own hypothetical
    KV and must never write the active sequence's KV. All builder calls are
    serialized, even on misses. A separate speculative_builder can own private
    persistent model scratch with the same proposal semantics.

    Only one prediction can be submitted between calls to propose. A hit must
    match the entire authoritative token prefix (including bonus) and the next
    step. A wrong prediction, or a failed optional worker, falls back to the
    same build as synchronous decoding. A running model kernel finishes before
    its scratch can be reused. ready_hits counts predictions completed by the
    time the authoritative prefix was supplied.
    """

    def __init__(self, build_proposal, *, seed=0, backend=None, tracer=None,
                 enabled=True, speculative_builder=None):
        self._build = build_proposal
        self._lookahead_build = build_proposal if speculative_builder is None else speculative_builder
        self.backend = backend if backend is not None else get_backend()
        self.tracer = tracer
        self.enabled = enabled
        self._seed = str(index(seed)).encode("ascii")
        self._worker = ThreadPoolExecutor(1, thread_name_prefix="minimesh-draft") if enabled else None
        self._pending = None
        self._closed = False
        self.hits = self.misses = self.cold = self.ready_hits = self.worker_errors = 0

    def _span(self, name, **args):
        return self.tracer.span(name, **args) if self.tracer is not None else nullcontext()

    def _generate(self, builder, prefix, step):
        digest = blake2b(self._seed, digest_size=16, person=b"MiniMeshDraft")
        digest.update(_STEP.pack(step))
        for token in prefix:
            digest.update(_TOKEN.pack(token))
        rng = Random(int.from_bytes(digest.digest(), "big"))
        tree, laws = builder(prefix, step=step, rng=rng)
        if not isinstance(tree, TokenTree) or tree.prefix_len != len(prefix):
            raise ValueError("draft builder returned a tree for the wrong prefix")
        if laws is not None:
            wrapped = isinstance(laws, DraftProposals)
            if wrapped and laws.token_ids != tree.token_ids:
                raise ValueError("proposal laws disagree with the observed tree tokens")
            raw = laws.probabilities if wrapped else laws
            # Retain private storage even when the draft reuses its output buffer.
            snapshot = self.backend.stack((self.backend.array(raw),))[0]
            self.backend.eval(snapshot)
            laws = DraftProposals(tree.token_ids, snapshot) if wrapped else snapshot
        return tree, laws

    def prefetch(self, committed_tokens, tree, laws, *, step, bonus_argmax, next_step=None,
                 branch_probabilities=None, predictor=None):
        """Submit a probability-based or model-owned tentative continuation at dispatch."""
        if self._closed:
            raise RuntimeError("draft stream is closed")
        if not self.enabled:
            return
        if self._pending is not None:
            raise RuntimeError("consume or discard the outstanding prediction first")
        prefix = _tokens(committed_tokens)
        step = _step(step)
        next_step = _step(step + 1 if next_step is None else next_step)
        if tree.prefix_len != len(prefix):
            raise ValueError("dispatched tree does not match the supplied prefix")

        def predict():
            with self._span("compute", op="draft_prefetch", step=step, next_step=next_step):
                if predictor is not None:
                    return predictor(prefix, tree)
                scores = branch_probabilities(prefix, tree) if branch_probabilities is not None else None
                path = most_probable_leaf(tree, laws, backend=self.backend, edge_probabilities=scores)
                context = prefix + tuple(tree.token_ids[i] for i in path)
                bonus = _tokens((bonus_argmax(context),))
                predicted = context + bonus
                return predicted, self._generate(self._lookahead_build, predicted, next_step)

        self._pending = (next_step, self._worker.submit(predict))

    def propose(self, committed_tokens, *, step):
        if self._closed:
            raise RuntimeError("draft stream is closed")
        prefix, step = _tokens(committed_tokens), _step(step)
        if self._pending is not None:
            expected_step, future = self._pending
            self._pending = None
            ready = future.done()
            try:
                wait = nullcontext() if ready else self._span("bubble_wait", op="draft_prefetch_wait", step=step)
                with wait:
                    predicted, proposal = future.result()
                hit = expected_step == step and prefix == predicted
                reason = "context" if expected_step == step else "step"
            except Exception:
                hit, reason = False, "worker_error"
                self.worker_errors += 1
            if hit:
                self.hits += 1
                self.ready_hits += int(ready)
                with self._span("compute", op="draft_prefetch_hit", step=step, ready=ready):
                    return proposal
            self.misses += 1
            with self._span("compute", op="draft_prefetch_miss", step=step, reason=reason, ready=ready):
                return self._generate(self._build, prefix, step)
        self.cold += 1
        with self._span("compute", op="draft_sync", step=step):
            return self._generate(self._build, prefix, step)

    def discard(self):
        """Drain and release a prediction after a failed round or at sequence end."""
        if self._pending is not None:
            _, future = self._pending
            self._pending = None
            if not future.cancel():
                try:
                    future.result()
                except Exception:
                    self.worker_errors += 1

    def close(self):
        self._closed = True
        self.discard()
        if self._worker is not None:
            self._worker.shutdown(wait=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
