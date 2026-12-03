"""One draft rank and a target group sharing an authoritative prune decision."""

from contextlib import nullcontext
from dataclasses import dataclass
import logging
from operator import index
from secrets import randbits
from threading import Lock
from struct import Struct

from minimesh.core.protocol import MsgType, QuantMode
from minimesh.core.tree_protocol import (
    decode_decision, decode_draft_probs, decode_tree, decode_tree_request, encode_decision,
    encode_draft_probs, encode_tree, encode_tree_request,
)
from minimesh.engine.speculative_tree import build_tree_attention_mask, verify_tree_lossless

DRAFT = 0
VERIFIER = 1
_YES = b"\x01"
_NO = b"\x00"
_CAPACITY = Struct("!QQ")  # Committed length and available candidate slots.


def _notify_draft_dispatched(net, step, tree, hook):
    if net.rank == DRAFT and hook is not None:
        try:
            hook(tree)
        except Exception:
            # The current verification is already in flight. A failed optional
            # lookahead must leave the current commit/flush protocol intact.
            logging.getLogger(__name__).exception("draft lookahead launch failed at step %s", step)
            if net.tracer is not None:
                with net.tracer.span("compute", op="draft_prefetch_launch_error", step=step):
                    pass


class RoundAborted(RuntimeError):
    """A participant rejected the round before the decision to commit."""


class RoundInDoubt(RuntimeError):
    """Communication failed after a commit became possible. Resynchronize the session."""


class _AdmissionRejected(RoundAborted):
    """The draft broadcast an empty proposal before any deferred KV changed."""


class _RoundChannel:
    def __init__(self, net, step, timeout):
        self.net = net
        self.step = step
        self.timeout = timeout

    def _array(self, data):
        return self.net.backend.from_bytes(data, (len(data),), "uint8")

    def wait(self, future, kind, operation):
        tracer = self.net.tracer
        if tracer is None or future.done():
            return future.result(self.timeout)
        with tracer.span("bubble_wait", step=self.step, op=operation, msg_type=kind.name):
            return future.result(self.timeout)

    def read_bytes(self, future, kind, operation="recv"):
        return self.net.backend.to_bytes(self.wait(future, kind, operation), "uint8")

    def broadcast(self, root, kind, data):
        value = self._array(data) if self.net.rank == root else None
        future = self.net.broadcast(value, root, self.step, QuantMode.RAW, msg_type=kind)
        return self.read_bytes(future, kind, "broadcast")

    def send(self, dst, kind, data):
        return self.net.send(self._array(data), dst, self.step, QuantMode.RAW, msg_type=kind)

    def recv(self, src, kind):
        return self.read_bytes(self.net.recv(src, self.step, msg_type=kind), kind)

    def report(self, kind, success):
        """The verifier collects all replies, including negative votes."""
        vote = _YES if success else _NO
        if self.net.rank != VERIFIER:
            self.wait(self.send(VERIFIER, kind, vote), kind, "send")
            return []
        failed = [] if success else [VERIFIER]
        for peer in range(self.net.world_size):
            if peer != VERIFIER and self.recv(peer, kind) != _YES:
                failed.append(peer)
        return failed


def _exchange_proposal(ch, tree, draft_probs, cache, forward):
    rank = ch.net.rank
    proposal = b""
    error = None
    if rank == DRAFT:
        limits = {p: ch.recv(p, MsgType.TREE_CAPACITY) for p in range(1, ch.net.world_size)}
        try:
            for peer, payload in limits.items():
                if len(payload) != _CAPACITY.size:
                    raise ValueError(f"target rank {peer} is unavailable for staging")
                prefix, available = _CAPACITY.unpack(payload)
                if prefix != tree.prefix_len:
                    raise ValueError(f"target rank {peer} has a different prefix")
                if len(tree.token_ids) > available:
                    raise MemoryError(f"target rank {peer} has only {available} candidate slots")
            if cache is not None:
                cache.check_speculative_capacity(len(tree.token_ids))
                if forward is None or cache.seq_len != tree.prefix_len:
                    raise ValueError("draft cache requires a matching prefix and a forward callback")
            proposal = encode_tree(tree)
            laws = encode_draft_probs(draft_probs, tree, ch.net.backend)
        except Exception as exc:
            error, proposal = exc, b""
    else:
        available = b""
        if cache is not None and not cache.has_staged and forward is not None:
            slots = min(cache.max_tree_nodes, cache.capacity - cache.seq_len)
            available = _CAPACITY.pack(cache.seq_len, slots)
        ch.wait(ch.send(DRAFT, MsgType.TREE_CAPACITY, available), MsgType.TREE_CAPACITY, "send")
    proposal = ch.broadcast(DRAFT, MsgType.TREE_PROPOSAL, proposal)
    if not proposal:
        raise RoundAborted("proposal failed encoding or cache admission") from error
    # Only the verifier needs the conditional laws. Transfer them while the
    # model computes its candidate KV and logits.
    transfer = None
    if rank == DRAFT:
        transfer = ch.send(VERIFIER, MsgType.TREE_DRAFT_PROBS, laws)
    elif rank == VERIFIER:
        transfer = ch.net.recv(DRAFT, ch.step, msg_type=MsgType.TREE_DRAFT_PROBS)
    return decode_tree(proposal), transfer


def _stage(net, tree, cache, forward):
    if forward is None:
        if cache is not None:
            raise ValueError("a rank with a KV cache needs a forward callback")
        return None
    mask = build_tree_attention_mask(tree.prefix_len, tree.parent_indices, backend=net.backend)
    output = forward(tree, mask)
    if hasattr(output, "dtype") and hasattr(output, "shape"):
        # Resolve a lazy target's final probabilities before pruning or handing
        # the staged prefix to the next round. Custom verifiers can return IDs.
        output = net.backend.array(output)
        net.backend.eval(output)
    if cache is not None and (not cache.has_staged or cache.staged_len != len(tree.token_ids)):
        raise ValueError("forward must stage one KV row per candidate")
    return output


def _select_path(tree, output, laws, backend, verify, rng):
    if verify is None:
        q = decode_draft_probs(laws, tree, backend)
        if q is None or rng is None:
            raise ValueError("stochastic verification requires draft rows and an independent RNG")
        result = verify_tree_lossless(q, output, tree, rng, backend=backend)
    else:
        if laws:
            raise ValueError("use either transmitted draft rows or a custom verifier")
        result = verify(tree, output)
    return encode_decision(tree, result.accepted_tree_indices, result.bonus_token)


def _strict_tree_round(transport, step_id, cache, *, tree=None, draft_probs=None, rng=None,
                   target_forward=None, verify=None, draft_forward=None, timeout=30.0,
                   on_draft_dispatched=None):
    """Collective on all ranks, with a fresh step ID per round.

    Rank 0 supplies a TokenTree and optionally its conditional proposal rows.
    Each target calls target_forward(tree, mask) once and stages its local K/V.
    For a quantized cache, use cache.attention_kv with tree.position_ids to
    model the sequential cache precision, and stage the original K/V rows.
    The target model owns its shard collectives. Rank 1 returns a target
    probability table [nodes+1, vocab] from that forward for the built-in
    verifier, and supplies its independent rng. Alternatively, its
    verify(tree, forward_output) callback supplies the authoritative result.
    A draft with its own KV cache stages it through draft_forward(tree, mask).
    Ranks enter rounds for one cache in the same order. Model callbacks access
    their cache on the calling thread and use timeouts on shard collectives.

    Every participant prepares the same path before rank 1 authorizes commit.
    Rank 1 waits for commit acknowledgments. The returned bonus token still
    requires an ordinary model/cache step. A lost connection after a YES vote
    requires session resynchronization before the cache can be reused.
    """
    ch = _RoundChannel(transport, step_id, timeout)
    rank = transport.rank

    with cache.round_lock if cache is not None else nullcontext():
        forward = draft_forward if rank == DRAFT else target_forward
        tree, transfer = _exchange_proposal(ch, tree, draft_probs, cache, forward)
        commit_possible = False
        decision_bytes = b""
        problem = None
        try:
            try:
                _notify_draft_dispatched(transport, step_id, tree, on_draft_dispatched)
                output = _stage(transport, tree, cache, forward)
            except Exception as exc:
                problem = exc
            try:
                if rank == DRAFT:
                    ch.wait(transfer, MsgType.TREE_DRAFT_PROBS, "send")
                elif rank == VERIFIER:
                    laws = ch.read_bytes(transfer, MsgType.TREE_DRAFT_PROBS)
                    if problem is None:
                        decision_bytes = _select_path(tree, output, laws, transport.backend, verify, rng)
            except Exception as exc:
                problem = exc

            decision_bytes = ch.broadcast(VERIFIER, MsgType.TREE_DECISION, decision_bytes)
            if not decision_bytes:
                raise RoundAborted("target verifier rejected the round") from problem
            try:
                decision = decode_decision(decision_bytes, tree)
                if problem is None and cache is not None:
                    cache.validate_accepted_path(decision.accepted_tree_indices, tree.prefix_len)
            except Exception as exc:
                problem = exc

            # Once a peer sends YES, a lost response cannot distinguish an abort
            # from a commit delivered to another rank. Preserve its prepared state.
            commit_possible = rank != VERIFIER and problem is None
            failed = ch.report(MsgType.TREE_READY, problem is None)
            if rank == VERIFIER:
                commit_possible = not failed
            authorization = ch.broadcast(VERIFIER, MsgType.TREE_COMMIT, _NO if failed else _YES)
            if authorization == _NO:
                commit_possible = False
                reason = f" by ranks {failed}" if failed else ""
                raise RoundAborted(f"KV preparation rejected{reason}") from problem
            if authorization != _YES or problem is not None:
                raise RoundInDoubt("invalid commit authorization") from problem

            publish_error = None
            try:
                if cache is not None:
                    span = (transport.tracer.span("kv_prune", step=step_id, accepted=len(decision.accepted_tree_indices))
                            if transport.tracer is not None else nullcontext())
                    with span:
                        cache.commit_accepted_path(decision.accepted_tree_indices, tree.prefix_len)
            except Exception as exc:
                publish_error = exc
            failed = ch.report(MsgType.TREE_ACK, publish_error is None)
            if failed or publish_error is not None:
                raise RoundInDoubt("a participant failed to publish the commit") from publish_error
            return decision
        except Exception as exc:
            if commit_possible and not isinstance(exc, RoundInDoubt):
                raise RoundInDoubt(f"cannot confirm commit for step {step_id}") from exc
            if not commit_possible and cache is not None and cache.has_staged:
                cache.commit_accepted_path((), tree.prefix_len)
            raise


@dataclass
class _Pending:
    step: int
    tree: object
    decision: bytes   # Available on ranks 0 and 1 until the next request.
    bonus_forward: object


class TreeSession:
    """Rank-local state for one sequence and KV cache on one transport.

    By default, rank 0 assigns a random wire ID on first use. An explicit ID
    must agree on all participants. Concurrent sessions on one transport use
    disjoint step IDs. Create a new handle after terminal flush.
    """

    def __init__(self, session_id=None):
        if session_id is not None:
            session_id = index(session_id)
            if not 0 <= session_id < 2**64:
                raise ValueError("session ID must fit u64")
        self.session_id = session_id
        self._lock = Lock()
        self._transport = None
        self._cache = None
        self._last_step = -1
        self._pending = None
        self._limits = ()
        self._closed = False
        self._failed = False

    @property
    def closed(self):
        """Whether this session consumed its terminal flush."""
        return self._closed

    def _finish(self, failed=False):
        self._failed, self._closed = failed, not failed
        self._pending, self._limits = None, ()
        self._transport = self._cache = None

    def _enter(self, net, cache, step, flush):
        if self._failed:
            raise RoundInDoubt("discard the failed session and resynchronize its caches")
        if self._closed:
            raise ValueError("tree session has been flushed")
        if flush and self._pending is None:
            raise ValueError("cannot flush a session without a pending round")
        if self._transport is None:
            self._transport, self._cache = net, cache
        if self._transport is not net or self._cache is not cache:
            raise ValueError("a tree session belongs to one transport and cache")
        if not self._last_step < step < 2**64:
            raise ValueError("each request needs a fresh increasing u64 step ID")
        self._last_step = step


_LIMITS = Struct("!QQQ")  # Initial prefix, fixed token capacity, maximum staged tree.


def _fast_limits(ch, cache, forward):
    if ch.net.rank != DRAFT:
        message = b""
        if cache is not None and not cache.has_staged and forward is not None:
            message = _LIMITS.pack(cache.seq_len, cache.capacity, cache.max_tree_nodes)
        ch.wait(ch.send(DRAFT, MsgType.TREE_CAPACITY, message), MsgType.TREE_CAPACITY, "send")
        return ()
    # Drain every report before rejecting any participant.
    messages = [ch.recv(peer, MsgType.TREE_CAPACITY) for peer in range(1, ch.net.world_size)]
    if any(len(m) != _LIMITS.size for m in messages):
        raise _AdmissionRejected("target cache or forward callback unavailable")
    return tuple(_LIMITS.unpack(m) for m in messages)


def _build_request(session, tree, draft_probs, cache, forward, backend, flush):
    pending = session._pending
    previous_step = pending.step if pending else None
    previous_decision = pending.decision if pending else b""
    proposal, laws = b"", b""
    if not flush:
        count = len(tree.token_ids)
        for base, capacity, max_nodes in session._limits:
            if pending is None and tree.prefix_len != base:
                raise ValueError("target has a different initial prefix")
            if count > max_nodes or tree.prefix_len + count > capacity:
                raise MemoryError("tree exceeds a target's fixed capacity")
        if pending is not None:
            prior = decode_decision(previous_decision, pending.tree)
            end = pending.tree.prefix_len + len(prior.accepted_tree_indices)
            if tree.prefix_len not in (end, end + 1):
                raise ValueError("next prefix disagrees with accepted path and optional bonus")
        if cache is not None:
            if cache.seq_len != tree.prefix_len or forward is None:
                raise ValueError("draft cache requires a matching prefix and forward callback")
            cache.check_speculative_capacity(count)
        proposal = encode_tree(tree)
        laws = encode_draft_probs(draft_probs, tree, backend)
    if session.session_id is None:
        session.session_id = randbits(64)
    request = encode_tree_request(session.session_id, previous_step, previous_decision, proposal, bool(laws))
    return request, laws


def _publish(ch, cache, pending, decision):
    if cache is not None:
        span = (ch.net.tracer.span("kv_prune", step=pending.step, accepted=len(decision.accepted_tree_indices))
                if ch.net.tracer is not None else nullcontext())
        with span:
            cache.commit_accepted_path(decision.accepted_tree_indices, pending.tree.prefix_len)
    if pending.bonus_forward is not None:
        pending.bonus_forward(decision.bonus_token)
        if cache is not None:
            expected = pending.tree.prefix_len + len(decision.accepted_tree_indices) + 1
            if cache.has_staged or cache.seq_len != expected:
                raise ValueError("bonus_forward must append one committed KV row")


def _apply_request(ch, session, cache, packet, flush):
    wire_id, previous_step, decision_bytes, tree, has_laws = decode_tree_request(packet)
    if session.session_id is not None and wire_id != session.session_id:
        raise ValueError("tree request belongs to a different session")
    session.session_id = wire_id
    pending = session._pending
    if (previous_step != (pending.step if pending else None)
            or (flush is not None and flush != (tree is None))
            or (tree is None and pending is None)):
        raise ValueError("tree request does not match this pending round or operation")
    decision = None
    if pending is not None:
        if pending.decision and decision_bytes != pending.decision:
            raise ValueError("piggybacked decision differs from the verifier's result")
        decision = decode_decision(decision_bytes, pending.tree)
        if ch.net.rank != DRAFT:
            # Validate before touching the previous cache, including on a request
            # carrying an inconsistent next-tree prefix.
            end = pending.tree.prefix_len + len(decision.accepted_tree_indices)
            if tree is not None and cache is not None and tree.prefix_len != end + int(pending.bonus_forward is not None):
                raise ValueError("next prefix disagrees with the deferred commit")
            _publish(ch, cache, pending, decision)
        session._pending = None
    if tree is not None and cache is not None:
        if cache.seq_len != tree.prefix_len:
            raise ValueError("request does not match the committed cache length")
        cache.check_speculative_capacity(len(tree.token_ids))
    return tree, has_laws, decision


def _fast_round(ch, session, cache, tree, draft_probs, rng, forward, verify, bonus_forward,
                flush, on_draft_dispatched):
    rank = ch.net.rank
    first = session._pending is None
    packet = laws = b""
    problem = None
    if first:
        try:
            session._limits = _fast_limits(ch, cache, forward)
        except _AdmissionRejected as exc:
            problem = exc
    if rank == DRAFT and problem is None:
        try:
            packet, laws = _build_request(session, tree, draft_probs, cache, forward, ch.net.backend, flush)
        except Exception as exc:
            # Local validation/serialization can fail before an otherwise
            # healthy broadcast. Release all targets with a retryable rejection.
            problem = exc
    packet = ch.broadcast(DRAFT, MsgType.TREE_PROPOSAL, packet)
    if not packet:
        # No participant applied the deferred commit. A new step may retry
        # this proposal or flush the previous round.
        raise _AdmissionRejected("proposal failed encoding or cache admission") from problem
    tree, has_laws, previous = _apply_request(ch, session, cache, packet, flush)
    if tree is None:
        session._finish()
        return previous

    transfer = None
    if has_laws:
        if rank == DRAFT:
            transfer = ch.send(VERIFIER, MsgType.TREE_DRAFT_PROBS, laws)
        elif rank == VERIFIER:
            transfer = ch.net.recv(DRAFT, ch.step, msg_type=MsgType.TREE_DRAFT_PROBS)
    _notify_draft_dispatched(ch.net, ch.step, tree, on_draft_dispatched)

    decision_bytes = b""
    if rank == VERIFIER:
        try:
            output = _stage(ch.net, tree, cache, forward)
            laws = ch.read_bytes(transfer, MsgType.TREE_DRAFT_PROBS) if transfer is not None else b""
            decision_bytes = _select_path(tree, output, laws, ch.net.backend, verify, rng)
        finally:
            # Even when verification fails, release the draft rank's wait.
            sent = ch.send(DRAFT, MsgType.TREE_DECISION, decision_bytes)
            ch.wait(sent, MsgType.TREE_DECISION, "send")
    else:
        _stage(ch.net, tree, cache, forward)
        if rank == DRAFT:
            if transfer is not None:
                ch.wait(transfer, MsgType.TREE_DRAFT_PROBS, "send")
            decision_bytes = ch.recv(VERIFIER, MsgType.TREE_DECISION)
            if not decision_bytes:
                raise RoundInDoubt("verifier failed after the forward was launched")

    pending = _Pending(ch.step, tree, decision_bytes, bonus_forward)
    session._pending = pending
    if rank in (DRAFT, VERIFIER):
        decision = decode_decision(decision_bytes, tree)
        if rank == DRAFT:
            _publish(ch, cache, pending, decision)
        return decision
    return None


def _piggyback(transport, step_id, cache, session, timeout, *, flush=False, tree=None,
               draft_probs=None, rng=None, forward=None, verify=None, bonus_forward=None,
               on_draft_dispatched=None):
    implicit = session is None
    if implicit:
        # A dedicated transport can serve its default decoding sequence without
        # requiring the caller to carry a session handle.
        session = getattr(transport, "_default_tree_session", None)
        if session is None:
            if flush:
                raise ValueError("default tree session was already flushed or has no pending round")
            session = vars(transport).setdefault("_default_tree_session", TreeSession())
    with session._lock, cache.round_lock if cache is not None else nullcontext():
        step_id = index(step_id)
        session._enter(transport, cache, step_id, flush)
        ch = _RoundChannel(transport, step_id, timeout)
        try:
            result = _fast_round(ch, session, cache, tree, draft_probs, rng, forward, verify,
                                 bonus_forward, flush, on_draft_dispatched)
            if implicit and session.closed:
                # Retire the completed sequence before another cache uses this endpoint.
                del transport._default_tree_session
            return result
        except _AdmissionRejected:
            raise
        except Exception as exc:
            session._finish(failed=True)
            raise RoundInDoubt(f"cannot complete piggyback request at step {step_id}") from exc


def run_tree_round(transport, step_id, cache, *, tree=None, draft_probs=None, rng=None,
                   target_forward=None, verify=None, draft_forward=None, timeout=30.0,
                   prune_mode="piggyback", session=None, bonus_forward=None,
                   on_draft_dispatched=None, accept_flush=False):
    """Verify a tree. Rank 0 proposes; rank 1 verifies using a callback or draft laws.

    In piggyback mode rank 1 replies only to rank 0. Both return the result;
    other targets return None. The draft publishes immediately. Targets keep
    the staged KV until the following request or flush, then apply its path
    before forward. Optional bonus_forward(token_id) appends one committed row
    at publication time on this rank. Without that callback the cache ends at
    the accepted path. Use matching prefix lengths in the next proposal.

    All ranks enter in order. A fast-path participant failure after launching
    forward requires discarding/resynchronizing that decoding session. For
    prepare votes, coordinated rollback and commit acknowledgements use
    strict_2pc, which returns the result on every rank. Forward callbacks stage
    the entire tree and own their model-shard collectives.

    on_draft_dispatched(tree) runs on rank zero after the proposal broadcast
    and asynchronous law transfer have been posted, before waiting for target
    verification. Use it to submit a background draft. Targets using
    accept_flush=True may consume rank zero's terminal flush in place of a new
    proposal. Check session.closed after returning from such a round.
    """
    if prune_mode == "strict_2pc":
        result = _strict_tree_round(transport, step_id, cache, tree=tree, draft_probs=draft_probs,
                                    rng=rng, target_forward=target_forward, verify=verify,
                                    draft_forward=draft_forward, timeout=timeout,
                                    on_draft_dispatched=on_draft_dispatched)
        if bonus_forward is not None:
            bonus_forward(result.bonus_token)
        return result
    if prune_mode != "piggyback":
        raise ValueError("prune_mode must be piggyback or strict_2pc")
    forward = draft_forward if transport.rank == DRAFT else target_forward
    return _piggyback(transport, step_id, cache, session, timeout, tree=tree, draft_probs=draft_probs,
                      rng=rng, forward=forward, verify=verify, bonus_forward=bonus_forward,
                      on_draft_dispatched=on_draft_dispatched,
                      flush=None if transport.rank != DRAFT and accept_flush else False)


def flush_tree_round(transport, step_id, cache, *, session=None, timeout=30.0):
    """Publish the last decision and bonus, then close the session on this rank.

    The draft sends its terminal request without an acknowledgement. A driver
    requiring cluster-wide completion waits for every participant's return.
    """
    return _piggyback(transport, step_id, cache, session, timeout, flush=True)


class JointChainChannel:
    """One request per target and a single direct tail-to-draft uint32 vector.

    An empty input vector terminates the request after publishing its final
    prefix. Every request carries the previous commit and its absolute base.
    Ring mode relays the header along the target stages ahead of activations.
    """

    header = Struct("<III")  # expected committed length, commit count, input rows

    def __init__(self, net, timeout, *, ring=False):
        self.net, self.timeout = net, timeout
        self.ring = ring

    def dispatch(self, step, base, commit, inputs):
        net = self.net
        header = self.header.pack(base, commit, len(inputs))
        ch = _RoundChannel(net, step, self.timeout)
        ids = Struct(f"<{len(inputs)}I").pack(*inputs)
        if self.ring:
            return [ch.send(1, MsgType.TREE_PROPOSAL, header + ids)]
        return [ch.send(rank, MsgType.TREE_PROPOSAL, header + (ids if rank == 1 else b""))
                for rank in range(1, net.world_size)]

    def predictions(self, step, rows):
        ch = _RoundChannel(self.net, step, self.timeout)
        data = ch.recv(self.net.world_size - 1, MsgType.PP_LOGITS)
        return Struct(f"<{rows}I").unpack(data)

    def serve(self, pipe, step, depth):
        net, stage, cache = self.net, pipe.stage, pipe.cache
        ch = _RoundChannel(net, step, self.timeout)
        request = ch.recv(net.rank - 1 if self.ring else 0, MsgType.TREE_PROPOSAL)
        base, keep, rows = self.header.unpack_from(request)
        header_len = self.header.size
        if (rows > depth + 1 or len(request) != header_len + (4 * rows if net.rank == 1 else 0)
                or base != cache.seq_len - len(cache.history) + keep
                or bool(keep) != bool(cache.history) or keep > len(cache.history)):
            raise ValueError("inconsistent joint verification request")
        if self.ring and net.rank + 1 < net.world_size:
            ch.wait(ch.send(net.rank + 1, MsgType.TREE_PROPOSAL, request[:header_len]),
                    MsgType.TREE_PROPOSAL, "relay_commit")
        if keep:
            with pipe._span("kv_prune", "joint_commit", step, 0):
                cache.commit_chain(keep)
        if not rows:
            return False
        hidden = None
        if net.rank != 1:
            hidden = ch.wait(net.recv(net.rank - 1, step, msg_type=MsgType.PP_ACTIVATION),
                             MsgType.PP_ACTIVATION, "joint_activation")
        with cache.prefill_transaction(), pipe._span("compute", "joint_verify", step, 0):
            if hidden is None:
                ids = Struct(f"<{rows}I").unpack_from(request, header_len)
                hidden = stage.embed(ids)
            out = stage.committed_hidden(hidden, range(base, base + rows), None, capture=True)
            last = net.rank == net.world_size - 1
            if last:
                out = net.backend.greedy_chain_bytes(stage.chain_logits(out))
            net.backend.eval(out, *cache.evaluation_state(), cache.history)
        mode = QuantMode.RAW if last else QuantMode.BF16
        kind = MsgType.PP_LOGITS if last else MsgType.PP_ACTIVATION
        future = net.send(out, 0 if last else net.rank + 1, step, mode, msg_type=kind)
        ch.wait(future, kind, "joint_send")
        return True
