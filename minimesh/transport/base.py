"""Asynchronous tensor operations. Collective results are ordered by source rank."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from contextlib import nullcontext

from minimesh.core.backend import Array, ArrayBackend, get_backend
from minimesh.core.protocol import DEFAULT_GROUP_SIZE, ErrorFeedback, MsgType, QuantMode, WirePolicy
from minimesh.profiler.tracer import Tracer

MIN_WORLD_SIZE = 2
MAX_WORLD_SIZE = 7


def validate_world(world_size):
    if not MIN_WORLD_SIZE <= world_size <= MAX_WORLD_SIZE:
        raise ValueError(f"world_size must be between {MIN_WORLD_SIZE} and {MAX_WORLD_SIZE}")


def pending() -> Future:
    # A posted communication is committed even if its caller drops the handle.
    future = Future()
    future.set_running_or_notify_cancel()
    return future


class ConsumerFuture(Future):
    """Publish host readiness from I/O, then compute the result on its consumer."""

    def __init__(self, source, finish):
        super().__init__()
        self.set_running_or_notify_cancel()
        self._finish = finish
        self._value = None
        self._consume_lock = threading.Lock()
        self._consumed = Future()

        def ready(done):
            error = done.exception()
            if error is not None:
                self.set_exception(error)
            else:
                self._value = done.result()
                self.set_result(None)

        source.add_done_callback(ready)

    def result(self, timeout=None):
        super().result(timeout)
        with self._consume_lock:
            if not self._consumed.done():
                try:
                    self._consumed.set_result(self._finish(self._value))
                except Exception as exc:
                    self._consumed.set_exception(exc)
                finally:
                    self._value = self._finish = None
        return self._consumed.result()

    def exception(self, timeout=None):
        error = super().exception(timeout)
        if error is None and self._consumed.done():
            return self._consumed.exception()
        return error


def combine(futures: Sequence[Future], finish: Callable) -> Future:
    """Fan in in input order, keeping device work on the consumer thread."""
    output = pending()
    lock = threading.Lock()
    remaining = len(futures)
    deferred = any(isinstance(future, ConsumerFuture) for future in futures)
    values = [None] * remaining

    def completed(index, done):
        nonlocal remaining
        error = done.exception()
        with lock:
            if remaining == 0:
                return
            if error is None and not deferred:
                values[index] = done.result()
            remaining = 0 if error is not None else remaining - 1
            if remaining:
                return
        if error is not None:
            output.set_exception(error)
            return
        try:
            output.set_result(None if deferred else finish(values))
        except Exception as exc:
            output.set_exception(exc)

    if not futures:
        output.set_result(finish([]))
    for index, future in enumerate(futures):
        future.add_done_callback(lambda done, i=index: completed(i, done))
    if deferred:
        return ConsumerFuture(output, lambda _: finish([future.result() for future in futures]))
    return output


class TransportBackend(ABC):
    def __init__(self, rank: int, world_size: int, backend: ArrayBackend | None = None,
                 tracer: Tracer | None = None):
        validate_world(world_size)
        self.rank = rank
        self.world_size = world_size
        self._check_rank(rank)
        self.backend = backend if backend is not None else get_backend()
        if tracer is not None and tracer.rank != rank:
            raise ValueError("tracer rank differs from transport rank")
        self.tracer = tracer

    def _check_rank(self, peer):
        if peer not in range(self.world_size):
            raise ValueError(f"rank {peer} outside world of size {self.world_size}")

    def _span(self, name, **args):
        return self.tracer.span(name, **args) if self.tracer is not None else nullcontext()

    @abstractmethod
    def _send_many(self, value, peers, step_id, mode, msg_type, group_size, feedback) -> Future:
        """Encode once, then deliver the same frame to each peer."""

    def send(self, value: Array, dst: int, step_id: int, mode: QuantMode | WirePolicy = QuantMode.FP16,
             *, msg_type: MsgType = MsgType.DATA, group_size: int = DEFAULT_GROUP_SIZE,
             feedback: ErrorFeedback | None = None) -> Future:
        self._check_rank(dst)
        return self._send_many(value, (dst,), step_id, mode, msg_type, group_size, feedback)

    def send_to_peers(self, value: Array, peers: Sequence[int], step_id: int,
                      mode: QuantMode | WirePolicy = QuantMode.FP16, *,
                      msg_type: MsgType = MsgType.DATA, group_size: int = DEFAULT_GROUP_SIZE,
                      feedback: ErrorFeedback | None = None) -> Future:
        """Encode one frame for a selected set of destinations, without an implicit loopback."""
        members = tuple(sorted(peers))
        if len(set(members)) != len(members):
            raise ValueError("destinations must be unique")
        for peer in members:
            self._check_rank(peer)
        if not members:
            return combine([], lambda _: None)
        return self._send_many(value, members, step_id, mode, msg_type, group_size, feedback)

    @abstractmethod
    def recv(self, src: int, step_id: int, *, msg_type: MsgType = MsgType.DATA) -> Future:
        """Match (source, message type, step), independent of posting order."""

    def broadcast(self, value: Array | None, root: int, step_id: int,
                  mode: QuantMode | WirePolicy = QuantMode.FP16, *, group_size: int = DEFAULT_GROUP_SIZE,
                  feedback: ErrorFeedback | None = None, msg_type: MsgType = MsgType.BROADCAST) -> Future:
        self._check_rank(root)
        received = self.recv(root, step_id, msg_type=msg_type)
        if self.rank != root:
            return received
        sent = self._send_many(value, tuple(range(self.world_size)), step_id, mode,
                               msg_type, group_size, feedback)
        return combine([sent, received], lambda results: results[1])

    def all_reduce_sum(self, value: Array, step_id: int, mode: QuantMode | WirePolicy = QuantMode.FP16,
                       *, ranks: Sequence[int] | None = None, group_size: int = DEFAULT_GROUP_SIZE,
                       feedback: ErrorFeedback | None = None, msg_type: MsgType = MsgType.REDUCE) -> Future:
        """All-gather one wire-rounded contribution per member, then sum in FP32."""
        members = tuple(range(self.world_size)) if ranks is None else tuple(sorted(ranks))
        if self.rank not in members or len(set(members)) != len(members):
            raise ValueError("reduction members must be unique and include this rank")
        for peer in members:
            self._check_rank(peer)
        sent = self._send_many(value, members, step_id, mode, msg_type, group_size, feedback)
        received = [self.recv(src, step_id, msg_type=msg_type) for src in members]

        def accumulate(results):
            tensors = results[1:]
            if any(t.shape != tensors[0].shape for t in tensors):
                raise ValueError("AllReduce requires matching tensor shapes")
            with self._span("compute", op="all_reduce_sum", step=step_id):
                total = self.backend.cast(tensors[0], "float32")
                for tensor in tensors[1:]:
                    total = self.backend.add(total, self.backend.cast(tensor, "float32"))
                self.backend.eval(total)
            return total

        return combine([sent, *received], accumulate)

    def all_to_all(self, values: Sequence[Array], step_id: int, mode: QuantMode | WirePolicy = QuantMode.FP16,
                   *, group_size: int = DEFAULT_GROUP_SIZE,
                   feedback: ErrorFeedback | None = None,
                   msg_type: MsgType = MsgType.ALL_TO_ALL) -> Future:
        """values[dst] travels to dst. The result lists one tensor per source."""
        if len(values) != self.world_size:
            raise ValueError("All-to-All requires one tensor per destination")
        sent = [self.send(value, dst, step_id, mode, msg_type=msg_type,
                          group_size=group_size, feedback=feedback)
                for dst, value in enumerate(values)]
        received = [self.recv(src, step_id, msg_type=msg_type)
                    for src in range(self.world_size)]
        return combine(sent + received, lambda results: results[self.world_size:])

    @abstractmethod
    def close(self):
        """Release sockets and workers and fail outstanding receives."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
