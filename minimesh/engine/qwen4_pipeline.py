"""Run rank-local Qwen4 text stages over persistent nearest-neighbor TCP."""

from contextlib import nullcontext
from dataclasses import asdict
import json
from struct import Struct
from time import perf_counter, time_ns

from minimesh.core.protocol import MsgType, QuantMode
from minimesh.transport.tcp_async import TCPTransport


def ring_transport(rank, cluster, port, backend, plane, tracer=None, *, ports=None, listener=None):
    nodes = cluster["nodes"]
    if plane not in ("tb4", "gige"):
        raise ValueError("plane must be tb4 or gige")
    world = len(nodes)
    if not 2 <= world <= 7:
        raise ValueError("expected 2 through 7 stages")
    peers = {(rank - 1) % world, (rank + 1) % world}
    address = "data_host" if plane == "tb4" else "ssh_host"
    ports = [port] * world if ports is None else ports
    endpoints = [(node[address], number) for node, number in zip(nodes, ports, strict=True)]
    routes = {}
    if plane == "tb4":
        aliases = {node["alias"]: i for i, node in enumerate(nodes)}
        for left, right in cluster["links"]:
            a, b = aliases[left["node"]], aliases[right["node"]]
            if rank == a and b in peers:
                routes[b] = tuple(item["address"].split("/")[0] for item in (left, right))
            if rank == b and a in peers:
                routes[a] = tuple(item["address"].split("/")[0] for item in (right, left))
        if routes.keys() != peers:
            raise ValueError("each pipeline neighbor requires a physical TB4 edge")
    else:
        routes = {peer: (endpoints[rank][0], endpoints[peer][0]) for peer in peers}
    # Keep a listener on either side of an outbound-only host.
    dial_order = sorted(range(world), key=lambda i: bool(nodes[i].get("tcp_outbound_only")))
    return TCPTransport(rank, endpoints, backend=backend, tracer=tracer, dial_order=dial_order,
                        peer_routes=routes, connected_peers=peers, connect_timeout=90, listener=listener)


_TOKEN = Struct("<I")
_DECISION = Struct("<BI")
_MTP_FORWARD, _MTP_PROJECT, _MTP_VERIFY, _MTP_FAST_VERIFY = 7, 8, 9, 10
_FAST_HEADER = Struct("<BBI")


def mtp_proposal_bytes(tokens):
    if not 2 <= len(tokens) <= 6:
        raise ValueError("Qwen4 MTP proposals must contain a bonus and 1–5 drafts")
    return b"".join(_TOKEN.pack(token) for token in tokens)


def mtp_proposal_ids(wire, k):
    if not 1 <= k <= 5 or len(wire) != (k + 1) * _TOKEN.size:
        raise ValueError("invalid Qwen4 MTP proposal payload length")
    return [token for (token,) in _TOKEN.iter_unpack(wire)]


def fast_reply_bytes(retained, tokens):
    if not 1 <= retained <= 6 or not 1 <= len(tokens) <= 6:
        raise ValueError("invalid Qwen4 fast verification reply")
    return bytes([retained]) + b"".join(_TOKEN.pack(token) for token in tokens)


def fast_reply_ids(wire, previous_width, remaining, k):
    if not wire or not 1 <= wire[0] <= previous_width:
        raise ValueError("invalid Qwen4 fast acceptance count")
    retained = wire[0]
    width = 1 + min(k, max(0, remaining - retained))
    if len(wire) != 1 + width * _TOKEN.size:
        raise ValueError("invalid Qwen4 fast next proposal width")
    return retained, [token for (token,) in _TOKEN.iter_unpack(wire[1:])]


class Qwen4Pipeline:
    def __init__(self, stage, net, record, timeout=120, *, mtp_k=0, verify_mode="batched", audit=None):
        if stage.rank != net.rank or stage.last != (net.rank == net.world_size - 1):
            raise ValueError("stage manifest does not match network rank")
        self.stage = stage
        self.net = net
        self.record = record
        self.timeout = timeout
        self.previous = (net.rank - 1) % net.world_size
        self.next = (net.rank + 1) % net.world_size
        self.caches = stage.fresh_state()
        self.prefix = None
        self.offset = 0
        self.pipe2 = getattr(stage, "pipe2", None) is not None
        self.pipe2_state = stage.array_cache(size=4) if self.pipe2 and net.rank == 0 else None
        self.pipe2_prefix = None
        if mtp_k not in range(6):
            raise ValueError("mtp_k must be between 0 and 5")
        if verify_mode not in ("batched", "serial"):
            raise ValueError("Qwen4 verify mode must be batched or serial")
        if mtp_k and self.pipe2 and verify_mode != "batched":
            raise ValueError("Qwen4 Pipe2 requires native batch verification")
        self.mtp_k = mtp_k
        self.fast_mtp = bool(mtp_k and verify_mode == "batched")
        self.pending_retained = None
        self.mtp = None
        if mtp_k and stage.last:
            started = perf_counter()
            self.mtp = stage.load_mtp()
            self.record(dict(step=-1, task="mtp_model_load", rank=net.rank, seconds=perf_counter() - started))
        self.mtp_prefix = None
        self.transaction = None
        self.proposal = None
        self.verification_hidden = None
        self.reward = None
        self.audit = audit

    def _recv(self, peer, step, kind):
        start = perf_counter()
        value = self.net.recv(peer, step, msg_type=kind).result(self.timeout)
        self.record(dict(step=step, rank=self.net.rank, peer=peer, task="receive_wait",
                         message=kind.name, seconds=perf_counter() - start))
        return value

    def _send(self, value, step, kind, mode):
        start = perf_counter()
        self.net.send(value, self.next, step, mode, msg_type=kind).result(self.timeout)
        self.record(dict(step=step, rank=self.net.rank, peer=self.next, task="send",
                         message=kind.name, seconds=perf_counter() - start))

    def _raw(self, wire):
        return self.net.backend.from_bytes(wire, (len(wire),), "uint8")

    def _wire(self, step, kind=MsgType.PP_LOGITS):
        return self.net.backend.to_bytes(self._recv(self.previous, step, kind), "uint8")

    def _encode(self, value):
        wire = json.dumps(value, separators=(",", ":")).encode()
        return self._raw(wire)

    def _decode(self, value):
        return json.loads(self.net.backend.to_bytes(value, "uint8"))

    def _encode_control(self, command):
        op = command["op"]
        if op == "mtp_commit":
            return self._raw(bytes([command["retained"]]))
        if self.fast_mtp and op == "mtp_verify":
            ids, = command["ids"]
            header = _FAST_HEADER.pack(_MTP_FAST_VERIFY, command.get("previous_retained", 0),
                                       command["remaining"])
            return self._raw(header + mtp_proposal_bytes(ids))
        if self.mtp_k and "previous_retained" not in command and op in ("forward", "mtp_verify") and "positions" not in command:
            ids, = command["ids"]
            tag = _MTP_VERIFY if op == "mtp_verify" else _MTP_PROJECT if command["project"] else _MTP_FORWARD
            wire = bytearray(1 + len(ids) * _TOKEN.size)
            wire[0] = tag
            for i, token in enumerate(ids):
                _TOKEN.pack_into(wire, 1 + i * _TOKEN.size, token)
            return self._raw(wire)
        return self._encode(command)

    def _decode_control(self, wire):
        if len(wire) == 1:
            return dict(op="mtp_commit", retained=wire[0])
        if self.fast_mtp and wire[0] == _MTP_FAST_VERIFY:
            _, retained, remaining = _FAST_HEADER.unpack_from(wire)
            tokens = [token for (token,) in _TOKEN.iter_unpack(wire[_FAST_HEADER.size:])]
            return dict(op="mtp_verify", ids=[tokens], project=True, remaining=remaining,
                        previous_retained=retained)
        if self.mtp_k and wire[0] in (_MTP_FORWARD, _MTP_PROJECT, _MTP_VERIFY):
            tag = wire[0]
            ids = [token for (token,) in _TOKEN.iter_unpack(wire[1:])]
            return dict(op="mtp_verify" if tag == _MTP_VERIFY else "forward",
                        ids=[ids], project=tag != _MTP_FORWARD)
        return json.loads(wire)

    def _settle(self, retained):
        if self.transaction is None or not 1 <= retained <= self.transaction[0].length:
            raise ValueError("invalid Qwen4 verification commit")
        rejected = self.transaction[0].length - retained
        if self.fast_mtp:
            split = {"pipe2_state": self.pipe2_state} if self.pipe2_state is not None else {}
            self.stage.commit_verification(self.caches, self.transaction, retained, fast=True, **split)
        else:
            self.stage.commit_verification(self.caches, self.transaction, retained)
        self.transaction = None
        self.offset -= rejected
        if self.mtp is not None:
            if self.fast_mtp:
                self.mtp.settle(self.proposal, retained, self.reward, self.verification_hidden, sync=False)
            else:
                self.mtp.settle(self.proposal, retained, self.reward, self.verification_hidden)
            self.proposal = self.verification_hidden = None

    def _apply(self, step, command, hidden, embeddings=None):
        start = perf_counter()
        op = command["op"]
        if op in ("reset", "clear"):
            self.caches, self.offset = self.stage.fresh_state(), 0
            if self.pipe2_state is not None:
                self.pipe2_state[3] = None
            if self.mtp is not None:
                self.mtp.reset()
                self.reward = None
        elif op == "save":
            self.prefix = (self.offset, self.stage.snapshot(self.caches))
            if self.pipe2_state is not None:
                self.pipe2_prefix = self.pipe2_state[3]
            if self.mtp is not None:
                if self.offset % 32 or self.mtp.pending is None:
                    raise ValueError("MTP prefix snapshots require an unprojected 32-token boundary")
                self.mtp_prefix = self.mtp.snapshot()
        elif op == "restore":
            if self.prefix is None:
                raise RuntimeError("restore requested before saving a prefix")
            self.offset, state = self.prefix
            self.caches = self.stage.snapshot(state)
            if self.pipe2_state is not None:
                self.pipe2_state[3] = self.pipe2_prefix
            if self.mtp is not None:
                self.mtp.restore(self.mtp_prefix)
                self.reward = None
        elif op == "mtp_propose":
            if self.mtp_k == 0 or not 1 <= command["k"] <= self.mtp_k:
                raise ValueError("Qwen4 draft width exceeds the configured maximum")
            if self.mtp is not None:
                if self.reward != command["bonus"] or self.proposal is not None:
                    raise RuntimeError("Qwen4 MTP draft requested out of order")
                self.proposal = self.mtp.propose(self.reward, command["k"])
                hidden = self._raw(mtp_proposal_bytes(self.proposal))
        elif op == "mtp_commit":
            if self.fast_mtp:
                raise ValueError("fast Qwen4 verification expects a piggybacked commit")
            self._settle(command["retained"])
        elif op in ("forward", "mtp_verify"):
            ids = command["ids"]
            before = self.stage.ple_stats()
            tracer = self.net.tracer
            span = tracer.span("compute", step=step, op="qwen4_forward") if tracer else nullcontext()
            with span:
                features = {"positions": command["positions"]} if "positions" in command else {}
                if embeddings is not None:
                    features["embeddings"] = embeddings
                verify = op == "mtp_verify"
                if verify and self.fast_mtp:
                    features["native_batch"] = True
                hidden = self.stage.forward(
                    ids, hidden, self.caches, self.offset, project=command["project"],
                    verification=verify, capture_hidden=self.mtp is not None, **features,
                ) if self.mtp_k else self.stage.forward(
                    ids, hidden, self.caches, self.offset, project=command["project"], **features,
                )
            if self.mtp is not None:
                logits, target_hidden = hidden
                if verify:
                    if ids[0] != self.proposal:
                        raise RuntimeError("target inputs differ from the tail's proposal")
                    targets = self.stage.backend.greedy_tokens(logits[0])
                    retained = 1
                    for draft, target in zip(self.proposal[1:], targets):
                        if draft != target:
                            break
                        retained += 1
                    self.reward = targets[retained - 1]
                    self.verification_hidden = target_hidden
                    if self.audit is not None:
                        self.audit(step, logits)
                    if self.fast_mtp:
                        self.offset += len(ids[0])
                        settle_start = perf_counter()
                        self.record(dict(step=step, rank=self.net.rank, task="fast_verify",
                                         seconds=settle_start-start))
                        self._settle(retained)
                        self.record(dict(step=step, rank=self.net.rank, task="fast_ssr", retained=retained,
                                         seconds=perf_counter()-settle_start))
                        next_k = min(self.mtp_k, max(0, command["remaining"] - retained))
                        draft_start = perf_counter()
                        if next_k:
                            self.proposal = self.mtp.propose(self.reward, next_k)
                        self.record(dict(step=step, rank=self.net.rank, task="fast_draft",
                                         seconds=perf_counter()-draft_start))
                        return self._raw(fast_reply_bytes(retained, self.proposal or [self.reward]))
                    hidden = self._raw(_DECISION.pack(retained, self.reward))
                else:
                    self.reward = self.stage.backend.greedy_token(logits) if logits is not None else None
                    if logits is not None and self.audit is not None:
                        self.audit(step, logits)
                    self.mtp.prefill(ids[0], target_hidden, self.reward)
                    hidden = None if self.reward is None else self._raw(_TOKEN.pack(self.reward))
            after = self.stage.ple_stats()
            self.offset += len(ids[0])
            if before is not None:
                initial = asdict(before)
                self.record(dict(step=step, rank=self.net.rank, task="ple_mmap",
                                 **{key: value - initial[key] for key, value in asdict(after).items()}))
        elif op not in ("stop", "commit"):
            raise ValueError(f"unexpected Qwen4 operation {op!r}")
        self.record(dict(step=step, rank=self.net.rank, task=op, offset=self.offset,
                         mlx_peak_bytes=self.stage.backend.peak_allocator_bytes(),
                         seconds=perf_counter() - start))
        return hidden

    def _run(self, step, command, hidden, embeddings=None):
        op = command["op"]
        previous = command.get("previous_retained", 0)
        transfer = self.pipe2 and op in ("forward", "mtp_verify")
        ingress = transfer and self.net.rank == 0
        receiver = transfer and self.net.rank == 1
        metadata = {"retained": previous} if transfer and self.fast_mtp and previous else {}
        partial = None
        if receiver:
            hidden, partial = self.stage.pipe2_unpack(hidden, command["ids"], **metadata)
        if self.fast_mtp and previous and not self.stage.last:
            settle_start = perf_counter()
            self._settle(previous)
            self.record(dict(step=step, rank=self.net.rank, task="fast_ssr", retained=previous,
                             seconds=perf_counter()-settle_start))
        if self.transaction is not None and op != "mtp_commit":
            raise RuntimeError("Qwen4 verification must settle before further commands")
        if op == "mtp_verify":
            ids = command["ids"]
            if not self.mtp_k or len(ids) != 1 or not 2 <= len(ids[0]) <= self.mtp_k + 1:
                raise ValueError("invalid Qwen4 verification block")
            split = {"pipe2_state": self.pipe2_state} if ingress else {}
            self.transaction = self.stage.begin_verification(self.caches, len(ids[0]), **split)
        if receiver:
            self.stage.pipe2_tables.incoming = partial
        try:
            lookup_started = perf_counter()
            if ingress:
                partial = self.stage.pipe2_prepare(command["ids"], self.pipe2_state)
            result = self._apply(step, command, hidden, embeddings)
            if receiver:
                self.record(dict(step=step, rank=1, task="ple_pipe2_local",
                                 seconds=self.stage.pipe2_tables.receiver_lookup_seconds))
        except BaseException:
            if self.transaction is not None:
                self.transaction[0].abort()
                self.transaction = None
            raise
        finally:
            if receiver:
                self.stage.pipe2_tables.incoming = None
        if self.stage.last:
            if command["op"] in ("mtp_propose", "mtp_verify"):
                kind = MsgType.PP_LOGITS
                if command["op"] == "mtp_propose" or self.fast_mtp:
                    kind = MsgType.TREE_PROPOSAL
                    payload = result.shape[0]
                    self.record(dict(step=step, rank=self.net.rank, task="mtp_proposal_ready",
                                     epoch_ns=time_ns(), payload_bytes=payload))
                self._send(result, step, kind, QuantMode.RAW)
            elif self.mtp is not None and result is not None:
                self._send(result, step, MsgType.PP_LOGITS, QuantMode.RAW)
            elif result is None:
                self._send(self._encode(self.offset), step, MsgType.PP_LOGITS, QuantMode.RAW)
            else:
                logits = self.net.backend.cast(result, "float32")
                self._send(logits, step, MsgType.PP_LOGITS, QuantMode.FP32)
        else:
            self._send(self._encode_control(command), step, MsgType.DATA, QuantMode.RAW)
            if command["op"] in ("forward", "mtp_verify"):
                if ingress:
                    started = perf_counter()
                    self.stage.backend.eval(partial)
                    result = self.stage.pipe2_pack(result, command["ids"], partial, **metadata)
                    self.record(dict(step=step, rank=0, task="ple_pipe2_piggyback",
                                     payload_bytes=(result.size - partial.shape[0] * partial.shape[1]
                                                    * self.stage.hidden_width) * 2,
                                     seconds_waiting_after_layer=perf_counter() - started,
                                     seconds_including_layer=perf_counter() - lookup_started))
                self._send(result, step, MsgType.PP_ACTIVATION, QuantMode.BF16)

    def submit(self, step, command, *, embeddings=None):
        if self.net.rank != 0:
            raise ValueError("only rank zero submits pipeline work")
        if self.pending_retained is not None:
            command = dict(command, previous_retained=self.pending_retained)
            self.pending_retained = None
        self._run(step, command, None, embeddings)
        op = command["op"]
        return step, op == "forward" and command["project"], self.offset

    def collect(self, ticket):
        step, project, offset = ticket
        result = self._recv(self.previous, step, MsgType.PP_LOGITS)
        if project:
            return _TOKEN.unpack(self.net.backend.to_bytes(result, "uint8"))[0] if self.mtp_k else result
        if self._decode(result) != offset:
            raise RuntimeError("Qwen4 stage prefix offsets diverged")
        return None

    def execute(self, step, command, **features):
        return self.collect(self.submit(step, command, **features))

    def propose(self, step, bonus, k):
        self.submit(step, dict(op="mtp_propose", bonus=bonus, k=k))
        wire = self._wire(step, MsgType.TREE_PROPOSAL)
        self.record(dict(step=step, rank=0, task="mtp_proposal_received",
                         epoch_ns=time_ns(), payload_bytes=len(wire)))
        return mtp_proposal_ids(wire, k)

    def verify(self, step, proposal):
        self.submit(step, dict(op="mtp_verify", ids=[proposal], project=True))
        retained, reward = _DECISION.unpack(self._wire(step))
        if not 1 <= retained <= len(proposal):
            raise ValueError("invalid Qwen4 acceptance count from tail")
        return retained, reward

    def verify_fast(self, step, proposal, remaining):
        if not self.fast_mtp or not 1 <= len(proposal) - 1 <= remaining:
            raise ValueError("invalid fast Qwen4 verification request")
        self.submit(step, dict(op="mtp_verify", ids=[proposal], project=True, remaining=remaining))
        wire = self._wire(step, MsgType.TREE_PROPOSAL)
        retained, next_proposal = fast_reply_ids(wire, len(proposal), remaining, self.mtp_k)
        self.pending_retained = retained
        return retained, next_proposal

    def serve(self, complete=lambda op, offset: None):
        if self.net.rank == 0:
            raise ValueError("rank zero submits work through execute")
        step = 0
        while True:
            wire = self._wire(step, MsgType.DATA)
            command = self._decode_control(wire)
            hidden = None
            if command["op"] in ("forward", "mtp_verify"):
                hidden = self._recv(self.previous, step, MsgType.PP_ACTIVATION)
            self._run(step, command, hidden)
            complete(command["op"], self.offset)
            if command["op"] == "stop":
                return
            step += 1
