"""Resident Qwen4 worker using the same stdio lifetime and lock as v1 ranks."""

from contextlib import ExitStack
from copy import copy
import gc
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
from threading import Event, Lock, Thread
from time import monotonic, perf_counter

from minimesh.core.backend import MLXBackend, Qwen4Stage
from minimesh.core.protocol import MsgType, QuantMode
from minimesh.engine.qwen4_pipeline import Qwen4Pipeline, ring_transport
from minimesh.runtime._release import package_fingerprint
from .presets import MIN_HEADROOM
from .qwen4_prompt import Qwen4Prompt


def vm_sample():
    raw = subprocess.check_output(["/usr/bin/vm_stat"], text=True, timeout=2)
    page = int(re.search(r"page size of (\d+)", raw)[1])
    return {key: page * int(re.search(rf"^{label}:\s+(\d+)", raw, re.M)[1])
            for key, label in (("wired_bytes", "Pages wired down"), ("swap_in", "Swapins"),
                               ("swap_out", "Swapouts"))}


class WiredGuard:
    limit = 12000 * 2**20

    def __init__(self):
        self.baseline = vm_sample()
        self.peak = self.baseline["wired_bytes"]
        self.stop = Event()
        self.lock = Lock()
        self.sample()
        self.thread = Thread(target=self.watch, daemon=True)
        self.thread.start()

    def sample(self):
        current = vm_sample()
        with self.lock:
            self.peak = peak = max(self.peak, current["wired_bytes"])
        swap = {key: current[key] - self.baseline[key] for key in ("swap_in", "swap_out")}
        if peak >= self.limit or any(swap.values()):
            raise RuntimeError(f"Wired or swap limit breached: {peak} bytes, {swap}")
        return dict(peak_wired_bytes=peak, **swap)

    def watch(self):
        try:
            while not self.stop.wait(0.2):
                self.sample()
        except Exception as exc:
            print(f"Qwen4 memory guard: {exc}", file=sys.stderr, flush=True)
            os._exit(75)

    def close(self):
        self.stop.set()
        self.thread.join(timeout=3)


class StudioPipeline(Qwen4Pipeline):
    """Select the wire protocol at a synchronized turn boundary on every rank."""

    def __init__(self, stage, net, k):
        super().__init__(stage, net, lambda _: None, mtp_k=k)
        self.text_k, self.drafter = k, self.mtp
        self.vision_stage = None
        self.vision_result = None

    def _vision(self, step, request, pixels):
        # Use the reverse ring edge. The tail already owns the exact embedding
        # weights for drafting and has room for the stock vision tower.
        if self.net.rank == 0:
            self.net.send(self.stage.backend.array(pixels, "float32"), self.previous, step,
                          QuantMode.FP32, msg_type=MsgType.PP_ACTIVATION).result(self.timeout)
            embeddings = self._recv(self.previous, step, MsgType.PP_ACTIVATION)
            positions, delta = self._decode(self._recv(self.previous, step, MsgType.BROADCAST))
            self.vision_result = embeddings, positions, delta
        elif self.stage.last:
            if self.vision_stage is None:
                stage = copy(self.stage)
                stage.rank = 0
                stage.core = self.drafter.target
                stage.directory = stage.directory.parent / ".runtime" / "studio_vision"
                self.vision_stage = stage
            pixels = self._recv(self.next, step, MsgType.PP_ACTIVATION)
            embeddings, positions, delta = self.vision_stage.vision_inputs(
                [request["ids"]], pixels, request["grid"])
            self._send(embeddings, step, MsgType.PP_ACTIVATION, QuantMode.BF16)
            self._send(self._encode([positions, delta]), step, MsgType.BROADCAST, QuantMode.RAW)

    def _run(self, step, command, hidden, embeddings=None):
        # Forward control before rank zero waits for the tail. Use a separate
        # step to leave the regular forward/commit offset protocol unchanged.
        if command["op"] == "vision":
            if not self.stage.last:
                self._send(self._encode_control(command), step, MsgType.DATA, QuantMode.RAW)
            self._vision(step, command, embeddings)
            return
        super()._run(step, command, hidden, embeddings)

    def vision_inputs(self, step, ids, pixels, grid):
        self.submit(step, dict(op="vision", ids=ids, grid=grid.tolist()), embeddings=pixels)
        result, self.vision_result = self.vision_result, None
        return result

    def _apply(self, step, command, hidden, embeddings=None):
        if command["op"] in ("clear", "reset"):
            # The native MTP head constructs a 1D arange from _next_position.
            # MRoPE needs three axes and a nonzero delta throughout image history.
            self.mtp_k = 0 if command.get("vision") else self.text_k
            self.fast_mtp = bool(self.mtp_k)
            self.mtp = self.drafter if self.mtp_k else None
            self.proposal = self.verification_hidden = self.reward = None
            self.prefix = self.pipe2_prefix = self.mtp_prefix = None
            if self.drafter and not self.mtp:
                self.drafter.reset()
        elif command["op"] == "restore":
            # An early EOS can leave an unused next proposal on the tail.
            self.proposal = self.verification_hidden = None
        return super()._apply(step, command, hidden, embeddings)


class Resident:
    def __init__(self, pipe, prompt, emit, context):
        self.context = context
        self.pipe, self.prompt, self.emit = pipe, prompt, emit
        self.step = 0
        self.previous = []
        from mlx_lm.tokenizer_utils import NaiveStreamingDetokenizer

        self.decoder = NaiveStreamingDetokenizer(prompt.tokenizer)

    def execute(self, op, **fields):
        embeddings = fields.pop("embeddings", None)
        result = self.pipe.execute(self.step, dict(op=op, **fields), embeddings=embeddings)
        self.step += 1
        return result

    def prepare(self, msg):
        try:
            return self.prompt.prepare(msg["messages"], msg["effort"], msg.get("tools"))
        except (TypeError, ValueError, IndexError) as exc:
            self.emit("invalid_chat", error=str(exc))
            return None

    def forward(self, ids, *, project, positions=None, embeddings=None):
        position_kw = {"positions": positions} if positions is not None else {}
        return self.execute("forward", ids=[ids], project=project, embeddings=embeddings, **position_kw)

    def prefill(self, ids, start, end):
        pending = None
        for i in range(start, end, 32):
            ticket = self.pipe.submit(self.step, dict(op="forward", ids=[ids[i:i+32]], project=False))
            self.step += 1
            if pending is not None:
                self.pipe.collect(pending)
            pending = ticket
        self.pipe.collect(pending)

    def generate(self, msg, guard):
        begin = monotonic()
        prepared = self.prepare(msg)
        if prepared is None:
            return
        ids, pixels, grid = prepared
        available = self.context - len(ids)
        if available < MIN_HEADROOM:
            self.emit("invalid_chat", error=f"{len(ids)} input tokens leave fewer than {MIN_HEADROOM} context tokens")
            return
        limit = min(msg["limit"], available)
        old, self.previous = self.previous, []
        vision = pixels is not None
        offset = len(old) if not vision and old and len(ids) > len(old) and ids[:len(old)] == old else 0
        if offset and self.pipe.text_k:
            self.execute("restore")
        elif not offset:
            self.execute("clear", vision=vision)
        k = self.pipe.mtp_k
        self.emit("prepared", input_tokens=len(ids), cached_tokens=offset, effective_max_tokens=limit, active_k=k)
        positions, embeddings, delta, vision_ms = None, None, None, None
        if vision:
            started = perf_counter()
            if self.pipe.text_k:
                embeddings, positions, delta = self.pipe.vision_inputs(self.step, ids, pixels, grid)
                self.step += 1
            else:
                embeddings, positions, delta = self.pipe.stage.vision_inputs([ids], pixels, grid)
            vision_ms = (perf_counter() - started) * 1000
        # Snapshot unprojected target + PLE + MTP state, never a generated
        # suffix. Keep a non-empty final chunk for the first bonus token.
        boundary = (len(ids) - 1) // 32 * 32 if k else 0
        if boundary:
            if offset < boundary:
                self.prefill(ids, offset, boundary)
                self.execute("save")
            self.previous = ids[:boundary]
            offset = boundary
        for i in range(offset, len(ids), 512):
            end = min(i + 512, len(ids))
            logits = self.forward(ids[i:end], project=end == len(ids),
                                  positions=None if positions is None else [[axis[0][i:end]] for axis in positions],
                                  embeddings=None if embeddings is None else embeddings[:, i:end, :])
        del embeddings, pixels
        self.decoder.reset()
        stop = set(self.prompt.eos)
        if msg["tool_stop"]:
            stop.add(self.prompt.tool_end)
        backend = self.pipe.stage.backend
        audit_dir = os.getenv("MINIMESH_QWEN4_AUDIT_DIR") if positions is not None else None
        audit = []
        consumed = []
        reason = "length"
        thinking = msg["effort"] != "off"
        reasoning_count = content_count = 0
        first_step = begin
        token = logits if k else backend.greedy_token(logits)
        batch = [token]
        proposal = None
        accepted = proposed = retained_total = 0
        while batch:
            started = monotonic()
            if audit_dir:
                audit.append(logits)
            for index, token in enumerate(batch):
                consumed.append(token)
                if token in self.prompt.eos:
                    break
                if thinking and token == self.prompt.think_end:
                    thinking = False
                elif thinking:
                    reasoning_count += 1
                else:
                    content_count += 1
                self.decoder.add_token(token)
                self.emit("round", text=self.decoder.last_segment, token_id=token,
                          elapsed_ms=(started - begin) * 1000, round_ms=(started - first_step) * 1000,
                          width=len(batch), draft_step=index + 1,
                          source="draft_accepted" if index < len(batch) - 1 or retained_total >= len(consumed)
                          else "target", acceptance_rate=accepted/proposed if proposed else None)
                if token in stop:
                    break
            first_step = started
            if token in stop:
                reason = "stop"
                break
            remaining = limit - len(consumed)
            if not remaining:
                break
            if k:
                if proposal is None:
                    proposal = self.pipe.propose(self.step, token, min(k, remaining))
                    self.step += 1
                retained, following = self.pipe.verify_fast(self.step, proposal, remaining)
                self.step += 1
                retained_total += retained
                proposed += len(proposal) - 1
                accepted += retained - 1
                batch = [*proposal[1:retained], following[0]][:remaining]
                proposal = following
            else:
                pos = None if delta is None else [[[self.pipe.offset + delta]]] * 3
                logits = self.forward([token], project=True, positions=pos)
                batch = [backend.greedy_token(logits)]
        # The final bonus may still be outside KV. Settle the last SSR on
        # this forward or on commit. Ignore drafts beyond an in-block stop.
        if retained_total < len(consumed):
            pos = None if delta is None else [[[self.pipe.offset + delta]]] * 3
            self.forward(consumed[-1:], project=False, positions=pos)
        self.execute("commit")
        if not vision and not k:
            self.previous = ids + consumed
        self.decoder.finalize()
        logit_file = None
        if audit:
            logit_file = f"studio-logits-{msg['request']}.safetensors"
            backend.save_decode_logits(Path(audit_dir) / logit_file, audit[0], audit[-1], audit)
        self.emit("done", offset=self.pipe.offset, tail=self.decoder.last_segment,
                  prompt_tokens=len(ids), completion_tokens=len(consumed), finish_reason=reason,
                  reasoning_tokens=reasoning_count, content_tokens=content_count, vision_ms=vision_ms,
                  memory=guard.sample(), logit_file=logit_file, rope_delta=delta,
                  discarded=max(0, retained_total - len(consumed)))


def serve(cfg, inbox, emit, prompt=None):
    rank, fleet, plane = cfg["rank"], cfg["fleet"], cfg["plane"]
    if cfg["digest"] != package_fingerprint():
        raise RuntimeError("rank source differs from coordinator")
    backend = MLXBackend()
    guard = WiredGuard()
    try:
        with ExitStack() as stack:
            listener = stack.enter_context(socket.create_server(("0.0.0.0", 0)))
            emit("listening", pid=os.getpid(), host="0.0.0.0", port=listener.getsockname()[1])
            connect = inbox.get()
            if connect["type"] != "connect":
                return
            net = stack.enter_context(ring_transport(rank, fleet, None, backend, plane,
                                                     ports=connect["ports"], listener=listener))
            directory = Path(cfg["model_dir"]) / f"rank_{rank}"
            if cfg["mtp_k"]:
                Qwen4Stage.configure_resident_runtime(backend, rank)
            started = monotonic()
            stage = Qwen4Stage(directory)
            loaded = monotonic()
            if cfg["mtp_k"] and not stage.pipe2:
                raise RuntimeError("unified preset requires resident Pipe2 shards")
            pipe = StudioPipeline(stage, net, cfg["mtp_k"])
            if rank == 0:
                resident = Resident(pipe, prompt or Qwen4Prompt(directory), emit, cfg["context"])
            emit("ready", pair=None, load=loaded-started, init=monotonic()-loaded)
            if rank:
                def complete(op, offset):
                    if op == "commit":
                        emit("done", offset=offset, memory=guard.sample())
                    elif op == "reset":
                        emit("reset", offset=offset)
                pipe.serve(complete)
            else:
                while True:
                    msg = inbox.get()
                    kind = msg["type"]
                    if kind == "stop":
                        resident.execute("stop")
                        break
                    if kind == "generate":
                        resident.generate(msg, guard)
                    elif kind == "count":
                        prepared = resident.prepare(msg)
                        if prepared is not None:
                            emit("count", tokens=len(prepared[0]))
                    elif kind == "reset":
                        resident.previous = []
                        resident.execute("reset")
                        emit("reset", offset=pipe.offset)
                    else:
                        raise ValueError("unknown Qwen4 resident command")
                del resident
            del pipe, stage
        gc.collect()
        emit("released", metal_bytes=backend.release_allocator(), memory=guard.sample())
    finally:
        guard.close()
