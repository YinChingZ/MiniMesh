"""One resident MLX rank. SSH stdio owns its entire lifetime."""
import fcntl
import gc
import json
import os
import queue
import shutil
import socket
import sys
import threading
import time
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from struct import Struct

from minimesh.bench import tp_ring
from minimesh.bench.workloads import (_draft_for, _joint_tail, _pipeline, _ring_fence,
                                      prepare_workload)
from minimesh.core.backend import get_backend
from minimesh.core.memory_governor import NodeProfile, probe_local_memory
from minimesh.core.protocol import MsgType, QuantMode
from minimesh.engine.distributed import JointChainChannel
from minimesh.runtime._release import package_fingerprint
from minimesh.studio.presets import CONTEXT
from minimesh.transport.tcp_async import TCPTransport

U32 = Struct("<I")
LOCK = Path(f"/tmp/minimesh-studio-rank-{os.getuid()}.lock")


def emit(kind, **data):
    print(json.dumps(dict(type=kind, **data), separators=(",", ":")), flush=True)


def read_commands(inbox):
    # Even a worker blocked inside native code must release its Metal allocations
    # when its controller dies. Normal shutdown uses an explicit release command.
    try:
        for line in os.fdopen(os.dup(0)):
            inbox.put(json.loads(line))
    finally:
        os._exit(1)


def pp_token(net, value, step, timeout):
    """Pass the token (or stop marker) from ingress to the other PP stages."""
    if net.rank:
        raw = net.recv(net.rank-1, step, msg_type=MsgType.DATA).result(timeout)
        value = U32.unpack(net.backend.to_bytes(raw, "uint8"))[0]
    if net.rank + 1 < net.world_size:
        raw = net.backend.from_bytes(U32.pack(value), (4,), "uint8")
        net.send(raw, net.rank+1, step, QuantMode.RAW, msg_type=MsgType.DATA).result(timeout)
    return value


def direct_tail(net, pipe, channel, opts, prompt_size, first, commit, ended, draft):
    """Decode with target logits and feed the same committed inputs to the resident draft."""
    step = 1000
    if net.rank:
        while channel.serve(pipe, step, 0):
            step += 1
        return
    base, keep = prompt_size, 0
    for _ in range(1, opts.decode_tokens):
        if ended:
            break
        for sent in channel.dispatch(step, base, keep, [first]):
            sent.result(opts.timeout)
        draft.forward([first], capture=False)
        first, = channel.predictions(step, 1)
        ended = commit([first], 0, 0)
        base += 1
        keep = 1
        step += 1
    for sent in channel.dispatch(step, base, keep, []):
        sent.result(opts.timeout)


class Resident:
    def __init__(self, net, cfg, prep, stack):
        self.net, self.prep = net, prep
        self.paired = prep.case == "qwen35_tp_ring"
        if self.paired:
            self.pipe = tp_ring.PairPipeline(net, prep, cfg) if net.rank else None
            if self.pipe:
                stack.callback(self.pipe.link.close)
        else:
            self.pipe = _pipeline(net, prep)
        self.draft = _draft_for(net, prep, ()) if prep.draft_loader else None

    @property
    def cache(self):
        return self.draft.stage.cache if self.draft else self.pipe.cache

    def offset(self):
        cache = self.cache
        if (cache.failed or cache.history or (self.draft and self.draft.inputs) or
                any(state.offset != cache.seq_len for _, state, linear in cache.blocks if not linear)):
            raise RuntimeError("uncommitted or inconsistent resident cache")
        return cache.seq_len

    def reset(self):
        self.cache.reset()
        if self.draft:
            self.draft.inputs.clear()
            self.draft.predictions.clear()
            self.draft.confidences.clear()

    def request(self, req):
        net, pipe, draft = self.net, self.pipe, self.draft
        prompt = req["prompt"]
        offset = req["offset"]
        if offset == 0:
            self.reset()
        if offset != self.offset() or not prompt:
            raise ValueError("prefill must extend the verified resident offset")
        prompt_size = offset + len(prompt)
        if prompt_size + req["limit"] > CONTEXT:
            raise ValueError("request exceeds admitted context")
        k = req["k"]
        policy = self.prep.options.confidence if k == "adaptive" else None
        opts = replace(self.prep.options, draft_depth=5 if policy else k, confidence=policy,
                       decode_tokens=req["limit"], prompt_token_ids=tuple(prompt), prompt_length=len(prompt))
        if pipe and self.paired:
            pipe.warm_during_decode = req["phase"] == "decode_only"
            pipe.warm_enabled = False
        if draft:
            draft.policy = policy
        _ring_fence(net, opts.timeout)
        start = previous = time.monotonic()
        stop_ids = set(req["stop_ids"])
        ended = False
        previous_prediction = None
        consumed_ids = []

        def commit(ids, depth, accepted=0):
            nonlocal previous, ended, previous_prediction
            if previous_prediction is not None:
                consumed_ids.extend([previous_prediction, *ids[:-1]])
            previous_prediction = ids[-1]
            now = time.monotonic()
            visible = []
            for i, token in enumerate(ids):
                if token in stop_ids:
                    ended = True
                    break
                source = "target_direct"
                if i < accepted:
                    source = "draft_accepted"
                elif depth and len(ids) == depth + 1:
                    source = "target_bonus"
                visible.append([token, source])
                if token in req["tool_end_ids"]:
                    ended = True
                    break
            emit("round", tokens=visible, draft_k=depth, accepted_count=accepted,
                 round_ms=(now-previous)*1000, elapsed_ms=(now-start)*1000, stopped=ended)
            previous = now
            return ended

        if self.paired:
            first = tp_ring._prefill(net, pipe, draft, opts, prompt)
        else:
            if draft:
                draft.prefill(prompt, opts.microbatch_size)
            logits = pipe.forward(prompt, step_id=100, microbatch_size=opts.microbatch_size,
                                  wire_mode=QuantMode.BF16, last_logits_only=True,
                                  tail_output=opts.ring_joint) if pipe else None
            first = None
            if opts.ring_joint:
                if net.rank == net.world_size-1:
                    net.send(net.backend.greedy_token_bytes(logits[-1:]), 0, 101, QuantMode.RAW,
                             msg_type=MsgType.PP_LOGITS).result(opts.timeout)
                elif net.rank == 0:
                    raw = net.recv(net.world_size-1, 101, msg_type=MsgType.PP_LOGITS).result(opts.timeout)
                    first = U32.unpack(net.backend.to_bytes(raw, "uint8"))[0]
            elif net.rank == 0:
                first = net.backend.greedy_tokens(logits[-1:])[0]
        if net.rank == 0:
            commit([first], 0)
        if self.prep.draft_loader:
            channel = tp_ring.PairChannel(net, opts.timeout, capture=True) if self.paired else None
            if k == 0:
                channel = channel or JointChainChannel(net, opts.timeout, ring=True)
                direct_tail(net, pipe, channel, opts, prompt_size, first, commit, ended, draft)
            else:
                stats = dict(rounds=[], accepted_tokens=0, drafted_tokens=0, prefetch_hits=0,
                             prefetch_misses=0, prefetch_ready_hits=0)
                _joint_tail(net, pipe, replace(opts, decode_tokens=1) if ended else opts, prompt,
                            [first], stats, [], draft, channel, on_commit=commit,
                            stop_ids=stop_ids.union(req["tool_end_ids"]), prefix_offset=offset)
        else:
            for i in range(1, opts.decode_tokens):
                token = pp_token(net, 0xffffffff if ended else first, 2000+i, opts.timeout)
                if token == 0xffffffff:
                    break
                first = pipe.forward([token], step_id=150+i, wire_mode=QuantMode.BF16, greedy_only=True)
                if net.rank == 0:
                    commit([first], 0)
        _ring_fence(net, opts.timeout)
        reply = dict(offset=self.offset())
        if net.rank == 0:
            reply["consumed_ids"] = consumed_ids
        return reply


def guard_disk():
    # Run independently of GPU prefill, decode and controller I/O.
    while True:
        if shutil.disk_usage(os.environ.get("MINIMESH_DISK_CHECK_PATH", Path.home())).free < 10 * 1024**3 + 256 * 1024**2:
            os._exit(75)
        time.sleep(1)


def serve(inbox, cfg, prompt=None):
    if cfg["alias"] == "mini06":
        threading.Thread(target=guard_disk, name="disk-floor", daemon=True).start()
    if cfg["case"] == "qwen4_pp":
        from .qwen4_rank import serve as serve_qwen4
        return serve_qwen4(cfg, inbox, emit, prompt)
    rank, host = cfg["rank"], cfg["host"]
    if cfg["digest"] != package_fingerprint():
        raise RuntimeError("rank source differs from coordinator")
    with ExitStack() as stack:
        listener = stack.enter_context(socket.create_server((host, 0)))
        emit("listening", host=host, port=listener.getsockname()[1], pid=os.getpid(),
             memory=probe_local_memory().as_dict())
        conn = inbox.get()
        if conn["type"] == "stop":
            return
        net = TCPTransport(rank, conn["endpoints"], backend=get_backend("mlx"), listener=listener,
                           source_host=host, one_mss_peers=cfg["one_mss_peers"],
                           dial_order=cfg["dial_order"], connect_timeout=90)
        stack.callback(net.close)
        profiles = [NodeProfile.from_dict(p) for p in conn["profiles"]]
        prep = prepare_workload(net, cfg["config"], cfg["case"], profiles)
        emit("admission", signature=prep.signature)
        if inbox.get()["type"] != "load":
            return
        resident = Resident(net, cfg["config"], prep, stack)
        pair = resident.pipe.link.sock.getsockname() if resident.paired and resident.pipe else None
        emit("ready", pair=pair)
        while True:
            msg = inbox.get()
            if msg["type"] == "stop":
                break
            if msg["type"] == "reset":
                resident.reset()
                emit("reset", offset=resident.offset())
            elif msg["type"] == "generate":
                emit("done", **resident.request(msg))
            else:
                raise ValueError("unknown resident command")
        del resident, prep
    gc.collect()
    emit("released", metal_bytes=net.backend.release_allocator())


def main():
    inbox = queue.SimpleQueue()
    prompt = None
    if "--probe" not in sys.argv:
        threading.Thread(target=read_commands, args=(inbox,), daemon=True).start()
        if "--prepare-qwen4" in sys.argv and int(sys.argv[2]) == 0:
            from .qwen4_prompt import Qwen4Prompt
            prompt = Qwen4Prompt(Path(sys.argv[3]) / "rank_0")
        cfg = inbox.get()
        if cfg["type"] == "stop":
            return
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if "--probe" in sys.argv:
            probe = json.loads(sys.argv[-1])
            if pid := probe.get("pid"):
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    pass
                else:
                    raise RuntimeError(f"previous rank PID {pid} still exists")
            for host, port in probe["ports"]:
                with socket.create_server((host, port)):
                    pass
            print(json.dumps({"free": shutil.disk_usage(os.environ.get("MINIMESH_DISK_CHECK_PATH", Path.home())).free}))
            return
        serve(inbox, cfg, prompt)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        emit("error", error=f"{type(exc).__name__}: {exc}")
        raise
