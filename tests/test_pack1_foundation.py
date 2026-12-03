"""CPU reference checks and end-to-end, spawned-rank tests of the actual wire."""

import json
import math
import multiprocessing as mp
import os
import socket
import struct
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np
import pytest

from minimesh.core.backend import get_backend
from minimesh.core.protocol import ErrorFeedback, Frame, MsgType, QuantMode, decode_tensor, encode_tensor
from minimesh.profiler.tracer import EVENTS, Tracer, export_trace
from minimesh.transport.local_sim import GIGE_1G, TB4_BRIDGE, LocalSimTransport, local_listeners
from minimesh.transport.tcp_async import TCPTransport

MODES = (QuantMode.FP16, QuantMode.INT8, QuantMode.INT4)
TRACE_PATH = Path(__file__).resolve().parents[1] / "traces" / "sim_pack1.json"
WAIT = 30
BENCH_SHAPE = (64, 1024)
WARMUPS, SAMPLES = 2, 11


def _wire_reference(value, mode, group_size=32):
    """Independent NumPy reference working directly on unpadded channel slices."""
    value = np.asarray(value)
    if mode == QuantMode.FP16:
        return value.astype(np.float16).astype(value.dtype)
    if not value.size:
        return value.copy()
    width = value.shape[-1] if value.ndim else 1
    rows = value.astype(np.float32).reshape(-1, width)
    out = np.empty_like(rows)
    block, limit = (width, 127) if mode == QuantMode.INT8 else (group_size, 7)
    for start in range(0, width, block):
        cols = slice(start, start + block)
        values = rows[:, cols]
        scales = np.max(np.abs(values), axis=1, keepdims=True) / limit
        scales[scales == 0] = 1
        out[:, cols] = np.clip(np.rint(values / scales), -limit, limit) * scales
    return out.reshape(value.shape).astype(value.dtype)


def _exact(actual, expected):
    actual = np.asarray(actual)
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    np.testing.assert_array_equal(actual, expected)


def _one_hop_bound(value, mode):
    if mode == QuantMode.FP16:
        return 1e-5
    peak = float(np.max(np.abs(value)))
    levels = 127 if mode == QuantMode.INT8 else 7
    return peak / (2 * levels) + peak * np.finfo(value.dtype).eps + 1e-7


def _activation(src, dst, *, fixed=False):
    rng = np.random.default_rng(31_337 + 101 * src + dst)
    width = 67 if fixed else 65 + (src + dst) % 5
    rows = np.clip(rng.standard_normal((4, width)), -3, 3)
    return (rows * np.array([0.125, 0.5, 1.0, 2.0])[:, None]).astype(np.float16)


def test_numpy_backend(monkeypatch):
    monkeypatch.setenv("MINIMESH_BACKEND", "numpy")
    backend = get_backend()
    assert backend.name == "numpy"
    a = backend.array(np.arange(12).reshape(3, 4), "float32")
    b = backend.add(a, a)
    _exact(backend.matmul(a, b.T), np.matmul(a, 2 * a.T))
    _exact(backend.subtract(b, a), a)
    _exact(backend.zeros((2, 0)), np.zeros((2, 0), dtype=np.float32))
    transposed = backend.cast(a.T, "float16")
    data = backend.to_bytes(transposed, "float16")
    assert data == transposed.astype("<f2").tobytes()
    restored = backend.from_bytes(data, transposed.shape, "float16")
    _exact(restored, transposed)
    restored[0, 0] = 99
    monkeypatch.setenv("MINIMESH_BACKEND", "typo")
    with pytest.raises(ValueError, match="unknown MiniMesh backend"):
        get_backend()


def test_mlx_import_is_lazy():
    code = """
import builtins
original = builtins.__import__
attempts = []
def without_mlx(name, *args, **kwargs):
    if name.startswith("mlx"):
        attempts.append(name)
        raise ModuleNotFoundError(name)
    return original(name, *args, **kwargs)
builtins.__import__ = without_mlx
from minimesh.transport.local_sim import LocalSimTransport
from minimesh.core.backend import get_backend
assert get_backend().name == "numpy" and not attempts
try:
    get_backend("mlx")
except RuntimeError as error:
    assert "mlx.core" in str(error) and attempts
else:
    raise AssertionError("missing MLX must be reported when selected")
"""
    subprocess.run([sys.executable, "-c", code], check=True,
                   env={**os.environ, "MINIMESH_BACKEND": "numpy"})


@pytest.mark.parametrize("mode", MODES)
def test_codec_shapes_dtypes_and_precision(mode):
    rng = np.random.default_rng(87)
    rows = rng.normal(size=(2, 3, 17)).astype(np.float32)
    rows[0] *= 0.001
    rows[1, 0] = 0
    for array in (rows[..., ::2], rows.astype(np.float16), np.float32(-2.3),
                  np.ones((1, 1), dtype=np.float16), np.zeros((2, 0), dtype=np.float32),
                  np.empty((0, 3, 9), dtype=np.float16)):
        frame = encode_tensor(array, rank_src=3, step_id=2**48 + 1, mode=mode, group_size=5)
        wire = frame.to_bytes()
        read = Frame.from_bytes(wire)
        assert frame == read and len(wire) == frame.header.wire_size
        _exact(decode_tensor(read), _wire_reference(array, mode, 5))


def test_binary_layout_and_rejected_frames():
    value = np.array([[-7, -1, 0, 1, 7]], np.float16)
    frame = encode_tensor(value, rank_src=2, step_id=11, mode=QuantMode.INT4, group_size=5)
    payload = b"\x00\x05" + struct.pack("<f", 1) + bytes([0xF9, 0x10, 0x07])
    header = struct.pack("!4sBBBBBQI2I", b"MM01", 1, 2, 1, 3, 2, 11, len(payload), 1, 5)
    wire = header + payload
    assert frame.to_bytes() == wire
    int8 = encode_tensor(np.array([[-127, 0, 127], [0, 0, 0]], np.float32),
                         rank_src=1, step_id=0, mode=QuantMode.INT8)
    assert int8.payload == struct.pack("<2f6b", 1, 1, -127, 0, 127, 0, 0, 0)
    for invalid in (b"", wire[:18], b"BAD!" + wire[4:], wire[:-1], wire + b"x",
                    wire[:7] + b"\xff" + wire[8:], header + b"\x00\x00" + payload[2:],
                    header + b"\x00\x01" + payload[2:]):
        with pytest.raises(ValueError):
            Frame.from_bytes(invalid)
    with pytest.raises(ValueError, match="finite"):
        encode_tensor(np.array([np.inf], np.float32), rank_src=0, step_id=0, mode=QuantMode.INT8)
    with pytest.raises(ValueError, match="group size"):
        encode_tensor(value, rank_src=0, step_id=0, mode=QuantMode.INT4, group_size=0)


def test_native_wire_endianness_and_finite_extreme_scales():
    backend = get_backend("numpy")
    value = np.array([0.5, -1.25], dtype=">f4")
    frame = encode_tensor(value, rank_src=0, step_id=0, backend=backend)
    assert frame.payload == struct.pack("<2e", *value)
    _exact(decode_tensor(frame, backend=backend), value.astype(np.float32))
    tiny = np.finfo(np.float32).smallest_subnormal
    peak = np.finfo(np.float32).max
    extremes = np.array([[30 * tiny, 9 * tiny], [peak, -peak]], np.float32)
    for mode in (QuantMode.INT8, QuantMode.INT4):
        frame = encode_tensor(extremes, rank_src=0, step_id=0, mode=mode, backend=backend)
        actual = decode_tensor(frame, backend=backend)
        np.testing.assert_allclose(actual[0], extremes[0], rtol=0, atol=2 * tiny)
        np.testing.assert_allclose(actual[1], extremes[1], rtol=2e-7, atol=0)


@pytest.mark.parametrize("mode", (QuantMode.INT8, QuantMode.INT4))
def test_error_feedback_tracks_cumulative_unsent_error_per_stream(mode):
    feedback = ErrorFeedback()
    a = np.array([[1, 0.237, -0.007, 0.003]], np.float32)
    plain = _wire_reference(a, mode)
    total = np.zeros_like(a)
    for step in range(40):
        frame = encode_tensor(a, rank_src=0, step_id=step, mode=mode, feedback=feedback, stream="a")
        total += np.asarray(decode_tensor(frame))
    error = np.max(np.abs(total - 40 * a))
    assert error <= _one_hop_bound(a, mode)
    assert error < np.max(np.abs(40 * (plain - a))) / 8
    for stream, values in (("other", a), ("a", a[:, :2])):
        frame = encode_tensor(values, rank_src=0, step_id=41, mode=mode, feedback=feedback, stream=stream)
        _exact(decode_tensor(frame), _wire_reference(values, mode))
    feedback.clear()
    _exact(decode_tensor(encode_tensor(a, rank_src=0, step_id=42, mode=mode, feedback=feedback,
                                       stream="a")), plain)


def _alignment_probe(net, tracer):
    # A root-clock interval that must contain every peer's aligned compute marker.
    rank = net.rank
    with tracer.span("bubble_wait", op="alignment_window"):
        net.broadcast(np.ones(1, np.float16) if rank == 0 else None, 0, 90).result(WAIT)
        with tracer.span("compute", op="alignment_probe"):
            cache = net.backend.array(_activation(rank, 0))
        with tracer.span("kv_prune", keep_tokens=2):
            cache = cache[-2:]
            net.backend.eval(cache)
        if rank == 0:
            for peer in range(1, net.world_size):
                net.recv(peer, 90).result(WAIT)
        else:
            net.send(cache, 0, 90).result(WAIT)


def _pipeline(net, tracer, mode):
    rank, size = net.rank, net.world_size
    step = 100 + int(mode)
    if rank == 0:
        incoming = net.backend.array(_activation(0, 0))
    else:
        with tracer.span("bubble_wait", op="ring_stage", step=step):
            incoming = net.recv(rank - 1, step).result(WAIT)
    with tracer.span("compute", op="ring_stage", step=step):
        value = net.backend.add(incoming, net.backend.array((rank + 1) / 32, "float16"))
        net.backend.eval(value)
    net.send(value, (rank + 1) % size, step, mode).result(WAIT)
    if rank == 0:
        incoming = net.recv(size - 1, step).result(WAIT)
    return np.asarray(incoming)


def _ping_pong(net, mode):
    if net.rank > 1:
        return None
    value = np.random.default_rng(101).normal(size=BENCH_SHAPE).astype(np.float16)
    value = net.backend.array(value)
    elapsed = []
    for i in range(WARMUPS + SAMPLES):
        step = 1000 + 100 * int(mode) + i
        if net.rank == 1:
            echo = net.recv(0, step).result(WAIT)
            net.send(echo, 0, step, mode).result(WAIT)
        else:
            start = time.perf_counter_ns()
            net.send(value, 1, step, mode).result(WAIT)
            net.recv(1, step).result(WAIT)
            if i >= WARMUPS:
                elapsed.append((time.perf_counter_ns() - start) / 1e6)
    return elapsed


def _seven_rank(net, tracer):
    rank, size = net.rank, net.world_size
    tracer.calibrate(net)
    _alignment_probe(net, tracer)
    result = {}
    for mode in MODES:
        ring = _pipeline(net, tracer, mode)
        root = int(mode) % size
        step = 200 + int(mode)
        broadcast = net.broadcast(_activation(root, 0) if rank == root else None, root, step, mode)
        exchange = net.all_to_all([_activation(rank, dst) for dst in range(size)], step, mode)
        reduced = None
        if rank in (0, size - 1):
            reduced = np.asarray(net.all_reduce_sum(_activation(rank, 0, fixed=True), step, mode,
                                                    ranks=(0, size - 1)).result(WAIT))
        result[mode.name] = dict(ring=ring, broadcast=np.asarray(broadcast.result(WAIT)),
                                 exchange=[np.asarray(t) for t in exchange.result(WAIT)],
                                 reduced=reduced)
    # Everyone finishes the collective workload before measuring a quiet link.
    net.all_reduce_sum(np.zeros(1, np.float16), 300).result(WAIT)
    for mode in MODES:
        result[mode.name]["rtt_ms"] = _ping_pong(net, mode)
    net.broadcast(np.zeros(1, np.float16) if rank == 0 else None, 0, 301).result(WAIT)
    return result


def _two_rank(net, tracer):
    tracer.calibrate(net)
    result = {}
    for mode in MODES:
        data = _activation(net.rank, 0, fixed=True)
        result[mode.name] = np.asarray(net.all_reduce_sum(data, int(mode), mode).result(WAIT))
    peer = 1 - net.rank
    # Several frames in flight, mixed receive posting order and FIFO for equal tags.
    early = net.recv(peer, 22)
    sends = [net.send(np.array([i + net.rank], np.float16), peer, tag)
             for i, tag in enumerate((21, 22, 21, 23))]
    received = [net.recv(peer, 23), early, net.recv(peer, 21), net.recv(peer, 21)]
    result["order"] = [float(f.result(WAIT).item()) for f in received]
    for future in sends:
        future.result(WAIT)
    result["nodelay"] = net._sockets[peer].getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY)
    return result


def _rank_main(rank, endpoints, listener, output, simulation):
    try:
        if simulation:
            tracer = Tracer(rank)
            net = LocalSimTransport(rank, endpoints, listener=listener, profile=GIGE_1G, tracer=tracer)
        else:
            # Inject a known clock skew on the unthrottled TCP test.
            tracer = Tracer(rank, clock_ns=lambda: time.perf_counter_ns() + rank * 5_000_000_000)
            net = TCPTransport(rank, endpoints, listener=listener, tracer=tracer)
        with net:
            result = _seven_rank(net, tracer) if simulation else _two_rank(net, tracer)
        result["trace"] = tracer.snapshot()
        output.put((rank, result, None))
    except BaseException:
        output.put((rank, None, traceback.format_exc()))


def _spawn_ranks(size, *, simulation):
    ctx = mp.get_context("spawn")
    output = ctx.Queue()
    processes = []
    results = [None] * size
    try:
        with local_listeners(size) as listeners, pytest.MonkeyPatch.context() as env:
            env.setenv("OPENBLAS_NUM_THREADS", "1")
            env.setenv("OMP_NUM_THREADS", "1")
            endpoints = [s.getsockname() for s in listeners]
            for rank, listener in enumerate(listeners):
                proc = ctx.Process(target=_rank_main, args=(rank, endpoints, listener, output, simulation))
                proc.start()
                processes.append(proc)
            for _ in processes:
                rank, result, error = output.get(timeout=90)
                assert error is None, f"rank {rank} failed\n{error}"
                results[rank] = result
            for proc in processes:
                proc.join(WAIT)
                assert proc.exitcode == 0
    finally:
        for proc in processes:
            if proc.is_alive():
                proc.terminate()
            proc.join()
            proc.close()
        output.close()
        output.join_thread()
    return results


@pytest.fixture(scope="module")
def seven():
    return _spawn_ranks(7, simulation=True)


@pytest.fixture(scope="module")
def two():
    return _spawn_ranks(2, simulation=False)


@pytest.mark.parametrize("mode", MODES)
def test_seven_stage_ring_and_broadcast(seven, mode):
    value = _activation(0, 0)
    uncompressed = value.copy()
    bound = 0
    root = int(mode) % len(seven)
    for rank, result in enumerate(seven):
        _exact(result[mode.name]["broadcast"], _wire_reference(_activation(root, 0), mode))
        if rank:
            _exact(result[mode.name]["ring"], value)
        bias = np.float16((rank + 1) / 32)
        uncompressed = uncompressed + bias
        stage = value + bias
        # Include FP16 compute rounding on each of the two trajectories.
        bound += _one_hop_bound(stage, mode) + 2 * float(np.max(np.abs(stage))) * np.finfo(np.float16).eps
        value = _wire_reference(stage, mode)
    actual = seven[0][mode.name]["ring"]
    _exact(actual, value)
    diff = np.max(np.abs(actual.astype(np.float32) - uncompressed.astype(np.float32)))
    assert diff <= (1e-5 if mode == QuantMode.FP16 else bound)


@pytest.mark.parametrize("mode", MODES)
def test_two_node_allreduce_in_pool_and_subgroup(two, seven, mode):
    for members, outputs in [
        ((0, 1), [r[mode.name] for r in two]),
        ((0, len(seven) - 1), [r[mode.name]["reduced"] for r in (seven[0], seven[-1])]),
    ]:
        sources = [_activation(rank, 0, fixed=True) for rank in members]
        expected = sum(_wire_reference(a, mode).astype(np.float32) for a in sources)
        original = sum(a.astype(np.float32) for a in sources)
        for output in outputs:
            _exact(output, expected)
            diff = np.max(np.abs(output - original))
            assert diff <= (1e-5 if mode == QuantMode.FP16 else sum(_one_hop_bound(a, mode) for a in sources))


def _exchange_metrics(seven, mode):
    signal = noise = max_error = 0.0
    count = 0
    for dst, rank_result in enumerate(seven):
        exchange = rank_result[mode.name]["exchange"]
        assert len(exchange) == len(seven)
        for src, actual in enumerate(exchange):
            value = _activation(src, dst)
            _exact(actual, _wire_reference(value, mode))
            reference = value.astype(np.float64)
            error = reference - actual
            peak = float(np.max(np.abs(error)))
            assert peak <= _one_hop_bound(value, mode)
            max_error = max(max_error, peak)
            signal += np.sum(reference**2)
            noise += np.sum(error**2)
            count += value.size
    snr = 10 * math.log10(signal / noise) if noise else math.inf
    return {"max_abs_diff": max_error, "snr_db": snr if noise else "inf", "elements": count}


@pytest.mark.parametrize("mode", MODES)
def test_seven_node_all_to_all(seven, mode):
    metrics = _exchange_metrics(seven, mode)
    if mode == QuantMode.FP16:
        assert metrics["max_abs_diff"] <= 1e-5 and metrics["snr_db"] == "inf"
    else:
        assert metrics["snr_db"] > (42 if mode == QuantMode.INT8 else 18)


def test_persistent_tcp_matching_and_known_clock_skew(two):
    for rank, result in enumerate(two):
        peer = 1 - rank
        assert result["nodelay"] != 0  # Darwin exposes the enabled flag as a bit mask.
        assert result["order"] == [peer + 3, peer + 1, peer, peer + 2]
        trace = result["trace"]
        assert abs(trace["offset_us"] + rank * 5_000_000) <= trace["min_rtt_us"] / 2 + 10


def test_gigabit_timings_and_perfetto_export(seven):
    summaries = {}
    for mode in MODES:
        timings = seven[0][mode.name]["rtt_ms"]
        assert len(timings) == SAMPLES
        packet = encode_tensor(np.zeros(BENCH_SHAPE, np.float16), rank_src=0, step_id=0, mode=mode)
        nbytes = packet.header.wire_size
        floor_ms = GIGE_1G.rtt_ms + 2 * nbytes * 8 / (1000 * GIGE_1G.bandwidth_mbps)
        assert min(timings) >= floor_ms
        summaries[mode.name] = {**_exchange_metrics(seven, mode), "frame_bytes": nbytes,
                                "modeled_rtt_ms": floor_ms, "median_rtt_ms": float(np.median(timings)),
                                "rtt_samples_ms": timings}
    measurements = {"profile": GIGE_1G._asdict(), "ping_pong_shape": BENCH_SHAPE,
                    "warmups_per_mode": WARMUPS, "modes": summaries}
    export_trace(TRACE_PATH, [r["trace"] for r in seven], measurements=measurements)
    trace = json.loads(TRACE_PATH.read_text())
    events = [e for e in trace["traceEvents"] if e["ph"] == "X"]
    assert {e["pid"] for e in events} == set(range(len(seven)))
    assert {e["name"] for e in events} == EVENTS
    assert all(e["dur"] >= 0 and e["ts"] > 0 and isinstance(e["tid"], int) for e in events)
    clocks = trace["otherData"]["clocks"]
    assert trace["otherData"]["clock_reference_rank"] == 0 and len(clocks) == len(seven)
    assert trace["otherData"]["measurements"]["modes"] == summaries
    window, = [e for e in events if e["pid"] == 0 and e["args"].get("op") == "alignment_window"]
    for rank, clock in enumerate(clocks):
        assert clock["rank"] == rank and clock["samples"] >= 3
        uncertainty_us = clock["min_rtt_us"] / 2 + 10
        assert abs(clock["offset_us"]) <= uncertainty_us  # Shared physical monotonic clock.
        probe, = [e for e in events if e["pid"] == rank and e["args"].get("op") == "alignment_probe"]
        assert window["ts"] - uncertainty_us <= probe["ts"]
        assert probe["ts"] + probe["dur"] <= window["ts"] + window["dur"] + uncertainty_us


@contextmanager
def _local_pool(size, profile=TB4_BRIDGE):
    with local_listeners(size) as listeners, ThreadPoolExecutor(size) as startup, ExitStack() as stack:
        endpoints = [s.getsockname() for s in listeners]
        starting = [startup.submit(LocalSimTransport, rank, endpoints, listener=sock, profile=profile)
                    for rank, sock in enumerate(listeners)]
        yield [stack.enter_context(f.result(WAIT)) for f in starting]


@pytest.mark.parametrize("size", (3, 4, 5, 6))
def test_intermediate_world_sizes(size):
    with _local_pool(size) as pool:
        sources = [_activation(rank, 0, fixed=True) for rank in range(size)]
        reduced = [net.all_reduce_sum(sources[net.rank], 5, QuantMode.INT8) for net in pool]
        broadcast = [net.broadcast(sources[-1] if net.rank == size - 1 else None, size - 1, 5)
                     for net in pool]
        exchanged = [net.all_to_all([_activation(net.rank, dst) for dst in range(size)], 5)
                     for net in pool]
        expected = sum(_wire_reference(a, QuantMode.INT8).astype(np.float32) for a in sources)
        for rank in range(size):
            _exact(reduced[rank].result(WAIT), expected)
            _exact(broadcast[rank].result(WAIT), sources[-1])
            for src, received in enumerate(exchanged[rank].result(WAIT)):
                _exact(received, _activation(src, rank))


def test_double_buffer_overlaps_compute(monkeypatch):
    with _local_pool(2) as (sender, receiver):
        release = threading.Event()
        two_packed = threading.Event()
        reserved = []
        reserve_send = sender._reserve_send

        def watch_packing(peer, nbytes):
            reserved.append(nbytes)
            if len(reserved) == 2:
                two_packed.set()
            return reserve_send(peer, nbytes)

        def hold_writer(_deadline):
            assert release.wait(WAIT)

        monkeypatch.setattr(sender, "_reserve_send", watch_packing)
        monkeypatch.setattr(sender, "_wait_until", hold_writer)
        try:
            values = [np.array([i], np.float16) for i in range(3)]
            sends = [sender.send(v, 1, i) for i, v in enumerate(values)]
            assert two_packed.wait(WAIT)
            be = sender.backend
            matrix = be.array([[2.0]], "float32")
            assert be.matmul(matrix, matrix).item() == 4.0
            assert len(reserved) == 2 and all(not f.done() for f in sends)
        finally:
            release.set()
        for i, sent in enumerate(sends):
            _exact(receiver.recv(0, i).result(WAIT), values[i])
            sent.result(WAIT)


def test_configurable_rtt_and_shared_nic_bandwidth():
    rtt_ms, mbps = 80, 4
    with _local_pool(3, profile=(rtt_ms, mbps)) as pool:
        ping = np.zeros(1, np.float16)
        start = time.perf_counter()
        pool[0].send(ping, 1, 0).result(WAIT)
        pool[1].send(pool[1].recv(0, 0).result(WAIT), 0, 0).result(WAIT)
        pool[0].recv(1, 0).result(WAIT)
        assert time.perf_counter() - start >= rtt_ms / 1000

        tensor = np.ones(16_384, np.float16)
        nbytes = encode_tensor(tensor, rank_src=0, step_id=1).header.wire_size
        for pairs in (((0, 1), (0, 2)), ((1, 0), (2, 0))):
            start = time.perf_counter()
            sends = [pool[src].send(tensor, dst, 1) for src, dst in pairs]
            for src, dst in pairs:
                _exact(pool[dst].recv(src, 1).result(WAIT), tensor)
            for sent in sends:
                sent.result(WAIT)
            elapsed = time.perf_counter() - start
            assert elapsed >= rtt_ms / 2000 + len(pairs) * nbytes * 8 / (mbps * 1e6)


def test_future_errors_and_peer_shutdown():
    with _local_pool(2) as (a, b):
        bad = a.send(np.array([np.nan], np.float32), 1, 11, QuantMode.INT8)
        with pytest.raises(ValueError, match="finite"):
            bad.result(WAIT)
        reductions = [net.all_reduce_sum(np.ones(net.rank + 1, np.float16), 12) for net in (a, b)]
        for future in reductions:
            with pytest.raises(ValueError, match="matching tensor shapes"):
                future.result(WAIT)
        # A failed pack and a mismatched collective must leave the TCP stream usable.
        a.send(np.ones(1, np.float16), 1, 13).result(WAIT)
        _exact(b.recv(0, 13).result(WAIT), np.ones(1, np.float16))
        waiting = b.recv(0, 14)
        a.close()
        with pytest.raises(ConnectionError):
            waiting.result(WAIT)
        with pytest.raises(ConnectionError):
            b.recv(0, 15).result(WAIT)


def test_feedback_is_independent_for_concurrent_destinations():
    value = np.array([[1.0, 0.025, -0.036]], np.float32)
    mode = QuantMode.INT4
    feedback = ErrorFeedback()
    with _local_pool(3) as (source, first, second):
        residuals = {peer.rank: np.zeros_like(value) for peer in (first, second)}
        sends = []
        for step in range(6):
            for peer in (first, second):
                tensor = value if peer is first else -value
                sends.append(source.send(tensor, peer.rank, step, mode, feedback=feedback))
        for step in range(6):
            for peer in (second, first):
                corrected = (value if peer is first else -value) + residuals[peer.rank]
                expected = _wire_reference(corrected, mode)
                _exact(peer.recv(0, step).result(WAIT), expected)
                residuals[peer.rank] = corrected - expected
        for sent in sends:
            sent.result(WAIT)


def test_tcp_listener_creation_and_fragmented_frame():
    # Rank zero owns its advertised endpoint. The highest rank has no incoming
    # dials, so an ephemeral bind also exercises the ordinary production constructor.
    with socket.create_server(("127.0.0.1", 0)) as server, ThreadPoolExecutor(1) as startup:
        endpoints = [server.getsockname(), ("127.0.0.1", 0)]
        starting = startup.submit(TCPTransport, 1, endpoints)
        with TCPTransport(0, endpoints, listener=server) as root, starting.result(WAIT) as peer:
            values = np.arange(101, dtype=np.float16)
            wire = encode_tensor(values, rank_src=0, step_id=19).to_bytes()
            received = peer.recv(0, 19)
            # Fragment across prefix, shape and payload boundaries on the persistent socket.
            sock = root._sockets[1]
            for start in range(0, len(wire), 3):
                sock.sendall(wire[start:start + 3])
            _exact(received.result(WAIT), values)
            peer.send(values, 0, 20).result(WAIT)
            _exact(root.recv(1, 20).result(WAIT), values)
