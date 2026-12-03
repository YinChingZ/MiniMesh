"""Independent wire-policy, FP32 preservation and actual TCP collective oracles."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

import numpy as np
import pytest

from minimesh.core.backend import get_backend
from minimesh.core.protocol import Frame, MsgType, QuantMode, WirePolicy, decode_tensor, encode_tensor
from minimesh.profiler.tracer import Tracer
from minimesh.transport.local_sim import GIGE_1G, LocalSimTransport, local_listeners


def _int8_reference(x):
    """Independently encode each token and concatenate scales then signed bytes."""
    rows = x.reshape(-1, x.shape[-1]).astype(np.float32)
    codes = np.empty_like(rows, dtype=np.int8)
    scales = np.empty(len(rows), dtype="<f4")
    for i, row in enumerate(rows):
        peak = np.max(np.abs(row))
        scales[i] = peak / np.float32(127) if peak else 1
        codes[i] = np.rint(row / scales[i]).clip(-127, 127)
    y = (codes.astype(np.float32) * scales[:, None]).reshape(x.shape).astype(x.dtype)
    return scales.tobytes() + codes.tobytes(), y


def _values(shape, dtype, seed):
    rng = np.random.default_rng(seed)
    values = rng.uniform(-1, 1, size=shape)
    for row, factor in enumerate(np.linspace(0, 5.5, shape[0])):
        values[row] *= factor
    return values.astype(dtype)


@pytest.mark.parametrize("dtype", (np.float16, np.float32))
@pytest.mark.parametrize("shape,expected_mode", (
    ((3, 21845), QuantMode.FP16),  # 131070 prospective FP16 payload bytes
    ((2, 32768), QuantMode.INT8),  # 131072
    ((1, 65537), QuantMode.INT8),  # 131074
))
def test_adaptive_exact_threshold_and_logical_dtype(dtype, shape, expected_mode):
    value = _values(shape, dtype, 317)
    frame = encode_tensor(value, rank_src=2, step_id=101, mode=WirePolicy.ADAPTIVE)
    on_wire = Frame.from_bytes(frame.to_bytes())
    assert on_wire.header.quant_mode == expected_mode
    assert on_wire.header.dtype == value.dtype.name and on_wire.header.shape == shape
    if expected_mode == QuantMode.FP16:
        payload = value.astype("<f2").tobytes()
        want = value.astype(np.float16).astype(dtype)
    else:
        payload, want = _int8_reference(value)
    assert on_wire.payload == payload
    actual = np.asarray(decode_tensor(on_wire))
    assert actual.dtype == value.dtype
    np.testing.assert_array_equal(actual, want)


def test_fp32_wire_preserves_payload_bits_and_noncontiguous_layout():
    patterns = np.array([0, 0x80000000, 1, 0x00800000, 0x3F800001, 0x7F7FFFFF,
                         0x7F800000, 0xFF800000, 0x7FC01234], dtype="<u4").reshape(3, 3).T
    matrix = patterns.view("<f4")
    backend = get_backend("numpy")
    frame = encode_tensor(matrix, rank_src=1, step_id=9, mode=QuantMode.FP32, backend=backend)
    header = frame.header
    assert header.quant_mode == QuantMode.FP32 and header.dtype == "float32"
    assert header.payload_size == 4 * matrix.size and frame.payload == patterns.tobytes()
    recovered = decode_tensor(Frame.from_bytes(frame.to_bytes()), backend=backend)
    assert recovered.shape == matrix.shape and recovered.dtype == matrix.dtype
    np.testing.assert_array_equal(recovered.view("<u4"), patterns)


def test_mixed_adaptive_all_to_all_and_exact_fp32_allreduce_on_real_sockets():
    world = 3
    with local_listeners(world) as listeners, ThreadPoolExecutor(world) as start, ExitStack() as close:
        endpoints = [listener.getsockname() for listener in listeners]
        traces = [Tracer(rank) for rank in range(world)]
        pending = [start.submit(LocalSimTransport, rank, endpoints, profile=GIGE_1G,
                                listener=listener, tracer=traces[rank], backend=get_backend("numpy"))
                   for rank, listener in enumerate(listeners)]
        nets = [close.enter_context(f.result(15)) for f in pending]
        values = [[_values((4, 16384 if dst == (src + 1) % world else 37),
                           np.float16 if dst % 2 else np.float32, 71 * src + dst)
                   for dst in range(world)] for src in range(world)]
        exchanges = [net.all_to_all(values[net.rank], 30, WirePolicy.ADAPTIVE) for net in nets]
        for dst, exchange in enumerate(exchanges):
            for src, actual in enumerate(exchange.result(15)):
                original = values[src][dst]
                if dst == (src + 1) % world:
                    _, expected = _int8_reference(original)
                else:
                    expected = original.astype(np.float16).astype(original.dtype)
                assert actual.shape == original.shape and actual.dtype == original.dtype
                np.testing.assert_array_equal(actual, expected)
        for src, trace in enumerate(traces):
            sends = [e["args"] for e in trace.snapshot()["events"] if e["name"] == "net_send"]
            assert len(sends) == world - 1
            for event in sends:
                value = values[src][event["peer"]]
                large = event["peer"] == (src + 1) % world
                assert event["mode"] == ("INT8" if large else "FP16")
                bytes_expected = value.size + 4 * value.shape[0] if large else 2 * value.size
                assert event["bytes"] == 21 + 4 * value.ndim + bytes_expected

        rows = [np.array([1.00000012, 1e-9 * (1 + i), -i - 0.0041], np.float32) for i in range(world)]
        pending = [net.all_reduce_sum(rows[net.rank], 31, QuantMode.FP32, msg_type=MsgType.TP_REDUCE)
                   for net in nets]
        expected = np.add(np.add(rows[0], rows[1]), rows[2])
        for f in pending:
            np.testing.assert_array_equal(f.result(15).view(np.uint32), expected.view(np.uint32))


def test_live_mlx_compiled_wire_codec_agrees_with_numpy_bytes():
    pytest.importorskip("mlx.core", reason="requires a live MLX runtime")
    cpu, mlx = get_backend("numpy"), get_backend("mlx")
    for mode in (QuantMode.FP16, QuantMode.INT8, QuantMode.INT4, QuantMode.FP32, WirePolicy.ADAPTIVE):
        # Use exactly representable scales, zeros, signed half-integer ties and
        # non-contiguous inputs to pin rounding and little-endian wire parity.
        peak = 7 if mode == QuantMode.INT4 else 127
        row = np.array([peak, -peak, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5], dtype=np.float32)
        row = np.resize(row, 8193)
        value = np.stack((np.zeros_like(row), row, row * np.float32(0.5)))[:, ::-1]
        # Guarantee contiguous test input to MLX's import of a native NumPy buffer.
        reference = encode_tensor(value, rank_src=0, step_id=123, mode=mode, group_size=16, backend=cpu)
        native = mlx.array(np.ascontiguousarray(value))
        frame = encode_tensor(native, rank_src=0, step_id=123, mode=mode, group_size=16, backend=mlx)
        assert frame.to_bytes() == reference.to_bytes()
        decoded = decode_tensor(Frame.from_bytes(reference.to_bytes()), backend=mlx)
        np.testing.assert_array_equal(np.asarray(decoded), decode_tensor(reference, backend=cpu))


def test_bf16_passthrough_preserves_bits_and_adaptive_boundary():
    pytest.importorskip("mlx.core")
    mlx = get_backend("mlx")
    # Include negative zero, minimum subnormal, finite overflow for FP16, and NaN payloads.
    values = np.array([0x8000, 0x0001, 0x7F7F, 0x7FC5, 0xFF81, 0x3F80], dtype="<u2")
    raw = values.tobytes()
    source = mlx.from_bytes(raw, (2, 3), "bfloat16")
    frame = encode_tensor(source, rank_src=0, step_id=1, mode=WirePolicy.ADAPTIVE, backend=mlx)
    assert frame.header.quant_mode == QuantMode.BF16 and frame.header.dtype == "bfloat16"
    assert frame.payload == raw
    assert mlx.to_bytes(decode_tensor(Frame.from_bytes(frame.to_bytes()), backend=mlx), "bfloat16") == raw
    transposed = source.T
    assert mlx.to_bytes(transposed, "bfloat16") == values.reshape(2, 3).T.tobytes()
    data = _values((64, 1024), np.float32, 53)
    source = mlx.cast(data, "bfloat16")
    frame = encode_tensor(source, rank_src=1, step_id=2, mode=WirePolicy.ADAPTIVE, backend=mlx)
    assert frame.header.quant_mode == QuantMode.INT8 and frame.header.dtype == "bfloat16"
    expected_payload, expected = _int8_reference(np.asarray(mlx.cast(source, "float32")))
    assert frame.payload == expected_payload
    observed = decode_tensor(frame, backend=mlx)
    assert mlx.dtype(observed) == "bfloat16"
    assert mlx.to_bytes(observed, "bfloat16") == mlx.to_bytes(mlx.cast(expected, "bfloat16"), "bfloat16")


def test_tcp_dial_order_independent_of_collective_rank_order():
    from minimesh.transport.tcp_async import TCPTransport

    order = [0, 2, 1]
    with local_listeners(3) as listeners, ThreadPoolExecutor(3) as pool, ExitStack() as stack:
        endpoints = [sock.getsockname() for sock in listeners]
        jobs = [pool.submit(TCPTransport, r, endpoints, listener=sock, dial_order=order,
                            backend=get_backend("numpy"), connect_timeout=5)
                for r, sock in enumerate(listeners)]
        fleet = [stack.enter_context(f.result(10)) for f in jobs]
        values = [np.array([1+r], np.float32) for r in range(3)]
        sums = [net.all_reduce_sum(value, 1, QuantMode.FP32) for net, value in zip(fleet,values)]
        for result in sums:
            np.testing.assert_array_equal(result.result(5), [6])


def test_outbound_only_mesh_completes_with_a_nonaccepting_rank():
    from minimesh.transport.tcp_async import TCPTransport, mesh_order

    class OutboundOnly:
        def accept(self):
            pytest.fail("outbound-only participant attempted to accept")
        def close(self):
            pass

    with pytest.raises(ValueError, match="two outbound-only"):
        mesh_order([True, True])
    order = mesh_order([False, True, False])
    assert order == [0, 2, 1]
    with local_listeners(3) as sockets, ThreadPoolExecutor(3) as pool, ExitStack() as stack:
        endpoints = [sock.getsockname() for sock in sockets]
        sockets[1].close()
        jobs = [pool.submit(TCPTransport, rank, endpoints, listener=OutboundOnly() if rank == 1 else sock,
                            backend=get_backend("numpy"), dial_order=order, connect_timeout=4)
                for rank, sock in enumerate(sockets)]
        nets = [stack.enter_context(job.result(5)) for job in jobs]
        replies = [net.all_reduce_sum(np.array([net.rank], np.float32), 9) for net in nets]
        for reply in replies:
            np.testing.assert_array_equal(reply.result(3), [3])
