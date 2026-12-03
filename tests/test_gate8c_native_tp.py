"""Reconstruct packed Q8 leaves without using the loader's slice planner as oracle."""
import json

import pytest

from minimesh.engine.safetensors_shard import LazyShardLoader, ShardPlan


def test_native_q8_tp_reconstructs_gated_heads_and_packed_groups(tmp_path):
    mx = pytest.importorskip("mlx.core")
    from mlx import nn
    from mlx.utils import tree_flatten
    from mlx_lm.models.qwen3_5 import TextModel, TextModelArgs

    dims = dict(model_type="qwen3_5", hidden_size=256, vocab_size=256, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=2, head_dim=64, intermediate_size=256,
                full_attention_interval=2, linear_num_key_heads=2, linear_num_value_heads=4,
                linear_key_head_dim=64, linear_value_head_dim=64)
    model = TextModel(TextModelArgs(**dims))
    model.set_dtype(mx.bfloat16)
    nn.quantize(model, bits=8, group_size=64)
    source = dict(tree_flatten(model.parameters()))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), source)
    (tmp_path / "config.json").write_text(json.dumps({**dims, "quantization": {"group_size": 64, "bits": 8}}))
    from minimesh.core.backend import get_backend
    loader = LazyShardLoader(tmp_path, model_engine="mlx_lm", backend=get_backend("mlx"))
    lanes = [loader.load(ShardPlan(0, 2, rank, 2)).tensors for rank in (0, 1)]
    for key, whole in source.items():
        a, b = (lane[key] for lane in lanes)
        if ".conv1d." in key or ".in_proj_qkv." in key:
            # Each lane holds Q(64), K(64), V(128) channels in that order.
            left, right = mx.split(a, [64, 128]), mx.split(b, [64, 128])
            merged = mx.concatenate([v for pair in zip(left, right, strict=True) for v in pair])
        elif any(f".{proj}." in key for proj in ("out_proj", "o_proj", "down_proj")):
            merged = mx.concatenate([a, b], axis=-1)
        elif (any(f".{proj}." in key for proj in ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj",
                                                   "in_proj_a", "in_proj_b", "in_proj_z"))
              or key.endswith(("A_log", "dt_bias"))):
            merged = mx.concatenate([a, b], axis=0)
        else:
            assert mx.array_equal(a, b).item(), key
            merged = a
        assert whole.dtype == merged.dtype and whole.shape == merged.shape, key
        assert mx.array_equal(merged, whole).item(), key


def test_dedicated_pair_reduces_bf16_in_fp32_with_partial_socket_writes():
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext
    import socket
    from types import SimpleNamespace

    mx = pytest.importorskip("mlx.core")
    from minimesh.core.backend import get_backend
    from minimesh.engine.qwen35_tp import PairSum
    from minimesh.transport.pair_socket import PairSocket

    be = get_backend("mlx")
    sockets = socket.socketpair()
    def lane(rank):
        sock = sockets[rank]
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
        sock.setblocking(False)
        net = SimpleNamespace(rank=rank, backend=be, _span=lambda *args, **kwargs: nullcontext())
        link = PairSocket.__new__(PairSocket)
        link.net, link.peer, link.timeout, link.sock = net, 1-rank, 10, sock
        link.buffer = bytearray(512 * 1024)
        reduce = PairSum(net, 1-rank, link=link)
        for size in (5120, 65536, 5120):
            x = mx.arange(size).reshape(1, 1, size).astype(mx.float32)
            a = mx.sin(x).astype(mx.bfloat16)
            b = mx.cos(x).astype(mx.bfloat16)
            total = reduce(b if rank else a)
            expected = (a.astype(mx.float32) + b.astype(mx.float32)).astype(mx.bfloat16)
            assert total.dtype == mx.bfloat16 and mx.array_equal(total, expected).item()
        return reduce.calls
    try:
        with ThreadPoolExecutor(2) as pool:
            assert list(pool.map(lane, (0, 1))) == [3, 3]
    finally:
        for sock in sockets:
            sock.close()


def test_common_prefix_logit_diagnostic_keeps_ties_and_vocabulary_errors():
    from minimesh.core.backend import get_backend
    import struct

    be = get_backend()
    target = be.array([1., 3., 3., -1.], "float32")
    stats = be.compare_logit_row(target, struct.pack("<4f", 1, 2, 3, -1))
    assert stats["target"] == dict(ids=[1, 2], values=[3., 3.], gap=0.)
    assert stats["reference"] == dict(ids=[2, 1], values=[3., 2.], gap=1.)
    assert stats["max_abs"] == 1 and stats["mean_abs"] == .25 and stats["vocab"] == 4


@pytest.mark.parametrize("outcome", ["ready", "late", "disconnected"])
def test_tp_warm_wait_preserves_receive_result_and_deadline(monkeypatch, outcome):
    from concurrent.futures import Future
    from types import SimpleNamespace
    from minimesh.bench import tp_ring
    from minimesh.core.protocol import MsgType

    now = [0.]
    pulses = []
    future = Future()
    if outcome == "disconnected":
        future.set_exception(ConnectionError("peer disconnected"))
    def submit(_):
        pulses.append(now[0])
        now[0] += .25
        if outcome == "ready":
            future.set_result(b"activation")

    monkeypatch.setattr(tp_ring, "monotonic", lambda: now[0])
    be = SimpleNamespace(eval=submit, matmul=lambda a, b: None)
    net = SimpleNamespace(recv=lambda *a, **kw: future, backend=be, tracer=None)
    pipe = tp_ring.PairPipeline.__new__(tp_ring.PairPipeline)
    pipe.warm_enabled = True
    pipe.net, pipe.warm_matrix, pipe.timeout = net, object(), .5
    if outcome == "ready":
        assert pipe.receive(1, 1000, MsgType.PP_ACTIVATION, decode=True) == b"activation"
        assert pulses == [0.]
    elif outcome == "late":
        with pytest.raises(TimeoutError):
            pipe.receive(1, 1000, MsgType.PP_ACTIVATION, decode=True)
        assert pulses == [0., .25]
    else:
        with pytest.raises(ConnectionError, match="peer disconnected"):
            pipe.receive(1, 1000, MsgType.PP_ACTIVATION, decode=True)
        assert pulses == []


def test_decode_only_wait_for_first_header_is_passive():
    from types import SimpleNamespace
    from minimesh.bench.tp_ring import PairPipeline, _keepwarm_phase
    from minimesh.core.protocol import MsgType

    assert _keepwarm_phase({"tp_warm_wait": True}) == "all"
    assert _keepwarm_phase({}) == "off"
    assert _keepwarm_phase({"gpu_keepwarm_phase": "decode_only"}) == "decode_only"
    with pytest.raises(ValueError):
        _keepwarm_phase({"gpu_keepwarm_phase": "unknown"})
    # An early PP stage can wait for a decode header while the tail is
    # still doing prefill. A future that is pending must be awaited passively.
    future = SimpleNamespace(done=lambda: False, result=lambda timeout: b"first header")
    pipe = PairPipeline.__new__(PairPipeline)
    pipe.net = SimpleNamespace(tracer=None, recv=lambda *a, **kw: future)
    pipe.warm_matrix, pipe.warm_enabled, pipe.timeout = object(), False, 1.
    assert pipe.receive(1, 1000, MsgType.TREE_PROPOSAL, decode=True) == b"first header"
