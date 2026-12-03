"""The pinned native factory binds only the local stage and retains packed words."""

from hashlib import sha256
import importlib.util
import json
from types import SimpleNamespace
import weakref

import numpy as np
import pytest

from minimesh.core.backend import get_backend
from minimesh.engine import mlxlm_native as native
from minimesh.engine.safetensors_shard import LazyShardLoader, ShardPlan
from tests.safetensors_fixture import build_fixture


def test_pin_accepts_verified_wheel_and_rejects_changed_source_or_vcs(tmp_path, monkeypatch):
    # An ordinary wheel can have no VCS metadata. Content still identifies the pin.
    code = b"print('module must never be imported')"
    entry = tmp_path / "__init__.py"
    entry.write_bytes(code)
    (tmp_path / "examples").mkdir()
    (tmp_path / "examples" / "demo.py").write_text("# present only in the checkout")
    digest = sha256(b"__init__.py\0" + sha256(code).digest()).hexdigest()
    source = {}
    dist = SimpleNamespace(version=native.MLX_LM_VERSION, read_text=lambda name: json.dumps(source))
    monkeypatch.setattr(native.metadata, "distribution", lambda name: dist)
    monkeypatch.setattr(native.util, "find_spec", lambda name: SimpleNamespace(origin=str(entry)))
    monkeypatch.setattr(native, "_SOURCE_DIGEST", digest)
    try:
        for _ in range(2):
            native.check_native_installation.cache_clear()
            assert native.check_native_installation()["commit"] == native.MLX_LM_COMMIT
            source["vcs_info"] = {"commit_id": native.MLX_LM_COMMIT}
        source["vcs_info"]["commit_id"] = "other"
        native.check_native_installation.cache_clear()
        with pytest.raises(RuntimeError, match="commit other"):
            native.check_native_installation()
        source.clear()
        entry.write_bytes(b"modified")
        with pytest.raises(RuntimeError, match="source differs"):
            native.check_native_installation()
    finally:
        native.check_native_installation.cache_clear()


class _Leaf:
    def __init__(self, size):
        self.size = size
        self.sentinel = object()

    def to_quantized(self, *, group_size, bits, mode):
        assert (group_size, bits, mode) == (32, 4, "affine")
        self.q_leaf = _Leaf(self.size)
        return self.q_leaf


def test_only_owned_global_block_is_constructed_sanitized_and_bound(tmp_path):
    hidden, experts, n = 32, 3, 4
    be = get_backend("numpy")
    created = []
    p = "model.layers.2."
    tensors = {}
    refs = []

    def add(name, v):
        tensors[p + name] = v
        refs.append(weakref.ref(v))

    for i in range(experts):
        for name, value in (
            ("weight", np.full((hidden, hidden // 8), i, np.uint32)),
            ("biases", np.full((hidden, 1), i + .5, np.float16)),
            ("scales", np.full((hidden, 1), i + 1, np.float16)),
        ):
            add(f"mlp.experts.{i}.gate_proj.{name}", value.copy())
    add("linear_attn.conv1d.weight", np.arange(96, dtype=np.float16).reshape(32, 1, 3))
    add("input_layernorm.weight", np.arange(hidden, dtype=np.float16))
    class Block:
        def __init__(self, args, i):
            assert i == 2
            created.append(i)
            self.is_linear = True
            self.mlp = SimpleNamespace(switch_mlp=SimpleNamespace(gate_proj=_Leaf(hidden)))
            self.loaded = False

        def load_weights(self, entries, strict):
            assert strict is True
            self.bound = dict(entries)
            proj = self.mlp.switch_mlp.gate_proj
            expected = {"linear_attn.conv1d.weight", "input_layernorm.weight"}
            for name in ("weight", "scales", "biases"):
                key = f"mlp.switch_mlp.gate_proj.{name}"
                expected.add(key)
                setattr(proj, name, self.bound[key])
            del proj.sentinel
            assert expected == self.bound.keys()
            self.loaded = True

        def eval(self):
            assert self.loaded and not hasattr(self.mlp.switch_mlp.gate_proj, "sentinel")

    def checked_eval(*params):
        assert params and all(isinstance(param, np.ndarray) for param in params)
        assert created == [2]

    be.eval = checked_eval
    family = dict(model_type="qwen3_5_moe_text", num_hidden_layers=n, rms_norm_eps=1e-6,
                  moe_intermediate_size=hidden, num_experts=experts, hidden_size=hidden, head_dim=8,
                  linear_conv_kernel_dim=3, linear_num_key_heads=2, linear_num_value_heads=4,
                  linear_key_head_dim=4, linear_value_head_dim=8, full_attention_interval=4)
    cfg = SimpleNamespace(**family)
    raw = {"model_type": "qwen3_5_moe", "text_config": family, "tie_word_embeddings": False}
    cfg.tie_word_embeddings = False
    shard = SimpleNamespace(config=cfg, raw_config=raw, backend=be, tensors=tensors,
                            plan=ShardPlan(2, 3), native_needs_norm_shift=True,
                            quantization=lambda key: (32, 4) if ".experts." in key else None,
                            native_activation_dtype="float16")
    model = SimpleNamespace(DecoderLayer=Block,
                            TextModelArgs=SimpleNamespace(from_dict=lambda data: SimpleNamespace(**data)))
    local = native.NativeLayerRuntime(shard, bindings=SimpleNamespace(nn=None, model=model))
    assert list(local.layers) == [2] and local.layer_types == {2: "linear_attention"}
    assert local.embedding is None and local.head is None and local.norm is None
    assert not shard.tensors
    # The joined switch matrix no longer retains three original expert arrays.
    assert all(ref() is None for ref in refs[:9])
    block = local.layers[2].bound
    np.testing.assert_array_equal(block["input_layernorm.weight"], np.arange(hidden) + 1)
    assert block["linear_attn.conv1d.weight"].shape == (32, 3, 1)
    packed = block["mlp.switch_mlp.gate_proj.weight"]
    assert packed.dtype == np.uint32 and packed.shape == (3, hidden, hidden // 8)
    np.testing.assert_array_equal(packed[:, 0, 0], np.arange(experts))
    c, d = local.initial_recurrent_state(2)
    assert c.shape == (1, 2, 48) and c.dtype == np.float16
    assert d.shape == (1, 4, 8, 4) and d.dtype == np.float32


def test_native_calls_receive_causal_prefix_and_isolated_recurrent_state():
    be = get_backend("numpy")
    runtime = native.NativeLayerRuntime.__new__(native.NativeLayerRuntime)
    runtime.backend, runtime.activation_dtype = be, "float32"
    runtime.layer_types = {2: "full_attention", 3: "linear_attention"}
    runtime.args = SimpleNamespace(linear_conv_kernel_dim=1)
    prefix = np.array([[[1., 3.]]], dtype=np.float16)
    hidden = np.array([[5.0003, 7.0003], [9.0003, 11.0003]], dtype=np.float32)

    def full_block(x, *, cache, mask):
        assert cache.offset == 1
        np.testing.assert_array_equal(mask, [[True, True, False], [True, True, True]])
        fresh = x[:, None]
        k, v = cache.update_and_fetch(fresh, -fresh)
        assert cache.offset == 3
        expected = np.concatenate((prefix.astype(np.float32), hidden.astype(np.float16)[:, None] / 2))
        np.testing.assert_array_equal(k, expected.transpose(1, 0, 2)[None])
        np.testing.assert_array_equal(v, -k)
        return x * 2

    class ArraysCache(list):
        def __init__(self, size):
            super().__init__([None] * size)
            self.lengths = None

    def linear_block(x, *, mask, cache):
        assert mask is None and cache.lengths is None
        cache[0] = x  # The pinned kernel with no history keeps an extra slice internally.
        cache[1] = cache[1] + 1
        return x + 1

    def filter_rows(k, v, positions):
        assert tuple(positions) == (1, 2)
        return k / 2, v / 2

    runtime.layers = {2: full_block, 3: linear_block}
    runtime.bindings = SimpleNamespace(ArraysCache=ArraysCache)
    y, staged_k, staged_v = runtime.full(2, hidden, prefix_k=prefix, prefix_v=-prefix,
                                         offset=1, kv_filter=filter_rows)
    np.testing.assert_array_equal(y, hidden * 2)
    np.testing.assert_array_equal(staged_k, hidden.astype(np.float16)[:, None])
    np.testing.assert_array_equal(staged_v, -staged_k)
    before = (np.zeros((1, 0, 2), np.float32), np.zeros((1, 1, 2, 2), np.float32))
    y, after = runtime.linear(3, hidden[:1], state=before)
    assert after[0].shape == before[0].shape
    np.testing.assert_array_equal(y, hidden[:1] + 1)
    np.testing.assert_array_equal(after[1], np.ones_like(before[1]))
    np.testing.assert_array_equal(before[1], np.zeros_like(before[1]))


@pytest.mark.parametrize("tied", [False, True])
def test_q4_native_logits_against_pinned_full_model_on_apple(tmp_path, tied):
    import platform
    if platform.system() != "Darwin" or platform.machine() != "arm64" or importlib.util.find_spec("mlx_lm") is None:
        pytest.skip("requires Apple Silicon and the pinned mlx-lm package")
    native.check_native_installation()
    from mlx_lm.utils import load_model
    build_fixture(tmp_path, family="qwen3", quantized=True, tied=tied)
    be = get_backend("mlx")
    loader = LazyShardLoader(tmp_path, backend=be, model_engine="mlx_lm")
    runtime = native.NativeLayerRuntime(loader.load(ShardPlan(0, loader.config.num_hidden_layers)))
    # This independent comparator deliberately uses the upstream whole-model loader.
    reference, _ = load_model(tmp_path)
    ids = (11, 2, 7, 3, 9)
    x = runtime.embed(ids)
    for layer in runtime.layers:
        x, keys, values = runtime.full(layer, x, prefix_k=None, prefix_v=None, offset=0)
        assert keys.shape == values.shape == (len(ids), loader.config.num_key_value_heads, loader.config.head_dim)
    actual = np.asarray(runtime.logits(x))
    expected = np.asarray(reference(be.array([ids], "int32"))[0]).astype(np.float32)
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=0)
