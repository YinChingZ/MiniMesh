"""Admission order and native tree transaction edge cases."""

from types import SimpleNamespace

import numpy as np
import pytest

from minimesh.core.backend import get_backend
from minimesh.engine.hybrid_pipeline import HybridPipeline, PipelineLayout
from minimesh.engine.mlxlm_bridge import MLXLMShardAdapter
from minimesh.engine.safetensors_shard import LazyShardLoader, ShardPlan
from minimesh.engine.speculative_tree import build_tree_attention_mask
from tests.test_pack5_6_bridge import VOCAB, _FakeNative, _checkpoint


def test_delegated_admission_refuses_shards_before_payload_or_module_allocation(tmp_path):
    _checkpoint(tmp_path)
    loader = LazyShardLoader(tmp_path, model_engine="mlx_lm")
    options = dict(num_blocks=8, block_size=8, max_tree_nodes=4, max_bytes=1,
                   native_provider=lambda shard: pytest.fail("native module constructed before admission"))
    with pytest.raises(MemoryError, match="hybrid cache"):
        MLXLMShardAdapter.from_checkpoint(loader, ShardPlan(0, 2), **options)
    with pytest.raises(ValueError, match="complete layers"):
        MLXLMShardAdapter.from_checkpoint(loader, ShardPlan(0, 2, tp_rank=0, tp_size=2), **options)
    assert loader.payload_bytes_read == 0


def test_invalid_native_ancestry_is_atomic_and_empty_proposal_can_commit(tmp_path):
    _checkpoint(tmp_path)
    backend = get_backend("numpy")
    net = SimpleNamespace(rank=1, world_size=2, backend=backend, tracer=None)
    pipe = HybridPipeline.from_checkpoint(net, PipelineLayout(2, draft=True), tmp_path,
                                          model_engine="mlx_lm", native_provider=_FakeNative,
                                          num_blocks=8, block_size=8, max_tree_nodes=4, max_bytes=1 << 20)
    pipe.forward((2, 4), step_id=1)
    prefix = pipe.cache.seq_len
    states = {i: pipe.cache.recurrent_state(i) for i in pipe.cache.recurrent_layers}
    mask = build_tree_attention_mask(prefix, (-1, -1, 1), backend=backend)
    contaminated = mask.copy()
    contaminated[2, prefix] = True
    truncated = mask.copy()
    truncated[0, 0] = False
    for invalid, positions, message in ((contaminated, (2, 2, 3), "ancestors"),
                                        (truncated, (2, 2, 3), "complete committed prefix"),
                                        (mask, (2, 2, 4), "positions")):
        with pytest.raises(ValueError, match=message):
            pipe.forward((1, 2, 3), positions, invalid, step_id=2, speculative=True)
        assert pipe.cache.seq_len == prefix and not pipe.cache.has_staged

    result = pipe.forward((), (), build_tree_attention_mask(prefix, (), backend=backend),
                          step_id=3, speculative=True)
    assert result.shape == (0, VOCAB) and result.dtype == np.float32
    assert pipe.cache.has_staged and pipe.cache.staged_len == 0
    pipe.cache.commit_accepted_path((), prefix)
    assert pipe.cache.seq_len == prefix and not pipe.cache.has_staged
    for layer, before in states.items():
        for old, current in zip(before, pipe.cache.recurrent_state(layer), strict=True):
            np.testing.assert_array_equal(old, current)


def test_append_only_hybrid_pp_and_compact_greedy_against_pinned_model(tmp_path):
    mx = pytest.importorskip("mlx.core")
    from mlx_lm.models import qwen3_5
    from tests.safetensors_fixture import read_full_checkpoint
    import json

    _checkpoint(tmp_path)
    cfg = json.loads((tmp_path / "config.json").read_text())
    ref = qwen3_5.TextModel(qwen3_5.TextModelArgs.from_dict(cfg))
    weights, _ = read_full_checkpoint(tmp_path)
    ref.load_weights(list(ref.sanitize({k: mx.array(v) for k, v in weights.items()}).items()), strict=True)
    ref.eval()
    reference_cache = ref.make_cache()
    be = get_backend("mlx")
    adapter = MLXLMShardAdapter.from_checkpoint(
        tmp_path, ShardPlan(0, 4), num_blocks=4, block_size=4, max_bytes=2**20,
        max_tree_nodes=0, hidden_dtype="native", backend=be, append_only=True)
    net = SimpleNamespace(rank=1, world_size=2, backend=be, tracer=None)
    pipe = HybridPipeline(net, PipelineLayout(2, draft=True), adapter)
    for i, ids in enumerate(([2, 7, 4], [3], [5], [6])):
        row = ref(mx.array([ids]), cache=reference_cache)[0]
        compact = i > 1
        value = pipe.forward(ids, step_id=i, greedy_only=compact)
        if compact:
            assert value == int(mx.argmax(row[-1]).item())
        else:
            np.testing.assert_allclose(np.asarray(value), np.asarray(row), rtol=0, atol=1e-4)
    assert pipe.cache.seq_len == 6
    for (layer, current, linear), expected in zip(pipe.cache.blocks, reference_cache, strict=True):
        if linear:
            for j in (0, 1):
                np.testing.assert_array_equal(np.asarray(current[j]), np.asarray(expected[j]))
        else:
            assert current.offset == expected.offset == 6
            for a, b in zip(current.keys_and_values(), expected.keys_and_values(), strict=True):
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
