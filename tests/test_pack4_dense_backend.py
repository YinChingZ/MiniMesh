"""Direct NumPy and Apple MLX checks of the checkpoint-backed decoder and page policy."""

import importlib.util
import platform

import numpy as np
import pytest

from minimesh.core.backend import get_backend
from minimesh.engine.hybrid_dense import DenseStage
from minimesh.engine.paged_kv import PagedKVCache
from minimesh.engine.safetensors_shard import LazyShardLoader, ShardPlan
from minimesh.engine.speculative_tree import TokenTree, build_tree_attention_mask
from tests.safetensors_fixture import build_fixture
from tests.test_pack4_hybrid_and_loader import SequentialGQA


@pytest.mark.parametrize("device", ["numpy", "mlx"])
@pytest.mark.parametrize("family,packed", [("qwen2", False), ("qwen3", True)])
def test_checkpoint_tree_chunks_against_full_sequential_model(tmp_path, device, family, packed):
    if device == "mlx":
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            pytest.skip("native MLX checkpoint kernels require Apple Silicon")
        if importlib.util.find_spec("mlx") is None:
            pytest.skip("MLX is unavailable on this Apple Silicon machine")
    be = get_backend(device)
    cfg, weights = build_fixture(tmp_path, family=family, quantized=packed)
    oracle = SequentialGQA(cfg, weights, precision="float32")
    layers, heads, dim = cfg["num_hidden_layers"], cfg["num_key_value_heads"], cfg["head_dim"]
    shard = LazyShardLoader(tmp_path, backend=be).load(ShardPlan(0, layers))
    cache = PagedKVCache(layers, 8, 2, heads, dim, max_tree_nodes=8, max_bytes=1 << 20, backend=be)
    stage = DenseStage(shard, cache)
    if packed:
        assert np.asarray(shard.tensors["model.layers.0.self_attn.q_proj.weight"]).dtype == np.uint32

    prompt = (1, 7, 3, 4, 17)
    committed = stage.forward(stage.embed(prompt), range(len(prompt)))
    cache.append(committed.keys, committed.values)
    expected, prefix = oracle.sequence(prompt)
    np.testing.assert_allclose(np.asarray(stage.logits(committed.hidden)), expected, atol=1e-4, rtol=0)

    tree = TokenTree((-1, -1, 0, 1, 2), (2, 9, 5, 11, 15), len(prompt))
    mask = build_tree_attention_mask(tree.prefix_len, tree.parent_indices, backend=be)
    histories, actual = [], []
    for start, stop in ((0, 2), (2, 5)):
        chunk = stage.forward(stage.embed(tree.token_ids[start:stop]), tree.position_ids[start:stop],
                              mask[start:stop, :tree.prefix_len + stop], prior_chunks=histories)
        histories.append(chunk.kv_history())
        actual.append(np.asarray(stage.logits(chunk.hidden)))
    states, logits = [], []
    for token, parent in zip(tree.token_ids, tree.parent_indices):
        result, kv = oracle.step(token, prefix if parent == -1 else states[parent])
        states.append(kv)
        logits.append(result)
    np.testing.assert_allclose(np.concatenate(actual), np.stack(logits), atol=1e-4, rtol=0)

    cache.append_speculative(be.concatenate_tokens([h.keys for h in histories]),
                             be.concatenate_tokens([h.values for h in histories]))
    cache.commit_accepted_path((0, 2, 4), len(prompt))
    next_chunk = stage.forward(stage.embed((8,)), (cache.seq_len,))
    expected_next, _ = oracle.step(8, states[4])
    np.testing.assert_allclose(np.asarray(stage.logits(next_chunk.hidden))[0], expected_next,
                               atol=1e-4, rtol=0)
