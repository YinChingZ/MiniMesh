"""Focused static storage, sink preservation and atomic state-transition checks."""

import math
from array import array

import numpy as np
import pytest

from minimesh.engine.paged_kv import PagedKVCache


def _cache(**kwargs):
    return PagedKVCache(2, 4, 3, 2, 8, max_bytes=kwargs.pop("max_bytes", 4096), **kwargs)


def _inputs(length, seed):
    rng = np.random.default_rng(seed)
    return tuple(rng.normal(size=(2, length, 2, 8)).astype(np.float16) for _ in range(2))


def _quant_ref(values, sink_tokens):
    result = values.copy()
    row = values[:, sink_tokens:].astype(np.float32)
    scales = np.abs(row).max(axis=-1, keepdims=True) / 127
    scales[scales == 0] = 1
    result[:, sink_tokens:] = (np.rint(row / scales) * scales).astype(np.float16)
    return result


def _matches(cache, keys, values, *, stage=False):
    for layer in range(cache.num_layers):
        pair = cache.read_layer(layer, include_speculative=stage)
        for actual, expected in zip(pair, (keys[layer], values[layer])):
            actual = np.asarray(actual)
            assert actual.shape == expected.shape and actual.dtype == expected.dtype
            np.testing.assert_array_equal(actual, expected)


def _block_audit(cache, tokens):
    allocated = [p for table in cache.block_tables for p in table]
    assert all(len(table) == math.ceil(tokens / cache.block_size) for table in cache.block_tables)
    assert all(0 <= p < cache.num_layers * cache.num_blocks for p in allocated)
    assert len(set(allocated)) == len(allocated) == cache.used_blocks
    assert cache.free_blocks + cache.used_blocks == cache.num_layers * cache.num_blocks


def test_static_budget_counts_pages_overlay_and_metadata():
    layers, cap, sink, tree_nodes, elements, heads = 2, 12, 4, 6, 16, 2
    bytes_needed = (layers * 2 * (sink * elements * 2 + (cap - sink) * (elements + 4 * heads))
                    + layers * tree_nodes * 2 * elements * 2 + 2 * layers * 4 * array("q").itemsize)
    with pytest.raises(MemoryError):
        _cache(quantize=True, sink_tokens=sink, max_tree_nodes=tree_nodes, max_bytes=bytes_needed - 1)
    cache = _cache(quantize=True, sink_tokens=sink, max_tree_nodes=tree_nodes, max_bytes=bytes_needed)
    assert cache.allocated_bytes == bytes_needed
    arena, overlay = cache._arena.obj, cache._overlay.obj
    prefix = _inputs(7, 32)
    cache.append(*prefix)
    for n in (7, 6):
        with pytest.raises(MemoryError):
            cache.append_speculative(*_inputs(n, n))
        _block_audit(cache, 7)
    cache.append_speculative(*_inputs(5, 22))
    _block_audit(cache, cap)
    cache.commit_accepted_path([], 7)
    _block_audit(cache, 7)
    assert cache._arena.obj is arena and cache._overlay.obj is overlay
    _matches(cache, *(_quant_ref(v, sink) for v in prefix))


def test_noncontiguous_accepted_path_across_sink_and_shared_pages():
    cache = _cache(quantize=True, sink_tokens=4, max_tree_nodes=8)
    prefix = _inputs(2, 30)
    candidates = _inputs(8, 31)
    cache.append(*prefix)
    cache.append_speculative(*candidates)
    path = (3, 5, 7)
    assert cache.validate_accepted_path(path, 2) == path
    # Preparing the compressed destination leaves every speculative FP16 row intact.
    _matches(cache, *(np.concatenate(pair, axis=1) for pair in zip(prefix, candidates)), stage=True)
    _matches(cache, *prefix)
    _block_audit(cache, 10)
    cache.commit_accepted_path(path, 2)
    assert cache.seq_len == 5 and cache.staged_len == 0 and not cache.has_staged
    _block_audit(cache, 5)
    linear = [np.concatenate((p, v[:, path]), axis=1) for p, v in zip(prefix, candidates)]
    expected = [_quant_ref(v, 4) for v in linear]
    assert np.any(expected[0][:, 4] != linear[0][:, 4])
    _matches(cache, *expected)
    reference = _cache(quantize=True, sink_tokens=4)
    reference.append(*linear)
    _matches(reference, *expected)


def test_prepare_failure_keeps_prefix_and_entire_tree_then_allows_retry(monkeypatch):
    cache = _cache(quantize=True)
    prefix = _inputs(3, 2)
    tree = _inputs(5, 19)
    cache.append(*prefix)
    cache.append_speculative(*tree)
    committed = [_quant_ref(v, 0) for v in prefix]
    all_rows = [np.concatenate(rows, axis=1) for rows in zip(committed, tree)]
    for path, base in [((2, 0), 3), ((2, 2), 3), ((-1,), 3), ((5,), 3), ((1,), 2)]:
        with pytest.raises(ValueError):
            cache.commit_accepted_path(path, base)
    cache.validate_accepted_path((2,), 3)
    with monkeypatch.context() as mp:
        actual_store = cache.backend.store_bytes
        calls = 0

        def partial_write(dst, src):
            nonlocal calls
            calls += 1
            if calls > 7:
                raise MemoryError("injected preparation failure")
            actual_store(dst, src)

        mp.setattr(cache.backend, "store_bytes", partial_write)
        with pytest.raises(MemoryError, match="injected"):
            cache.validate_accepted_path((0, 4), 3)
    _matches(cache, *committed)
    _matches(cache, *all_rows, stage=True)
    _block_audit(cache, 8)
    cache.commit_accepted_path((2,), 3)
    linear = [np.concatenate((p, v[:, [2]]), axis=1) for p, v in zip(prefix, tree)]
    _matches(cache, *(_quant_ref(v, 0) for v in linear))
    _block_audit(cache, 4)


def test_failed_append_snapshot_ownership_and_empty_round(monkeypatch):
    cache = _cache(quantize=True)
    prefix = _inputs(3, 9)
    cache.append(*prefix)
    original = cache.read_layer(0)
    keys, values = _inputs(4, 42)
    values[-1, -1, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        cache.append(keys, values)
    _block_audit(cache, 3)
    _matches(cache, *(_quant_ref(v, 0) for v in prefix))
    cache.append_speculative(*_inputs(0, 5))
    assert cache.has_staged and cache.staged_len == 0
    with pytest.raises(RuntimeError):
        cache.append(*prefix)
    cache.commit_accepted_path((), 3)
    with pytest.raises(RuntimeError):
        cache.commit_accepted_path((), 3)
    cache.append_speculative(*prefix)
    prepared = cache.validate_accepted_path((0, 2), 3)
    # Once every rank has prepared, publication needs no codec or tensor allocation.
    def no_codec(*_args):
        raise AssertionError("commit repeated a fallible tensor operation")
    monkeypatch.setattr(cache.backend, "store_bytes", no_codec)
    monkeypatch.setattr(cache.backend, "from_bytes", no_codec)
    cache.commit_accepted_path(prepared, 3)
    for value, expected in zip(original, prefix):
        np.testing.assert_array_equal(value, _quant_ref(expected, 0)[0])
    _block_audit(cache, 5)


def test_paged_attention_reads_hide_recycled_rows_and_bound_output_shape():
    cache = _cache(sink_tokens=4, quantize=True)
    prefix = _inputs(5, 1)
    branch = _inputs(6, 2)
    cache.append(*prefix)
    cache.append_speculative(*branch)
    committed = [_quant_ref(v, 4) for v in prefix]
    joined = [np.concatenate(pair, axis=1) for pair in zip(committed, branch)]

    def assert_pages(expected, staged):
        length = expected[0].shape[1]
        for layer in range(2):
            for page in range(math.ceil(length / 3)):
                keys, vals, valid = cache.read_page(layer, page, include_speculative=staged)
                assert valid == min(3, length - page * 3)
                for actual, field in zip((keys, vals), expected):
                    assert actual.shape == (3, 2, 8)
                    np.testing.assert_array_equal(actual[:valid], field[layer, 3 * page:3 * page + valid])
                    np.testing.assert_array_equal(actual[valid:], 0)
            with pytest.raises(IndexError):
                cache.read_page(layer, math.ceil(length / 3), include_speculative=staged)

    assert_pages(committed, False)
    assert_pages(joined, True)
    cache.commit_accepted_path((0, 2), 5)
    linear = [np.concatenate((p, v[:, [0, 2]]), axis=1) for p, v in zip(prefix, branch)]
    assert_pages([_quant_ref(v, 4) for v in linear], False)
    cache.append_speculative(*_inputs(4, 3))
    cache.commit_accepted_path((), 7)
    assert_pages([_quant_ref(v, 4) for v in linear], False)


@pytest.mark.parametrize("quantize", (False, True))
def test_candidate_attention_view_matches_sequential_sink_policy(quantize):
    # Multiple roots and siblings at different logical positions from their array indices.
    positions = (3, 3, 4, 5, 4, 4)
    k, v = (x[0].astype(np.float32) * 1.002 for x in _inputs(len(positions), 42))
    cache = _cache(sink_tokens=4, quantize=quantize)
    actual = cache.attention_kv(k, v, positions)
    assert cache.seq_len == 0 and not cache.has_staged
    for node, pos in enumerate(positions):
        sequential = _cache(sink_tokens=4, quantize=quantize)
        sequential.append(*_inputs(pos, 12))
        sequential.append(*(np.stack((x[node:node + 1], x[node:node + 1])) for x in (k, v)))
        expected = sequential.read_layer(0)
        for field, output in zip(expected, actual):
            assert output.shape == (len(positions), 2, 8) and cache.backend.dtype(output) == "float16"
            np.testing.assert_array_equal(output[node], field[-1])
    if quantize:
        assert np.any(np.asarray(actual[0][2]) != k[2].astype(np.float16))
    for field in cache.attention_kv(k[:0], v[:0], ()):
        assert field.shape == (0, 2, 8) and cache.backend.dtype(field) == "float16"
