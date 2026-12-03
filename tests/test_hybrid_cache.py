"""Branch ancestry, KV publication and native recurrent-state rollback."""
import weakref

import numpy as np
import pytest

from minimesh.core.backend import get_backend
from minimesh.engine.hybrid_cache import HybridCacheManager, RecurrentStateSnapshot
from minimesh.engine.paged_kv import PagedKVCache


def _initial():
    return (np.zeros(2, np.float32), np.zeros((2, 2), np.float32))


def _cache(*, paged=True):
    pages = PagedKVCache(1, 16, 2, 1, 2, max_bytes=16384, max_tree_nodes=7) if paged else None
    return HybridCacheManager(pages, (9,) if paged else (), {8: _initial(), 10: _initial()},
                              capacity=32, max_tree_nodes=7, hidden_size=2, hidden_itemsize=4)


def _step(layer, state, row):
    # Deliberate in-place native updates. The output aliases state.
    conv, matrix = state
    old = conv.copy()
    conv[:] = row + np.float32(layer / 4)
    matrix[0] = (matrix[0] + conv - old / 2) / 2
    matrix[1] = (matrix[1] + old + row / 4) / 2
    return matrix[0], state


def _gold(sequence, layer):
    conv, matrix = _initial()
    outputs = []
    for row in sequence:
        old = conv
        conv = row + np.float32(layer / 4)
        matrix = np.stack(((matrix[0] + conv - old / 2) / 2, (matrix[1] + old + row / 4) / 2))
        outputs.append(matrix[0])
    return np.asarray(outputs), (conv, matrix)


def _sequence(layer, state, rows):
    outputs = []
    for row in rows:
        output, state = _step(layer, state, row)
        outputs.append(output.copy())
    return np.stack(outputs), state


def _pair(cache, rows):
    if cache.paged_cache is None:
        return (None, None)
    keys = rows[None, :, None, :].astype(np.float16)
    return keys, -keys


def _append(cache, rows):
    for layer in cache.recurrent_layers:
        cache.recurrent_sequence(layer, rows, _sequence)
    cache.append(*_pair(cache, rows), count=len(rows))


def _check_committed(cache, history):
    assert cache.seq_len == len(history) and not cache.has_staged
    for layer in cache.recurrent_layers:
        _, expected = _gold(history, layer)
        for actual, wanted in zip(cache.recurrent_state(layer), expected, strict=True):
            np.testing.assert_array_equal(actual, wanted)
    if cache.paged_cache:
        assert cache.used_blocks == (len(history) + 1) // 2
        assert cache.free_blocks == 16 - cache.used_blocks
        keys, vals = cache.read_layer(9)
        np.testing.assert_array_equal(keys[:, 0, :], np.asarray(history, np.float16).reshape(-1, 2))
        np.testing.assert_array_equal(vals, -keys)


@pytest.mark.parametrize("paged", [True, False])
def test_five_tree_commits_match_independent_recurrence(paged):
    cache = _cache(paged=paged)
    parents = (-1, -1, 0, 1, 2, 1)
    prefix = np.asarray([[1, -1], [-2, 3], [3, 2]], np.float32)
    with cache.prefill_transaction():
        _append(cache, prefix[:1])
        _append(cache, prefix[1:])
    history = list(prefix)
    paths = [(1, 3), (), (0, 2, 4), (1,), (1, 5)]
    for round_id, path in enumerate(paths):
        data = np.arange(12, dtype=np.float32).reshape(-1, 2) + round_id
        with cache.speculative_transaction(parents):
            for start, stop in ((0, 2), (2, 3), (3, 6)):
                for layer in cache.recurrent_layers:
                    output = cache.recurrent_step(layer, data[start:stop], _step)
                    for i in range(start, stop):
                        ancestor = i
                        branch = []
                        while ancestor >= 0:
                            branch.append(data[ancestor])
                            ancestor = parents[ancestor]
                        gold, _ = _gold(history + list(reversed(branch)), layer)
                        np.testing.assert_array_equal(output[i - start], gold[-1])
            cache.append_speculative(*_pair(cache, data), count=len(data))
        np.testing.assert_array_equal(cache.recurrent_state(8)[1], _gold(history, 8)[1][1])
        assert cache.staged_len == len(parents)
        with pytest.raises(ValueError, match="path"):
            cache.validate_accepted_path((0, 3), len(history))
        base = len(history)
        prepared = cache.validate_accepted_path(path, base)
        cache.commit_accepted_path(prepared, base)
        history.extend(data[node] for node in path)
        _check_committed(cache, history)
        bonus = np.array([[11 + round_id, -8]], np.float32)
        with cache.prefill_transaction():
            _append(cache, bonus)
        history.extend(bonus)
        _check_committed(cache, history)


def test_errors_restore_full_chunk_and_prepared_commit_never_calls_native():
    cache = _cache()
    data = np.array([[1, 2], [3, 4]], np.float32)
    with pytest.raises(RuntimeError, match="broken"):
        with cache.prefill_transaction():
            _append(cache, data)
            cache.recurrent_sequence(8, data, _sequence)
            raise RuntimeError("broken later chunk")
    _check_committed(cache, [])
    fail = False

    def flaky(layer, state, row):
        output, new = _step(layer, state, row)
        if fail:
            raise ArithmeticError("failed after native mutation")
        return output, new

    with pytest.raises(RuntimeError, match="simulate"):
        with cache.speculative_transaction((-1, 0)):
            for layer in cache.recurrent_layers:
                cache.recurrent_step(layer, data, flaky)
            cache.append_speculative(*_pair(cache, data))
            raise RuntimeError("simulate downstream error")
    _check_committed(cache, [])
    with cache.speculative_transaction((-1, 0)):
        for layer in cache.recurrent_layers:
            cache.recurrent_step(layer, data[:1], flaky)
            cache.recurrent_step(layer, data[1:], _step)
        cache.append_speculative(*_pair(cache, data))
    fail = True
    with pytest.raises(ArithmeticError, match="after native mutation"):
        cache.validate_accepted_path((0, 1), 0)
    assert cache.seq_len == 0 and cache.has_staged
    fail = False
    path = cache.validate_accepted_path((0,), 0)
    fail = True
    cache.commit_accepted_path(path, 0)
    _check_committed(cache, data[:1])


def test_only_one_state_matrix_survives_between_sibling_candidates():
    cache = _cache(paged=False)
    # Track native output matrices even when the native row is a view into one.
    refs = []
    rows = np.arange(14, dtype=np.float32).reshape(-1, 2)

    def provider(layer, state, row):
        assert sum(ref() is not None for ref in refs) <= 2
        state = tuple(x.copy() for x in state)
        refs.append(weakref.ref(state[-1]))
        return _step(layer, state, row)

    with cache.speculative_transaction([-1] * len(rows)):
        for layer in cache.recurrent_layers:
            cache.recurrent_step(layer, rows, provider)
        cache.append_speculative(None, None, count=len(rows))
    assert not any(ref() is not None for ref in refs)
    cache.commit_accepted_path((), 0)


def test_disjoint_ownership_bounded_admission_and_read_isolation():
    states = {1: _initial()}
    pages = PagedKVCache(1, 2, 2, 1, 2, max_bytes=4096, max_tree_nodes=2)
    required = HybridCacheManager.required_bytes(pages.allocated_bytes, 24, max_tree_nodes=2,
                                                 recurrent_layers=1, hidden_size=16, hidden_itemsize=2)
    assert required == pages.allocated_bytes + 4 * 24 + 2 * 16 * 2
    with pytest.raises(MemoryError, match="budget"):
        HybridCacheManager(pages, [0], states, hidden_size=16, max_bytes=required - 1)
    manager = HybridCacheManager(pages, [0], states, hidden_size=16, max_bytes=required)
    assert manager.reserved_bytes == required
    with pytest.raises(ValueError, match="disjoint"):
        HybridCacheManager(pages, [1], states)
    leaked = manager.recurrent_state(1)
    leaked[0][:] = 10
    states[1][1][:] = 5
    assert not any(x.any() for x in manager.recurrent_state(1))
    with pytest.raises(KeyError):
        manager.recurrent_state(0)
    with pytest.raises(KeyError):
        manager.read_layer(1)
    with pytest.raises(MemoryError):
        with manager.speculative_transaction((-1, -1, -1)):
            pass
    with pytest.raises(ValueError, match="parent"):
        with manager.speculative_transaction((-1, 1)):
            pass
    with manager.speculative_transaction(()):
        keys = np.zeros((1, 0, 1, 2), np.float16)
        manager.append_speculative(keys, keys)
    assert manager.has_staged and manager.staged_len == 0
    manager.commit_accepted_path((), 0)


def test_snapshot_restores_independent_state_arrays():
    states = {2: _initial()}
    snapshot = RecurrentStateSnapshot(states, get_backend())
    states[2][0][:] = 1
    first = snapshot.state_for(2)
    first[1][:] = 1
    assert snapshot.nbytes == 24
    assert not any(x.any() for x in snapshot.state_for(2))


def test_prefill_keeps_only_native_convolution_tail():
    cache = _cache(paged=False)
    inputs = np.ones((3, 2), np.float32)
    native_buffers = []

    def chunk(_layer, state, rows):
        # Model a native convolution returning a view of its final history.
        window = np.ones((len(rows) + 1, 2), np.float32)
        native_buffers.append(weakref.ref(window))
        return rows, (window[-1], state[1])

    with cache.prefill_transaction():
        for layer in cache.recurrent_layers:
            cache.recurrent_sequence(layer, inputs, chunk)
        cache.append(None, None, count=3)
    assert not any(ref() is not None for ref in native_buffers)
    assert all(cache.recurrent_state(layer)[0].tolist() == [1, 1] for layer in cache.recurrent_layers)


def test_tentative_prefill_discards_paged_kv_and_both_recurrent_states():
    cache = _cache()
    prefix = np.array([[2., -1.], [4., 2.], [-3., 7.]], np.float32)
    with cache.prefill_transaction():
        _append(cache, prefix)
    with cache.prefill_transaction(rollback=True):
        _append(cache, np.array([[12., -1.], [-15., 32.]], np.float32))
        assert cache.seq_len == 5
    _check_committed(cache, list(prefix))
    accepted = np.array([[3., 11.]], np.float32)
    with cache.prefill_transaction():
        _append(cache, accepted)
    _check_committed(cache, [*prefix, *accepted])
