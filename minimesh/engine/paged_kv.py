"""Fixed-capacity paged KV for a single decoding sequence.

The pool uses mutable byte-addressable storage (host UMA on Apple Silicon).
Both backends copy evaluated records to this storage. Quantization and reads
use the selected array backend. No operation resizes a live cache tensor or
relies on in-place mutation of an immutable MLX array.

The budget covers the page arena, two fixed block-ID tables and an FP16
speculative overlay. Set max_tree_nodes to the maximum candidate count to
size the overlay separately from the context. The byte count excludes Python
control objects, model tensors, returned snapshots and single-record codec work.
"""

from array import array
from contextlib import contextmanager
from operator import index
from sys import maxsize
from threading import RLock

from minimesh.core.backend import get_backend


def _integer(value, name, minimum):
    try:
        result = index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if isinstance(value, bool) or result < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return result


def _pool_bytes(num_layers, num_blocks, block_size, num_kv_heads, head_dim, sink, quantize, tree):
    capacity = num_blocks * block_size
    fp = sink if quantize else capacity
    elements = num_kv_heads * head_dim
    arena = num_layers * 2 * (fp * 2 * elements + (capacity - fp) * (elements + 4 * num_kv_heads))
    overlay = num_layers * tree * 4 * elements
    tables = 2 * num_layers * num_blocks * array("q").itemsize
    return arena, overlay, arena + overlay + tables


class PagedKVCache:
    """One block table per layer, with num_blocks physical pages per layer.

    Inputs are (layers, tokens, KV heads, head dimension). The normal storage
    precision is FP16. With quantize=True each K and V vector after the sink
    has signed INT8 codes and one FP32 symmetric scale per head.
    """

    @staticmethod
    def required_bytes(num_layers, num_blocks, block_size, num_kv_heads, head_dim, *,
                       sink_tokens=0, quantize=False, max_tree_nodes=None):
        """Exact persistent allocation, including both block tables and the branch overlay."""
        dims = tuple(_integer(v, name, 1) for v, name in zip(
            (num_layers, num_blocks, block_size, num_kv_heads, head_dim),
            ("num_layers", "num_blocks", "block_size", "num_kv_heads", "head_dim")))
        capacity = dims[1] * dims[2]
        sink = _integer(sink_tokens, "sink_tokens", 0)
        tree = capacity if max_tree_nodes is None else _integer(max_tree_nodes, "max_tree_nodes", 0)
        if sink > capacity or tree > capacity:
            raise ValueError("sink and tree sizes must fit cache capacity")
        return _pool_bytes(*dims, sink, quantize, tree)[2]

    def __init__(self, num_layers, num_blocks, block_size, num_kv_heads, head_dim,
                 *, max_bytes, sink_tokens=0, quantize=False, max_tree_nodes=None,
                 backend=None, storage_dtype="float16"):
        if storage_dtype not in ("float16", "bfloat16"):
            raise ValueError("two-byte KV storage requires float16 or bfloat16")
        self.storage_dtype = storage_dtype
        self.num_layers = _integer(num_layers, "num_layers", 1)
        self.num_blocks = _integer(num_blocks, "num_blocks", 1)
        self.block_size = _integer(block_size, "block_size", 1)
        self.num_kv_heads = _integer(num_kv_heads, "num_kv_heads", 1)
        self.head_dim = _integer(head_dim, "head_dim", 1)
        self.capacity = self.num_blocks * self.block_size
        self.sink_tokens = _integer(sink_tokens, "sink_tokens", 0)
        self.max_tree_nodes = self.capacity if max_tree_nodes is None else _integer(
            max_tree_nodes, "max_tree_nodes", 0)
        if self.sink_tokens > self.capacity or self.max_tree_nodes > self.capacity:
            raise ValueError("sink and tree sizes must fit cache capacity")
        self.quantize = bool(quantize)
        self.max_bytes = _integer(max_bytes, "max_bytes", 0)
        self._shape = (self.num_kv_heads, self.head_dim)
        self._elements = self.num_kv_heads * self.head_dim
        self._fp_bytes = 2 * self._elements  # One K or V record.
        self._int_bytes = self._elements + 4 * self.num_kv_heads
        self._fp_slots = self.sink_tokens if self.quantize else self.capacity
        arena_bytes, overlay_bytes, self.allocated_bytes = _pool_bytes(
            self.num_layers, self.num_blocks, self.block_size, self.num_kv_heads, self.head_dim,
            self.sink_tokens, self.quantize, self.max_tree_nodes)
        self._layer_bytes = arena_bytes // self.num_layers
        block_count = self.num_layers * self.num_blocks
        if self.allocated_bytes > self.max_bytes:
            raise MemoryError(f"KV cache needs {self.allocated_bytes} bytes, budget is {self.max_bytes}")
        if self.allocated_bytes > maxsize:
            raise MemoryError("KV cache exceeds addressable memory")

        self.backend = backend if backend is not None else get_backend()
        self._arena = memoryview(bytearray(arena_bytes))
        self._overlay = memoryview(bytearray(overlay_bytes))
        self._tables = array("q", [-1]) * block_count
        self._free = array("q", [0]) * block_count
        for layer in range(self.num_layers):
            base = layer * self.num_blocks
            for page in range(self.num_blocks):
                self._free[base + page] = base + self.num_blocks - page - 1
        self._live_pages = 0
        self._seq_len = 0
        self._stage_size = None
        self._prepared_path = None
        self.round_lock = RLock()

    @property
    def seq_len(self):
        with self.round_lock:
            return self._seq_len

    @property
    def staged_len(self):
        with self.round_lock:
            return self._stage_size or 0

    @property
    def has_staged(self):
        with self.round_lock:
            return self._stage_size is not None

    @property
    def used_blocks(self):
        with self.round_lock:
            return len(self._tables) - self._tables.count(-1)

    @property
    def free_blocks(self):
        with self.round_lock:
            return len(self._free) - self._free.count(-1)

    @property
    def block_tables(self):
        with self.round_lock:
            return tuple(tuple(self._tables[l * self.num_blocks:l * self.num_blocks + self._live_pages])
                         for l in range(self.num_layers))

    def _resize_tables(self, length):
        """Pop or return tail pages on each layer's fixed-size free stack."""
        pages = (length + self.block_size - 1) // self.block_size
        growing = pages > self._live_pages
        pop, push = (self._free, self._tables) if growing else (self._tables, self._free)
        for page in range(min(pages, self._live_pages), max(pages, self._live_pages)):
            for layer in range(self.num_layers):
                slot = layer * self.num_blocks + page
                top = (layer + 1) * self.num_blocks - page - 1
                src, dst = (top, slot) if growing else (slot, top)
                push[dst] = pop[src]
                pop[src] = -1
        self._live_pages = pages

    def _record(self, layer, pos, count=1):
        """Consecutive records of one format within the same physical page."""
        page, offset = divmod(pos, self.block_size)
        page_id = self._tables[layer * self.num_blocks + page]
        slot = (page_id - layer * self.num_blocks) * self.block_size + offset
        fp = min(slot, self._fp_slots)
        start = layer * self._layer_bytes + 2 * (fp * self._fp_bytes + (slot - fp) * self._int_bytes)
        compressed = slot >= self._fp_slots
        field_size = self._int_bytes if compressed else self._fp_bytes
        return self._arena[start:start + count * 2 * field_size], compressed

    def _stage_record(self, layer, node):
        start = (layer * self.max_tree_nodes + node) * 2 * self._fp_bytes
        return self._overlay[start:start + 2 * self._fp_bytes]

    def _store(self, record, key, value, compressed):
        size = len(record) // 2
        for field, src in enumerate((key, value)):
            dst = record[field * size:(field + 1) * size]
            native = self.backend.cast(self.backend.array(src), self.storage_dtype)
            if compressed:
                scales, codes = self.backend.quantize_blocks(self.backend.cast(native, "float32"), 127)
                self.backend.store_bytes(dst[:self._elements], codes)
                self.backend.store_bytes(dst[self._elements:], scales)
            else:
                self.backend.store_bytes(dst, native)

    def _load(self, record, compressed):
        result = []
        size = len(record) // 2
        for field in range(2):
            src = record[field * size:(field + 1) * size]
            if compressed:
                codes = self.backend.from_bytes(src[:self._elements], self._shape, "int8")
                scales = self.backend.from_bytes(src[self._elements:], (self.num_kv_heads, 1), "float32")
                values = self.backend.cast(self.backend.dequantize_blocks(codes, scales), self.storage_dtype)
            else:
                values = self.backend.from_bytes(src, self._shape, self.storage_dtype)
            result.append(values)
        return tuple(result)

    def check_speculative_capacity(self, count):
        """Check the fixed overlay and page budgets before building a tree forward."""
        with self.round_lock:
            count = _integer(count, "candidate count", 0)
            if self._stage_size is not None:
                raise RuntimeError("finish the open speculative round before appending")
            if count > self.max_tree_nodes or self._seq_len + count > self.capacity:
                raise MemoryError("KV append exceeds fixed block or tree capacity")

    def _append(self, keys, values, speculative):
        with self.round_lock:
            if self.has_staged:
                raise RuntimeError("finish the open speculative round before appending")
            if (not hasattr(keys, "shape") or not hasattr(values, "shape")
                    or keys.shape != values.shape or len(keys.shape) != 4 or keys.shape[0] != self.num_layers
                    or tuple(keys.shape[2:]) != self._shape):
                raise ValueError("KV shape must be (layers, tokens, kv_heads, head_dim) for both tensors")
            count = keys.shape[1]
            end = self._seq_len + count
            if speculative:
                self.check_speculative_capacity(count)
            elif end > self.capacity:
                raise MemoryError("KV append exceeds fixed block or tree capacity")
            for tensor in (keys, values):
                # Inspect the dtype without transferring a host input to the device in full.
                if self.backend.dtype(self.backend.array(tensor[0, :0])) not in ("float16", "bfloat16", "float32"):
                    raise ValueError("KV entries must be float16, bfloat16 or float32")
            self._resize_tables(end)
            try:
                for layer in range(self.num_layers):
                    if not self.quantize and not speculative:
                        node = 0
                        while node < count:
                            pos = self._seq_len + node
                            take = min(count - node, self.block_size - pos % self.block_size)
                            record, _ = self._record(layer, pos, take)
                            pair = self.backend.stack((keys[layer, node:node+take],
                                                       values[layer, node:node+take]), axis=1)
                            self.backend.store_bytes(record, self.backend.cast(pair, self.storage_dtype))
                            node += take
                        continue
                    for node in range(count):
                        if speculative:
                            record, compressed = self._stage_record(layer, node), False
                        else:
                            record, compressed = self._record(layer, self._seq_len + node)
                        self._store(record, keys[layer, node], values[layer, node], compressed)
            except BaseException:
                self._resize_tables(self._seq_len)
                raise
            if speculative:
                self._stage_size = count
            else:
                self._seq_len = end

    def append(self, keys, values):
        """Append new committed tokens as a single all-layer transaction."""
        self._append(keys, values, False)

    @contextmanager
    def prefill_transaction(self, *, rollback=False):
        """Expose chunks transactionally. Discard a tentative continuation when requested."""
        with self.round_lock:
            if self.has_staged:
                raise RuntimeError("finish the speculative round before prefill")
            start = self._seq_len
            try:
                yield
            except BaseException:
                rollback = True
                raise
            finally:
                if rollback:
                    self._resize_tables(start)
                    self._seq_len = start

    def append_speculative(self, keys, values):
        """Reserve branch blocks and stage all candidates at original FP16 precision."""
        self._append(keys, values, True)

    def attention_kv(self, keys, values, position_ids):
        """Apply the sequential cache policy to one layer of candidate K/V in parallel.

        Supply (nodes, heads, dim) tensors and each node's logical position
        (prefix length + depth). Use the returned K/V for both ancestor and
        self attention when the sequential forward caches a token before
        attending to it. Stage the original tensors with append_speculative.
        """
        if (not hasattr(keys, "shape") or not hasattr(values, "shape") or len(keys.shape) != 3
                or keys.shape != values.shape or tuple(keys.shape[1:]) != self._shape
                or len(position_ids) != keys.shape[0]):
            raise ValueError("attention_kv requires one position per (nodes, heads, dim) K/V row")
        compressed = []
        for position in position_ids:
            pos = _integer(position, "position_id", 0)
            if pos >= self.capacity:
                raise ValueError("position_id exceeds cache capacity")
            compressed.append(self.quantize and pos >= self.sink_tokens)
        for field in (keys, values):
            if self.backend.dtype(self.backend.array(field[:0])) not in ("float16", "bfloat16", "float32"):
                raise ValueError("KV entries must be float16, bfloat16 or float32")
        return tuple(self.backend.kv_attention_values(field, compressed, self.storage_dtype) for field in (keys, values))

    def validate_accepted_path(self, accepted_tree_indices, base_seq_len):
        """Prepare a gather into unpublished tail slots. Reads still see the entire staged tree.

        Tree topology is validated by the verifier. Here indices must be strictly
        increasing in append order, and relative to the beginning of this round.
        Hold round_lock across prepare and commit to reserve this state.
        """
        with self.round_lock:
            if self._stage_size is None:
                raise RuntimeError("no open speculative round")
            if _integer(base_seq_len, "base_seq_len", 0) != self._seq_len:
                raise ValueError("base_seq_len differs from the committed prefix")
            if self._prepared_path is not None and accepted_tree_indices is self._prepared_path:
                return self._prepared_path
            if type(accepted_tree_indices) is tuple and len(accepted_tree_indices) > self._stage_size:
                raise ValueError("accepted path exceeds staged tree size")
            if type(accepted_tree_indices) is tuple and all(type(i) is int for i in accepted_tree_indices):
                path = accepted_tree_indices
            else:
                indices = []
                for i in accepted_tree_indices:
                    if len(indices) == self._stage_size:
                        raise ValueError("accepted path exceeds staged tree size")
                    indices.append(_integer(i, "tree index", 0))
                path = tuple(indices)
            if any(i < 0 or i >= self._stage_size for i in path) or any(a >= b for a, b in zip(path, path[1:])):
                raise ValueError("accepted tree indices must be in-range and strictly increasing")
            if self._prepared_path == path:
                return path
            # A failed replacement prepare invalidates the old plan. The prefix
            # and the FP16 overlay stay readable, so retry and abort are safe.
            self._prepared_path = None
            for layer in range(self.num_layers):
                for dest, node in enumerate(path, self._seq_len):
                    src = self._stage_record(layer, node)
                    dst, compressed = self._record(layer, dest)
                    if compressed:
                        keys, values = self._load(src, False)
                        self._store(dst, keys, values, True)
                    else:
                        dst[:] = src
            self._prepared_path = path
            return path

    def commit_accepted_path(self, accepted_tree_indices, base_seq_len):
        """Atomically publish prepared rows and return rejected tail pages on all layers."""
        with self.round_lock:
            path = self.validate_accepted_path(accepted_tree_indices, base_seq_len)
            end = self._seq_len + len(path)
            self._resize_tables(end)
            self._seq_len = end
            self._stage_size = None
            self._prepared_path = None

    def _read_rows(self, layer, start, count, output_rows):
        entries = []
        pos = start
        stop = start + count
        while pos < stop:
            if pos < self._seq_len and not self.quantize:
                rows = min(stop - pos, self._seq_len - pos, self.block_size - pos % self.block_size)
                data, _ = self._record(layer, pos, rows)
                pair = self.backend.from_bytes(data, (rows, 2, *self._shape), self.storage_dtype)
                entries.append((pair[:, 0], pair[:, 1]))
            else:
                rows = 1
                if pos < self._seq_len:
                    pair = self._load(*self._record(layer, pos))
                else:
                    pair = self._load(self._stage_record(layer, pos - self._seq_len), False)
                entries.append(tuple(field[None] for field in pair))
            pos += rows
        if count < output_rows:
            zero = self.backend.zeros((output_rows - count, *self._shape), self.storage_dtype)
            entries.append((zero, zero))
        if not entries:
            return tuple(self.backend.zeros((0, *self._shape), self.storage_dtype) for _ in range(2))
        result = tuple(self.backend.concatenate_tokens(fields, axis=0) for fields in zip(*entries))
        self.backend.eval(*result)
        return result

    def _check_layer(self, layer):
        layer = _integer(layer, "layer", 0)
        if layer >= self.num_layers:
            raise ValueError("layer outside cache")
        return layer

    def read_page(self, layer, logical_page, *, include_speculative=False):
        """Read K/V, valid_count for paged attention. Shape is always (block_size, heads, dim).

        This bounds decoded working storage to one page, independent of context
        length. The final partial page has zero padding after valid_count.
        """
        with self.round_lock:
            layer = self._check_layer(layer)
            start = _integer(logical_page, "logical_page", 0) * self.block_size
            length = self._seq_len + (self.staged_len if include_speculative else 0)
            if start >= length:
                raise IndexError("logical page outside visible KV")
            count = min(length - start, self.block_size)
            if count == self.block_size and start + count <= min(self._seq_len, self._fp_slots):
                # An ordinary FP16 page needs only one contiguous backend import.
                data, _ = self._record(layer, start, count)
                page = self.backend.from_bytes(data, (count, 2, *self._shape), self.storage_dtype)
                keys, values = page[:, 0], page[:, 1]
                self.backend.eval(keys, values)
                return keys, values, count
            keys, values = self._read_rows(layer, start, count, self.block_size)
            return keys, values, count

    def read_layer(self, layer, *, include_speculative=False):
        """Materialize independent full-layer FP16 snapshots for inspection or reference."""
        with self.round_lock:
            length = self._seq_len + (self.staged_len if include_speculative else 0)
            return self._read_rows(self._check_layer(layer), 0, length, length)
