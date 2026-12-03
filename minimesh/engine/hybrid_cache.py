"""Transactional paged attention and recurrent state for one hybrid PP shard."""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from operator import index
from threading import RLock

from minimesh.core.backend import get_backend
from minimesh.engine.paged_kv import PagedKVCache


def _natural(value, name):
    if isinstance(value, bool) or index(value) < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return index(value)


def _copy_tensor(be, value):
    # Gather one complete row. A reshape/contiguous view can otherwise pin a
    # much larger native convolution input or recurrent matrix backing buffer.
    return be.compact_copy(value)


def _copy_state(be, state):
    copied = tuple(_copy_tensor(be, value) for value in state)
    be.eval(*copied)
    return copied


class RecurrentStateSnapshot:
    """One frozen prefix per resident recurrent layer, including conv and matrix state.

    The snapshot captures all state components before verification. Mutable
    native calls always start from a private working copy. No prefix copy per tree node
    survives verification.
    """

    def __init__(self, states, backend):
        self._backend = backend
        self._states = {layer: _copy_state(backend, state) for layer, state in states.items()}

    def state_for(self, layer):
        """Restore an independent working state for a branch or accepted replay."""
        return _copy_state(self._backend, self._states[layer])

    @property
    def nbytes(self):
        return sum(value.nbytes for state in self._states.values() for value in state)


@dataclass
class _Tree:
    parents: tuple
    snapshot: RecurrentStateSnapshot
    inputs: dict = field(default_factory=dict)
    steps: dict = field(default_factory=dict)
    staged: bool = False
    prepared: tuple | None = None


class HybridCacheManager:
    """Only the rank's full-attention layers own pages and its linear layers own state.

    Layer IDs are absolute checkpoint indices. Native recurrent functions receive
    (layer_id, private_state_tuple, hidden_rows_or_row) and return (output, state).
    The new state passes to the cache. Its components must retain their shape and
    dtype. Native modules must keep no other mutable per-sequence state.
    """

    @staticmethod
    def required_bytes(paged_bytes, recurrent_state_bytes, *, max_tree_nodes,
                       recurrent_layers, hidden_size, hidden_itemsize=2):
        """Conservative durable and working cache reservation, excluding native kernel scratch.

        Price four local state banks (prefix, snapshot, workspace and result) and
        one input row per candidate per linear layer. No tree-size multiplier
        applies to the recurrent matrices. The optional transient native attention
        view and model activations belong in the surrounding governor's scratch.
        """
        sizes = [_natural(n, "cache dimension") for n in (paged_bytes, recurrent_state_bytes,
                 max_tree_nodes, recurrent_layers, hidden_size, hidden_itemsize)]
        paged, state, nodes, layers, hidden, item = sizes
        return paged + 4 * state + nodes * layers * hidden * item

    def __init__(self, paged_cache, attention_layers, recurrent_states, *, capacity=None,
                 max_tree_nodes=None, backend=None, hidden_size=None, hidden_itemsize=2, max_bytes=None):
        if paged_cache is not None and not isinstance(paged_cache, PagedKVCache):
            raise TypeError("paged_cache must be a PagedKVCache")
        self.paged_cache = paged_cache
        self.attention_layers = tuple(_natural(n, "attention layer") for n in attention_layers)
        self._page_index = {layer: i for i, layer in enumerate(self.attention_layers)}
        self.num_layers = len(self.attention_layers)
        states = {_natural(layer, "recurrent layer"): tuple(state) for layer, state in recurrent_states.items()}
        if (len(self._page_index) != self.num_layers or self._page_index.keys() & states.keys()
                or self.num_layers != (paged_cache.num_layers if paged_cache is not None else 0)
                or (not self.num_layers and not states)):
            raise ValueError("cache requires disjoint local layers and one page table per full-attention layer")
        if any(not state or any(not hasattr(x, "shape") or not hasattr(x, "nbytes") for x in state)
               for state in states.values()):
            raise ValueError("each recurrent layer requires a nonempty tuple of state tensors")
        self.recurrent_layers = tuple(sorted(states))
        self.backend = backend or (paged_cache.backend if paged_cache is not None else get_backend())
        self.num_kv_heads = paged_cache.num_kv_heads if paged_cache is not None else 0
        self.head_dim = paged_cache.head_dim if paged_cache is not None else 0
        self.quantize = paged_cache.quantize if paged_cache is not None else False
        self.block_size = paged_cache.block_size if paged_cache is not None else 0
        if paged_cache is not None:
            if (paged_cache.backend.name != self.backend.name or paged_cache.has_staged
                    or (capacity is not None and capacity != paged_cache.capacity)
                    or (max_tree_nodes is not None and max_tree_nodes != paged_cache.max_tree_nodes)):
                raise ValueError("hybrid cache and paged geometry, backend and stage status must agree")
            capacity, max_tree_nodes = paged_cache.capacity, paged_cache.max_tree_nodes
        if capacity is None or max_tree_nodes is None:
            raise ValueError("provide capacity and max_tree_nodes on a recurrent-only rank")
        self.capacity = _natural(capacity, "capacity")
        self.max_tree_nodes = _natural(max_tree_nodes, "max_tree_nodes")
        if not self.capacity or self.max_tree_nodes > self.capacity:
            raise ValueError("invalid hybrid cache capacity")
        self.hidden_size = None if hidden_size is None else _natural(hidden_size, "hidden_size")
        self.hidden_itemsize = _natural(hidden_itemsize, "hidden_itemsize")
        self.state_bytes = sum(v.nbytes for state in states.values() for v in state)
        if max_bytes is not None and states and not self.hidden_size:
            raise ValueError("budgeting recurrent replay requires a positive hidden_size")
        self.reserved_bytes = self.required_bytes(
            paged_cache.allocated_bytes if paged_cache is not None else 0, self.state_bytes,
            max_tree_nodes=self.max_tree_nodes, recurrent_layers=len(states),
            hidden_size=self.hidden_size or 0, hidden_itemsize=self.hidden_itemsize)
        if max_bytes is not None and self.reserved_bytes > _natural(max_bytes, "max_bytes"):
            raise MemoryError(f"hybrid cache needs {self.reserved_bytes} bytes, budget is {max_bytes}")
        self._states = {layer: _copy_state(self.backend, state) for layer, state in states.items()}
        self._length = paged_cache.seq_len if paged_cache is not None else 0
        self.round_lock = paged_cache.round_lock if paged_cache is not None else RLock()
        self._tree = None
        self._prefill = False
        self._next = {}

    @property
    def seq_len(self):
        with self.round_lock:
            return self._length

    @property
    def staged_len(self):
        with self.round_lock:
            return len(self._tree.parents) if self.has_staged else 0

    @property
    def has_staged(self):
        with self.round_lock:
            return self._tree is not None and self._tree.staged

    @property
    def is_speculating(self):
        return self._tree is not None

    @property
    def tree_parents(self):
        return None if self._tree is None else self._tree.parents

    @property
    def used_blocks(self):
        return self.paged_cache.used_blocks if self.paged_cache is not None else 0

    @property
    def free_blocks(self):
        return self.paged_cache.free_blocks if self.paged_cache is not None else 0

    def read_page(self, layer, *args, **kwargs):
        local = self._page_index[layer]
        return self.paged_cache.read_page(local, *args, **kwargs)

    def read_layer(self, layer, **kwargs):
        local = self._page_index[layer]
        return self.paged_cache.read_layer(local, **kwargs)

    def attention_kv(self, keys, values, position_ids):
        if self.paged_cache is None:
            raise ValueError("no full-attention layer on this shard")
        return self.paged_cache.attention_kv(keys, values, position_ids)

    def recurrent_state(self, layer):
        with self.round_lock:
            return _copy_state(self.backend, self._states[layer])

    @contextmanager
    def prefill_transaction(self, *, rollback=False):
        """Expose chunks with a savepoint for failed or tentative continuations."""
        with self.round_lock:
            if self._prefill or self.is_speculating:
                raise RuntimeError("finish the active cache transaction first")
            start, states = self._length, self._states
            self._prefill = True
            pages = self.paged_cache
            try:
                with pages.prefill_transaction(rollback=rollback) if pages is not None else nullcontext():
                    yield
                    if self._next:
                        raise RuntimeError("unpublished recurrent chunk at end of prefill")
            except BaseException:
                rollback = True
                raise
            finally:
                if rollback:
                    self._length, self._states = start, states
                self._next.clear()
                self._prefill = False

    def check_speculative_capacity(self, count):
        with self.round_lock:
            count = _natural(count, "tree size")
            if self.has_staged or self._prefill or (self._tree is not None and count != len(self._tree.parents)):
                raise RuntimeError("finish the active cache transaction first")
            if count > self.max_tree_nodes or count + self._length > self.capacity:
                raise MemoryError("speculative tree exceeds hybrid cache capacity")

    @contextmanager
    def speculative_transaction(self, parent_indices):
        with self.round_lock:
            if self.is_speculating or self._prefill:
                raise RuntimeError("finish the active cache transaction first")
            parents = []
            for value in parent_indices:
                parent = index(value)
                if len(parents) >= self.max_tree_nodes or self._length + len(parents) >= self.capacity:
                    raise MemoryError("speculative tree exceeds hybrid cache capacity")
                if isinstance(value, bool) or not -1 <= parent < len(parents):
                    raise ValueError("tree parent must be -1 or an earlier candidate")
                parents.append(parent)
            self._tree = _Tree(tuple(parents), RecurrentStateSnapshot(self._states, self.backend))
            try:
                yield
                if not self.has_staged:
                    raise RuntimeError("speculative forward did not stage its complete tree")
            except BaseException:
                if self.paged_cache is not None and self.paged_cache.has_staged:
                    self.paged_cache.commit_accepted_path((), self._length)
                self._tree = None
                raise

    def _transition(self, fn, layer, state, inputs):
        output, next_state = fn(layer, state, inputs)
        next_state = tuple(next_state)
        original = self._states[layer]
        if (len(next_state) != len(original) or
                any(v.shape != ref.shape or self.backend.dtype(v) != self.backend.dtype(ref)
                    for v, ref in zip(next_state, original))):
            raise ValueError(f"native recurrent state changed layout at layer {layer}")
        if output.shape != inputs.shape:
            raise ValueError(f"native recurrent output changed shape at layer {layer}")
        self.backend.eval(output, *next_state)
        return output, next_state

    def recurrent_sequence(self, layer, inputs, sequence_fn):
        """Run the native sequence kernel once for a committed prefill chunk."""
        with self.round_lock:
            if not self._prefill or layer in self._next:
                raise RuntimeError("one recurrent sequence per owned layer per prefill chunk")
            state = self.recurrent_state(layer)
            if inputs.ndim != 2 or inputs.shape[0] + self._length > self.capacity:
                raise ValueError("invalid recurrent sequence dimensions or length")
            output, state = self._transition(sequence_fn, layer, state, inputs)
            # Native cache entries can be short tail views into a full prefill
            # window. Keep compact owned arrays between chunks and rounds.
            self._next[layer] = (inputs.shape[0], _copy_state(self.backend, state))
            return output

    @staticmethod
    def _ancestry(parents, node):
        path = []
        while node != -1:
            path.append(node)
            node = parents[node]
        return reversed(path)

    def recurrent_step(self, layer, inputs, step_fn):
        """Evaluate speculative rows from their true ancestors, across chunk boundaries.

        Replay trades additional native steps on deep trees for constant matrix
        storage per layer. Evaluate each transition before dropping its previous
        state to avoid retaining a lazy graph per node.
        """
        with self.round_lock:
            tree = self._tree
            if tree is None or tree.staged:
                raise RuntimeError("recurrent_step requires an open speculative forward")
            if layer not in self._states:
                raise KeyError(layer)
            rows = tree.inputs.setdefault(layer, [])
            start = len(rows)
            n = inputs.shape[0]
            if inputs.ndim != 2 or start + n > len(tree.parents):
                raise ValueError("recurrent inputs exceed the staged tree geometry")
            if self.hidden_size is not None and (inputs.shape[1] != self.hidden_size or
                    inputs.nbytes > n * self.hidden_size * self.hidden_itemsize):
                raise ValueError("recurrent input exceeds reserved replay row layout")
            steps = tree.steps.setdefault(layer, [])
            steps.extend([step_fn] * n)
            stored = _copy_tensor(self.backend, inputs)
            self.backend.eval(stored)
            rows.extend(stored[i] for i in range(n))
            outputs = []
            for node in range(start, start + n):
                if node > start and tree.parents[node] == node - 1:
                    # Keep just the last working state for a consecutive chain.
                    path = (node,)
                else:
                    state = tree.snapshot.state_for(layer)
                    path = self._ancestry(tree.parents, node)
                for ancestor in path:
                    output, state = self._transition(steps[ancestor], layer, state, rows[ancestor])
                    if ancestor == node:
                        # A native output may be a view into a mutable working state.
                        row = _copy_tensor(self.backend, output)
                        self.backend.eval(row)
                        outputs.append(row)
                    del output
            return self.backend.stack(outputs) if outputs else inputs

    def _row_count(self, keys, values, count):
        if keys is None and values is None and self.paged_cache is None and count is not None:
            return _natural(count, "chunk length")
        if (keys is None or values is None or keys.shape != values.shape or len(keys.shape) != 4
                or keys.shape[0] != self.num_layers or (count is not None and count != keys.shape[1])):
            raise ValueError("expected matching K/V with one row per local full-attention layer")
        return keys.shape[1]

    def append(self, keys, values, *, count=None):
        with self.round_lock:
            if not self._prefill:
                raise RuntimeError("append must occur within prefill_transaction")
            n = self._row_count(keys, values, count)
            if self._length + n > self.capacity:
                raise MemoryError("committed chunk exceeds hybrid cache capacity")
            if self._states.keys() != self._next.keys() or any(size != n for size, _ in self._next.values()):
                raise ValueError("KV and recurrent layers must publish the same chunk")
            states = {layer: state for layer, (_, state) in self._next.items()}
            if self.paged_cache is not None:
                self.paged_cache.append(keys, values)
            self._states = states
            self._length += n
            self._next.clear()

    def append_speculative(self, keys, values, *, count=None):
        with self.round_lock:
            tree = self._tree
            if tree is None or tree.staged:
                raise RuntimeError("append_speculative requires an open speculative forward")
            n = self._row_count(keys, values, count)
            if n != len(tree.parents) or any(len(tree.inputs.get(l, ())) != n for l in self._states):
                raise ValueError("KV and recurrent layers must stage the complete tree")
            if self.paged_cache is not None:
                self.paged_cache.append_speculative(keys, values)
            tree.staged = True

    def validate_accepted_path(self, accepted_tree_indices, base_seq_len):
        with self.round_lock:
            tree = self._tree
            if not self.has_staged:
                raise RuntimeError("no staged speculative tree")
            if _natural(base_seq_len, "base_seq_len") != self._length:
                raise ValueError("base_seq_len differs from committed prefix")
            if tree.prepared is not None and accepted_tree_indices is tree.prepared[0]:
                return tree.prepared[0]
            path = []
            parent = -1
            for raw in accepted_tree_indices:
                node = _natural(raw, "tree index")
                if node >= len(tree.parents) or tree.parents[node] != parent:
                    raise ValueError("accepted indices must form a path from a tree root")
                path.append(node)
                parent = node
            if type(accepted_tree_indices) is tuple and all(type(i) is int for i in accepted_tree_indices):
                path = accepted_tree_indices
            else:
                path = tuple(path)
            if tree.prepared is not None and tree.prepared[0] == path:
                return tree.prepared[0]
            tree.prepared = None
            states = self._states
            if path:
                states = {}
                for layer in self._states:
                    state = tree.snapshot.state_for(layer)
                    for node in path:
                        state = self._transition(tree.steps[layer][node], layer, state, tree.inputs[layer][node])[1]
                    states[layer] = _copy_state(self.backend, state)
            if self.paged_cache is not None:
                path = self.paged_cache.validate_accepted_path(path, base_seq_len)
            tree.prepared = (path, states)
            return path

    def commit_accepted_path(self, accepted_tree_indices, base_seq_len):
        """Publish the prepared paged tail and recurrent state under one lock."""
        with self.round_lock:
            path = self.validate_accepted_path(accepted_tree_indices, base_seq_len)
            states = self._tree.prepared[1]
            if self.paged_cache is not None:
                self.paged_cache.commit_accepted_path(path, base_seq_len)
            self._states = states
            self._length += len(path)
            self._tree = None
