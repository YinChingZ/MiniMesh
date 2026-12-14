"""The only runtime boundary that knows about NumPy and MLX."""

from __future__ import annotations

import os
from math import prod
from operator import index
from typing import Any

from sys import byteorder

import numpy as np

Array = Any
_F32 = np.finfo(np.float32)
# One representable step below the top scale keeps code * scale finite even
# when max_float32 / limit rounds upward.
_SCALE_MAX = {k: float(np.nextafter(np.float32(float(_F32.max) / k), np.float32(0)))
              for k in (7, 127)}


class ArrayBackend:
    """Common eager/lazy array operations. Dtype names are backend-independent."""

    name: str

    def peak_allocator_bytes(self):
        """Device allocator high-water mark where the backend exposes it."""
        return None

    def __init__(self, module):
        self._xp = module

    def array(self, value, dtype: str | None = None) -> Array:
        raise NotImplementedError

    thread_local_graphs = False

    def dtype(self, value: Array) -> str:
        dtype = value.dtype
        if isinstance(dtype, np.dtype):
            return dtype.name
        for name in ("bool_", "float16", "bfloat16", "float32", "float64", "int8", "int16", "int32", "int64",
                     "uint8", "uint16", "uint32", "uint64", "complex64"):
            if dtype == getattr(self._xp, name, None):
                return "bool" if name == "bool_" else name
        raise ValueError(f"unsupported tensor dtype {dtype}")

    def take(self, value, indices, *, axis):
        return self._xp.take(self.array(value), self.array(indices, "int32"), axis=axis)

    def host_view(self, value):
        """Finish a producer's lazy graph before handing its buffer to I/O."""
        self.eval(value)
        return np.asarray(value)

    def compact_copy(self, value):
        """Own only this tensor's extent, preserving an explicitly host-owned array."""
        if isinstance(value, np.ndarray):
            return value.copy()
        return self.take_rows(value.reshape(1, -1), (0,)).reshape(value.shape)

    def require_probability_wire_dtype(self, dtype: str) -> None:
        if dtype not in ("float16", "float32", self._probability_dtype):
            raise ValueError(f"{self.name} cannot verify a {dtype} proposal law at its wire precision")

    def probability_wire_array(self, value):
        """Preserve explicit source precision through the host/device conversion."""
        source_dtype = getattr(value, "dtype", None)
        if isinstance(source_dtype, np.dtype):
            dtype = source_dtype.name
        else:
            value = self.array(value)
            dtype = self.dtype(value)
        self.require_probability_wire_dtype(dtype)
        return self.array(value, dtype), dtype

    def cast(self, value: Array, dtype: str) -> Array:
        target = getattr(self._xp, dtype)
        return value if value.dtype == target else value.astype(target)

    def zeros(self, shape, dtype: str = "float32") -> Array:
        return self._xp.zeros(shape, dtype=getattr(self._xp, dtype))

    def add(self, a: Array, b: Array) -> Array:
        return self._xp.add(a, b)

    def subtract(self, a: Array, b: Array) -> Array:
        return self._xp.subtract(a, b)

    def matmul(self, a: Array, b: Array) -> Array:
        return self._xp.matmul(a, b)

    def relu(self, value: Array) -> Array:
        return self._xp.maximum(value, 0)

    def greedy_tokens(self, logits: Array) -> list[int]:
        """Materialize only selected token IDs from a [rows, vocabulary] tensor."""
        return self._xp.argmax(logits, axis=-1).tolist()

    def top2_logit_record(self, logits):
        """Use the greedy tie rule and return only two IDs and an FP32 margin."""
        xp = self._xp
        row = self.cast(logits.reshape(-1, logits.shape[-1])[-1], "float32")
        first = xp.argmax(row)
        second = xp.argmax(xp.where(xp.arange(row.shape[0]) == first, -xp.inf, row))
        ids = xp.stack((first, second))
        gap = xp.take(row, first) - xp.take(row, second)
        self.eval(ids, gap)
        return (*ids.tolist(), float(gap.item()))

    def logit_gap(self, logits):
        row = self.cast(logits.reshape(-1, logits.shape[-1])[-1], "float32")
        pair = self._xp.topk(row, 2).tolist()
        return abs(pair[0] - pair[1])

    def compare_logit_row(self, values, reference_bytes):
        """Compare a common-prefix row locally, retaining only scalar diagnostics."""
        row = np.asarray(self.host_view(self.cast(values, "float32"))).reshape(-1)
        ref = np.frombuffer(reference_bytes, dtype="<f4")
        if row.shape != ref.shape or not np.isfinite(row).all() or not np.isfinite(ref).all():
            raise ValueError("nonfinite or incompatible oracle logit row")

        def top_two(x):
            first = int(np.argmax(x))
            rest = x.copy()
            rest[first] = -np.inf
            second = int(np.argmax(rest))
            return dict(ids=[first, second], values=[float(x[first]), float(x[second])],
                        gap=float(x[first] - x[second]))

        from hashlib import sha256
        diff = np.abs(row - ref)
        peak = int(np.argmax(diff))
        return dict(reference=top_two(ref), target=top_two(row),
                    target_sha256=sha256(row.tobytes()).hexdigest(),
                    reference_sha256=sha256(reference_bytes).hexdigest(),
                    max_abs_id=peak, logits_at_max=[float(ref[peak]), float(row[peak])],
                    max_abs=float(diff.max()), mean_abs=float(diff.mean(dtype=np.float64)),
                    vocab=row.size)

    def top1_probability(self, logits):
        """Top-1 softmax mass from a single draft row, reduced on device in FP32."""
        if logits.ndim != 2 or logits.shape[0] != 1 or not logits.shape[1]:
            raise ValueError("one nonempty logit row required for confidence")
        xp = self._xp
        row = self.cast(logits, "float32")
        return 1.0 / xp.sum(xp.exp(row - xp.max(row)))

    def greedy_token_bytes(self, logits):
        """Little-endian token ID for the single-row greedy PP reply."""
        if logits.ndim != 2 or logits.shape[0] != 1:
            raise ValueError("one logit row required for greedy feedback")
        return self.greedy_chain_bytes(logits)

    def greedy_chain_bytes(self, logits):
        """A contiguous little-endian uint32 for each verification row."""
        if logits.ndim != 2 or not logits.shape[0]:
            raise ValueError("expected nonempty [rows, vocabulary] logits")
        token = self._xp.argmax(logits, axis=-1).astype(self._xp.uint32)
        if byteorder == "little":
            return token.view(self._xp.uint8)
        return ((token[:, None] >> self.array((0, 8, 16, 24), "uint32")) & 255).astype(self._xp.uint8).reshape(-1)

    def point_mass_rows(self, tokens, vocab):
        """Deterministic categorical laws, including a correctly shaped empty table."""
        ids = self.array(tokens, "int32").reshape(-1, 1)
        return self.cast(ids == self._xp.arange(vocab)[None, :], "float32")

    def topk_router(self, logits, top_k, normalize):
        """Return expert IDs and softmax gates in descending logit order, ties by ID."""
        xp = self._xp
        if logits.ndim < 1 or not 1 <= top_k <= logits.shape[-1]:
            raise ValueError("top_k must fit the router's expert axis")
        shape = (*logits.shape[:-1], top_k)
        if not logits.size:
            return self.zeros(shape, "int32"), self.zeros(shape)
        scores = self.cast(logits, "float32")
        if not xp.all(xp.isfinite(scores)).item():
            raise ValueError("router logits must be finite")
        mass = xp.exp(scores - xp.max(scores, axis=-1, keepdims=True))
        probabilities = mass / xp.sum(mass, axis=-1, keepdims=True)
        remaining = scores
        experts = xp.arange(logits.shape[-1])
        selected = []
        for _ in range(top_k):
            choice = xp.argmax(remaining, axis=-1)
            selected.append(choice)
            remaining = xp.where(experts == choice[..., None], -float("inf"), remaining)
        ids = self.cast(xp.stack(selected, axis=-1), "int32")
        gates = xp.take_along_axis(probabilities, ids, axis=-1)
        if normalize:
            gates = gates / xp.sum(gates, axis=-1, keepdims=True)
        return ids, gates

    def dense_linear(self, hidden, weight, *, scales=None, offsets=None, quantization=None):
        """HF [out, in] linear. MLX dispatches packed affine weights to its native kernel."""
        if quantization is None:
            return self.cast(hidden, "float32") @ self.cast(weight, "float32").T
        group_size, bits = quantization
        return self.quantized_linear(hidden, weight, scales, offsets, group_size, bits)

    def quantized_linear(self, x, weight, scales, biases, group_size, bits):
        """Multiply [..., in] by an affine U32-packed [out, packed_in] projection.

        Scales and additive affine biases have shape [out, in / group_size].
        Output is FP32. MLX uses its native packed kernel, while NumPy bounds
        the sizes of the FP32 coefficient tiles used by the CPU reference.
        """
        group_size, bits = index(group_size), index(bits)
        if group_size < 1 or bits not in (2, 3, 4, 5, 6, 8):
            raise ValueError("invalid packed projection group size or bit width")
        if (weight.ndim != 2 or weight.dtype != self._xp.uint32 or min(weight.shape) < 1
                or scales.ndim != 2 or scales.shape != biases.shape or scales.dtype != biases.dtype
                or scales.shape[0] != weight.shape[0]):
            raise ValueError("packed weight and affine sidecars have incompatible shapes or dtypes")
        floats = tuple(getattr(self._xp, dt, None) for dt in ("float16", "bfloat16", "float32"))
        width = scales.shape[1] * group_size
        if (x.ndim < 1 or x.shape[-1] != width or x.dtype not in floats or scales.dtype not in floats
                or weight.shape[1] * 32 != width * bits):
            raise ValueError("activation or packed input width disagrees with the affine group layout")
        shape = (*x.shape[:-1], weight.shape[0])
        if x.size == 0:
            return self.zeros(shape)
        rows = self.cast(x, "float32").reshape(-1, width)
        return self._affine_matmul(rows, weight, scales, biases, group_size, bits).reshape(shape)

    def dense_embedding(self, token_ids, weight, *, scales=None, offsets=None, quantization=None):
        indices = self.array(token_ids, "int32")
        rows = self.take(weight, indices, axis=0)
        if quantization is None:
            return self.cast(rows, "float32")
        group_size, bits = quantization
        return self._affine_rows(rows, self.take(scales, indices, axis=0),
                                 self.take(offsets, indices, axis=0), group_size, bits)

    def rms_norm(self, hidden, gamma, epsilon, *, add_unit_offset=False):
        xp = self._xp
        values = self.cast(hidden, "float32")
        gain = self.cast(gamma, "float32")
        if add_unit_offset:
            gain = gain + 1
        return values / xp.sqrt(xp.mean(values * values, axis=-1, keepdims=True) + epsilon) * gain

    def rope_factors(self, positions, inv_freq, amplitude):
        angles = self.array(positions, "float32")[:, None] * self.array(inv_freq, "float32")[None, :]
        return (self._xp.cos(angles) * amplitude)[:, None, :], (self._xp.sin(angles) * amplitude)[:, None, :]

    def rotary(self, value, cos, sin):
        """Half-split (non-interleaved) Qwen rotation."""
        half = value.shape[-1] // 2
        left, right = value[..., :half], value[..., half:]
        return self._xp.concatenate((left * cos - right * sin, right * cos + left * sin), axis=-1)

    def sigmoid(self, values):
        z = self._xp.exp(-self._xp.abs(values))
        return self._xp.where(values >= 0, 1 / (1 + z), z / (1 + z))

    def swiglu(self, gate, up):
        return (gate * self.sigmoid(gate)) * up

    def dense_causal_mask(self, positions, key_positions):
        query = self.array(positions, "int32")[:, None]
        return query >= self.array(tuple(key_positions), "int32")[None, :]

    def dense_window_mask(self, mask, positions, key_positions, window):
        query = self.array(positions, "int32")[:, None]
        return mask & (self.array(tuple(key_positions), "int32")[None, :] > query - window)

    def validate_dense_mask(self, mask, shape):
        mask = self.array(mask)
        if mask.shape != shape or mask.dtype != self._xp.bool_:
            raise ValueError(f"expected a boolean attention mask of shape {shape}")
        return mask

    def mask_matches(self, actual, expected):
        return bool(self._xp.all(actual == expected).item())

    def candidate_parents(self, mask, prefix_len):
        """Recover the last visible predecessor per node without copying the prefix mask to host."""
        rows = mask.shape[0]
        if not rows:
            return ()
        if prefix_len and not self.mask_matches(mask[:, :prefix_len], True):
            raise ValueError("a speculative branch must see the complete committed prefix")
        indices = self._xp.arange(rows, dtype=self._xp.int32)
        prior = mask[:, prefix_len:] & (indices[None, :] < indices[:, None])
        return tuple(self._xp.max(self._xp.where(prior, indices[None, :], -1), axis=1).tolist())

    def paged_attention(self, query, tiles, kv_indices):
        """Streaming FP32 softmax over (keys, values, visibility) tiles. Memory per tile."""
        xp = self._xp
        rows, heads, dim = query.shape
        q = self.cast(query, "float32").transpose(1, 0, 2) * (dim ** -0.5)
        groups = self.array(kv_indices, "int32")
        maximum = xp.full((heads, rows, 1), -float("inf"), dtype=xp.float32)
        mass = self.zeros((heads, rows, 1))
        numerator = self.zeros((heads, rows, dim))
        for keys, values, visible in tiles:
            k = self.cast(self.take(keys, groups, axis=1), "float32").transpose(1, 2, 0)
            v = self.cast(self.take(values, groups, axis=1), "float32").transpose(1, 0, 2)
            scores = xp.where(visible[None, :, :], q @ k, -float("inf"))
            next_max = xp.maximum(maximum, xp.max(scores, axis=-1, keepdims=True))
            # A query may have no ancestors in this particular tile.
            baseline = xp.where(xp.isfinite(next_max), next_max, 0)
            old = xp.exp(maximum - baseline)
            probabilities = xp.exp(scores - baseline)
            numerator = old * numerator + probabilities @ v
            mass = old * mass + xp.sum(probabilities, axis=-1, keepdims=True)
            maximum = next_max
            # Release each prior MLX graph/page before decoding the next page.
            self.eval(numerator, mass, maximum)
        if not xp.all(mass > 0).item():
            raise ValueError("each attention query needs at least one visible key")
        return (numerator / mass).transpose(1, 0, 2).reshape(rows, heads * dim)

    def concatenate_tokens(self, arrays, *, axis=1):
        """Join token chunks of a layer-major KV tensor or row-major activations."""
        return self._xp.concatenate(tuple(self.array(array) for array in arrays), axis=axis)

    def prepare_moe_inputs(self, hidden_states, expert_ids, router_weights, num_experts):
        """Flatten token axes while preserving top-k slot order and hidden precision.

        Expert IDs become host routing metadata. Hidden states and mixing weights
        stay on the active compute backend.
        """
        xp = self._xp
        if isinstance(num_experts, (bool, np.bool_)):
            raise ValueError("num_experts must be a positive integer")
        try:
            experts = index(num_experts)
        except TypeError as exc:
            raise ValueError("num_experts must be a positive integer") from exc
        if experts < 1:
            raise ValueError("num_experts must be a positive integer")
        hidden = self.array(hidden_states)
        if hidden.ndim < 1 or hidden.shape[-1] < 1 or self.dtype(hidden) not in ("float16", "float32", "bfloat16"):
            raise ValueError("hidden states require a positive feature width and floating activation dtype")
        ids = np.asarray(expert_ids)
        weights = self.array(router_weights)
        if (ids.ndim != hidden.ndim or ids.shape[:-1] != hidden.shape[:-1]
                or weights.shape != ids.shape or not 1 <= ids.shape[-1] <= experts):
            raise ValueError("expert IDs and router weights must match token axes with 1 <= top_k <= num_experts")
        if ids.dtype.kind not in "iu" or (ids.size and (int(ids.min()) < 0 or int(ids.max()) >= experts)):
            raise ValueError("expert IDs must be integers in [0, num_experts)")
        numeric_types = ("float16", "float32", "float64", "bfloat16",
                         "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64")
        if weights.dtype not in tuple(getattr(xp, name, None) for name in numeric_types):
            raise ValueError("router weights must be real numbers")
        with np.errstate(over="ignore"):
            weights32 = self.cast(weights, "float32")
        count = prod(hidden.shape[:-1])
        if count:
            valid = xp.all(xp.isfinite(hidden)) & xp.all(weights >= 0) & xp.all(xp.isfinite(weights32))
            if not valid.item():
                raise ValueError("hidden states must be finite and router weights finite and nonnegative in FP32")
        return (hidden.reshape(count, hidden.shape[-1]), ids.reshape(-1).tolist(),
                weights32.reshape(count, ids.shape[-1]))

    def take_rows(self, array: Array, indices) -> Array:
        """Gather rows in caller order, including repeated token assignments."""
        if array.ndim != 2:
            raise ValueError("row gather requires a matrix")
        indices = np.asarray(indices)
        if indices.ndim != 1:
            raise ValueError("row indices must form a vector")
        if indices.size == 0:
            return array[:0]
        if indices.dtype.kind not in "iu" or int(indices.min()) < 0 or int(indices.max()) >= array.shape[0]:
            raise ValueError("row indices must be valid nonnegative integers")
        return self.take(array, indices, axis=0)

    def concatenate_rows(self, values) -> Array:
        parts = tuple(values)
        if not parts:
            raise ValueError("at least one row matrix is required")
        first = parts[0]
        dtype = self.dtype(first)
        if first.ndim != 2 or any(p.ndim != 2 or p.shape[1] != first.shape[1] or self.dtype(p) != dtype
                                  for p in parts):
            raise ValueError("row matrices must have matching feature width and dtype")
        nonempty = [self.array(p) for p in parts if p.shape[0]]
        if len(nonempty) < 2:
            return nonempty[0] if nonempty else self.array(first)
        return self._xp.concatenate(nonempty, axis=0)

    def validate_moe_output(self, value, rows: int, width: int, dtype: str) -> Array:
        """Snapshot a local expert's result in the wire dtype before it reuses its scratch."""
        xp = self._xp
        result = self.array(value)
        floating = tuple(getattr(xp, name, None) for name in ("float16", "float32", "float64", "bfloat16"))
        if result.shape != (rows, width) or result.dtype not in floating:
            raise ValueError("expert output must be a floating matrix matching the input batch and width")
        if dtype not in ("float16", "float32", "bfloat16"):
            raise ValueError("expert output requires a floating activation wire dtype")
        with np.errstate(over="ignore"):
            # np.array owns fresh storage; mx.array retains the immutable graph value.
            result = xp.array(result, dtype=getattr(xp, dtype))
        self.eval(result)
        if result.size and not xp.all(xp.isfinite(result)).item():
            raise ValueError("expert output must be finite in the activation dtype")
        return result

    def combine_moe(self, returned_packed_2d, inverse_order_list, weights_2d, output_shape, dtype):
        """Restore token/slot order and sum slot products in FP32 from left to right."""
        packed = returned_packed_2d
        shape = tuple(output_shape)
        if weights_2d.ndim != 2 or not shape:
            raise ValueError("MoE combine requires token/slot weights and a hidden output shape")
        count, top_k = weights_2d.shape
        if (top_k < 1 or shape[-1] < 1 or prod(shape[:-1]) != count or packed.shape != (count * top_k, shape[-1])
                or len(inverse_order_list) != count * top_k):
            raise ValueError("packed expert rows, route slots and output shape disagree")
        if dtype == "bfloat16":
            slots = self.take_rows(packed, inverse_order_list).reshape(count, top_k, shape[-1])
            return (slots * self.cast(weights_2d, dtype)[..., None]).sum(axis=1).reshape(shape)
        if dtype not in ("float16", "float32"):
            raise ValueError("MoE output requires the original floating activation dtype")
        gathered = self.take_rows(packed, inverse_order_list)
        slots = self.cast(gathered, "float32").reshape(count, top_k, shape[-1])
        weights = self.cast(weights_2d, "float32")
        total = slots[:, 0, :] * weights[:, 0, None]
        for slot in range(1, top_k):
            total = total + slots[:, slot, :] * weights[:, slot, None]
        result = self.cast(total, dtype).reshape(shape)
        self.eval(result)
        return result

    def stack(self, values, axis: int = 0) -> Array:
        return self._xp.stack(values, axis=axis)

    def native_conv_weight(self, weight):
        """Convert depthwise Conv1d [channels, 1, kernel] to [channels, kernel, 1]."""
        return weight.swapaxes(1, 2)

    def native_kv_rows(self, tensor):
        """View a single native KV batch [1, heads, time, dim] as paged rows."""
        if tensor.ndim != 4 or tensor.shape[0] != 1:
            raise ValueError("native attention expects a single sequence")
        return tensor[0].transpose(1, 0, 2)

    def native_kv_window(self, prefix, rows, like):
        # SDPA consumes the projection's native dtype; persistent pages use FP16.
        values = rows if prefix is None or not prefix.shape[0] else self._xp.concatenate((prefix, rows), axis=0)
        return values.astype(like.dtype).transpose(1, 0, 2)[None]

    def store_bytes(self, destination: memoryview, value: Array) -> None:
        """Copy evaluated native values into caller-owned fixed UMA storage."""
        self.eval(value)
        host = np.asarray(value)
        contiguous = np.ascontiguousarray(host, dtype=host.dtype.newbyteorder("<"))
        destination[:] = memoryview(contiguous).cast("B")

    def eval(self, *arrays: Array) -> None:
        """Materialize outstanding operations. NumPy evaluates eagerly."""

    def to_bytes(self, value: Array, dtype: str) -> bytes:
        """Materialize a contiguous, little-endian host buffer."""
        self.eval(value)
        return np.asarray(value, dtype=np.dtype(dtype).newbyteorder("<")).tobytes(order="C")

    def from_bytes(self, data, shape, dtype: str) -> Array:
        host = np.frombuffer(data, dtype=np.dtype(dtype).newbyteorder("<")).reshape(shape)
        return self.array(host, dtype)

    def checkpoint_from_bytes(self, data: bytearray, shape, dtype: str) -> Array:
        """Adopt a local weight slice. Packed words stay packed through loading."""
        if dtype == "bfloat16":
            bits = np.frombuffer(data, dtype="<u2").reshape(shape)
            if self.name == "numpy":
                return (bits.astype(np.uint32) << 16).view(np.float32)
            return self.array(bits, "uint16").view(self._xp.bfloat16)
        host = np.frombuffer(data, dtype=np.dtype(dtype).newbyteorder("<")).reshape(shape)
        if self.name == "numpy":
            return self.array(host)
        return self.array(host, "bool_" if dtype == "bool" else dtype)

    def pad_width(self, rows: Array, width: int) -> Array:
        if width == rows.shape[-1]:
            return rows
        padding = self.zeros((*rows.shape[:-1], width - rows.shape[-1]), self.dtype(rows))
        return self._xp.concatenate((rows, padding), axis=-1)

    def quantize_blocks(self, blocks: Array, limit: int) -> tuple[Array, Array]:
        """One symmetric FP32 scale per last-axis block, round-to-nearest-even."""
        xp = self._xp
        if not xp.all(xp.isfinite(blocks)).item():
            raise ValueError("integer wire modes require finite activations")
        return self._block_codes(blocks, limit)

    def _block_codes(self, blocks, limit):
        xp = self._xp
        peaks = xp.max(xp.abs(blocks), axis=-1, keepdims=True)
        scales = xp.clip(peaks / limit, float(_F32.smallest_subnormal), _SCALE_MAX[limit])
        scales = xp.where(peaks == 0, xp.ones_like(scales), scales)
        codes = xp.clip(xp.round(blocks / scales), -limit, limit)
        return scales, self.cast(codes, "int8")

    def dequantize_blocks(self, codes: Array, scales: Array) -> Array:
        return self.cast(codes, "float32") * scales

    def kv_attention_values(self, value, compressed_rows, dtype="float16"):
        """Represent each candidate as it would be read from its committed KV slot."""
        native = self.cast(self.array(value), dtype)
        if not any(compressed_rows):
            return native
        mask = self.array(compressed_rows, "bool_").reshape(-1, 1, 1)
        # Exclude exact FP16 sinks from the finite INT8 input requirement.
        blocks = self._xp.where(mask, self.cast(native, "float32"), 0.0)
        scales, codes = self.quantize_blocks(blocks, 127)
        rounded = self.cast(self.dequantize_blocks(codes, scales), dtype)
        return self._xp.where(mask, rounded, native)

    def pack_nibbles(self, codes: Array) -> Array:
        flat = self.cast(codes.reshape(-1), "uint8") & 15
        flat = self.pad_width(flat, flat.size + flat.size % 2)
        return flat[::2] | (flat[1::2] << 4)

    def unpack_nibbles(self, packed: Array, count: int) -> Array:
        halves = self._xp.stack((packed & 15, packed >> 4), axis=-1).reshape(-1)[:count]
        return self.cast(halves ^ 8, "int8") - 8


    def tree_attention_mask_from_intervals(self, prefix_len, starts, ends):
        """Materialize ancestor visibility from DFS subtree intervals."""
        start = self.array(starts, "int32")
        end = self.array(ends, "int32")
        visible = (start[None, :] <= start[:, None]) & (start[:, None] < end[None, :])
        if prefix_len == 0:
            return visible
        prefix = self._xp.ones((len(starts), prefix_len), dtype=self._xp.bool_)
        return self._xp.concatenate((prefix, visible), axis=1)

    _probability_dtype = "float32"

    def probability_rows(self, values, count, width=None):
        """Validate stochastic rows and remove floating-point summation drift."""
        xp = self._xp
        if getattr(values, "dtype", None) is None:
            values = self.array(values)
        half_input = values.dtype == xp.float16 or values.dtype == np.dtype("float16")
        tolerance = 1e-3 if half_input else 1e-5
        rows = self.array(values, self._probability_dtype)
        if count == 0 and rows.shape == (0,) and width is not None:
            rows = rows.reshape(0, width)
        if (rows.ndim != 2 or rows.shape[0] != count or rows.shape[1] == 0
                or (width is not None and rows.shape[1] != width)):
            raise ValueError("probability table has incompatible node or vocabulary dimensions")
        if count:
            totals = xp.sum(rows, axis=1, keepdims=True)
            # Include the rounding of an entire FP16 softmax row. Both draft
            # drawing and verification normalize in the backend's probability dtype.
            valid = xp.all(xp.isfinite(rows) & (rows >= 0)) & xp.all(xp.abs(totals - 1) <= tolerance)
            if not valid.item():
                raise ValueError("probabilities must be finite, nonnegative and sum to one per row")
            return rows / totals
        return rows

    def prepare_draft_row(self, values, width):
        raw = self.array(values)
        if raw.shape != (width,):
            raise ValueError("draft callback must return one vocabulary vector")
        # Store a canonical row independent of the callback's writable scratch.
        # Sampling uses the same normalization the verifier applies on receipt.
        stored = self.probability_rows(raw[None, :], 1, width)
        law = stored / self._xp.sum(stored, axis=1, keepdims=True)
        return stored[0], law[0]

    def observed_proposals_supported(self, rows, tokens):
        if not tokens:
            return True
        indices = self.array(tokens, "int32")
        return self._xp.all(rows[self._xp.arange(len(tokens)), indices] > 0).item()

    def positive_residual(self, target, proposal):
        remaining = self._xp.maximum(target - proposal, 0)
        mass = self._xp.sum(remaining)
        if mass.item() <= 0:
            raise ArithmeticError("rejected proposal has no residual probability mass")
        return remaining / mass

    def categorical_index(self, probabilities, uniform):
        # Search from the nearer end. In particular, a small final token mass
        # is preserved even when adding it to the preceding CDF would round to 1.
        xp = self._xp
        mass = float(xp.sum(probabilities).item())
        if uniform < 0.5:
            cdf = xp.cumsum(probabilities)
            return int(xp.sum(cdf <= uniform * mass).item())
        survival = xp.cumsum(probabilities[::-1])
        skipped = int(xp.sum(survival < (1 - uniform) * mass).item())
        return probabilities.shape[0] - 1 - skipped


class NumpyBackend(ArrayBackend):
    name = "numpy"
    _probability_dtype = "float64"

    def __init__(self):
        super().__init__(np)

    def _affine_rows(self, weight, scales, offsets, group_size, bits):
        """Decode MLX's little-endian packed bit stream, including straddling codes."""
        width = scales.shape[1] * group_size
        bit = np.arange(width, dtype=np.int64) * bits
        word, shift = bit // 32, (bit % 32).astype(np.uint32)
        codes = weight[:, word] >> shift
        crosses = shift + bits > 32
        if crosses.any():
            codes[:, crosses] |= weight[:, word[crosses] + 1] << (32 - shift[crosses])
        codes &= (1 << bits) - 1
        grouped = codes.astype(np.float32).reshape(weight.shape[0], scales.shape[1], group_size)
        return (grouped * scales.astype(np.float32)[:, :, None]
                + offsets.astype(np.float32)[:, :, None]).reshape(weight.shape[0], width)

    def _affine_matmul(self, hidden, weight, scales, offsets, group_size, bits):
        output = np.empty((hidden.shape[0], weight.shape[0]), dtype=np.float32)
        # Bound decoded scratch on the CPU reference even for a full vocabulary head.
        tile = max(1, (1 << 18) // hidden.shape[-1])
        for start in range(0, weight.shape[0], tile):
            part = slice(start, start + tile)
            decoded = self._affine_rows(weight[part], scales[part], offsets[part], group_size, bits)
            output[:, part] = hidden @ decoded.T
        return output

    def array(self, value, dtype: str | None = None) -> Array:
        result = np.asarray(value, dtype=dtype)
        if not result.dtype.isnative:
            result = result.astype(result.dtype.newbyteorder("="))
        return result

    def from_bytes(self, data, shape, dtype: str) -> Array:
        # Received activations own writable storage regardless of the frame's lifetime.
        return super().from_bytes(data, shape, dtype).copy()


# MLX 0.32.2 affine_qmv_fast reduces two packed words per SIMD lane. Sharing
# each weight load across Rows preserves those per-row sums on Apple Silicon.
_CHAIN_QMV = """
    const uint row = thread_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    constexpr int chunk = 64 / Bits;
    float result[Rows] = {};
    for (uint k = lane * chunk; k < Width; k += 32 * chunk) {
        const uint2 words = ((device const uint2*)weight)[(row * Width + k) / chunk];
        const float scale = scales[(row * Width + k) / Group];
        const float bias = biases[(row * Width + k) / Group];
        for (int t = 0; t < Rows; t++) {
            auto input = x + t * Width + k;
            float sum = 0, dot = 0;
            if constexpr (Bits == 8) {
                for (int j = 0; j < 8; j++) {
                    float value = input[j];
                    uint word = j < 4 ? words.x : words.y;
                    sum += value;
                    dot += value * ((word >> (8 * (j % 4))) & 255);
                }
            } else {
                for (int j = 0; j < 16; j += 4) {
                    uint word = j < 8 ? words.x : words.y;
                    uint packed = (word >> (4 * (j % 8))) & 65535;
                    sum += input[j] + input[j+1] + input[j+2] + input[j+3];
                    dot += float(input[j]) * (packed & 15)
                         + (float(input[j+1]) / 16.f) * (packed & 240)
                         + (float(input[j+2]) / 256.f) * (packed & 3840)
                         + (float(input[j+3]) / 4096.f) * (packed & 61440);
                }
            }
            result[t] += scale * dot + sum * bias;
        }
    }
    for (int t = 0; t < Rows; t++) {
        float value = simd_sum(result[t]);
        if (lane == 0) y[t * Out + row] = static_cast<T>(value);
    }
"""


class MLXBackend(ArrayBackend):
    name = "mlx"
    thread_local_graphs = True

    def greedy_token(self, logits):
        return int(self._xp.argmax(logits, axis=-1).item())

    def save_decode_logits(self, path, first, last, all_logits=None):
        mx = self._xp
        tensors = {"first": first.astype(mx.float32), "last": last.astype(mx.float32)}
        if all_logits is not None:
            tensors["all"] = mx.concatenate(all_logits, axis=1).astype(mx.float32)
        mx.save_safetensors(str(path), tensors)

    def release_allocator(self):
        """Drain Metal work and release the process-local cache at rank teardown."""
        self._xp.synchronize()
        self._xp.clear_cache()
        return self._xp.get_active_memory() + self._xp.get_cache_memory()

    def peak_allocator_bytes(self):
        read_peak = getattr(self._xp, "get_peak_memory", None)
        if read_peak is None:
            read_peak = getattr(getattr(self._xp, "metal", None), "get_peak_memory", None)
        if read_peak is None:
            return None
        try:
            return int(read_peak())
        except (RuntimeError, OSError):
            return None

    def bf16_wire_view(self, value):
        if self.dtype(value) != "bfloat16" or byteorder != "little":
            raise ValueError("dedicated BF16 transport needs native little-endian BF16")
        view = memoryview(value)
        if not view.c_contiguous:
            value = self._xp.contiguous(value)
            self.eval(value)
            view = memoryview(value)
        return view.cast("B")

    def sum_bf16_pair(self, a, b):
        # Both partials are evaluated and host-visible at the wire boundary.
        # Keep this small reduction on the CPU stream of the selected MLX backend.
        mx = self._xp
        left = a.astype(mx.float32, stream=mx.cpu)
        right = b.astype(mx.float32, stream=mx.cpu)
        result = mx.add(left, right, stream=mx.cpu).astype(mx.bfloat16, stream=mx.cpu)
        mx.eval(result)
        return result

    def match_q8_prefill_columns(self, block):
        """Match the unsharded M4 affine QMM schedule at the measured prefill widths.

        Halving output rows can change split-K and its BF16 rounding. Doubling
        independent input rows restores the original tile count, using only
        this lane's weights. Joint verification and single-row kernels stay native.
        """
        import mlx.nn as nn
        mx = self._xp

        class PrefillLinear(nn.QuantizedLinear):
            def __init__(self, local, widths):
                nn.Module.__init__(self)
                self.weight, self.scales, self.biases = local.weight, local.scales, local.biases
                self.group_size, self.bits, self.mode = local.group_size, local.bits, local.mode
                self.widths = widths
                self.freeze()

            def __call__(self, x):
                rows = x.shape[-2]
                if rows in self.widths:
                    padded = mx.concatenate((x, x), axis=-2)
                    return super().__call__(padded)[..., :rows, :]
                return super().__call__(x)

        if block.is_linear:
            attn = block.linear_attn
            attn.in_proj_qkv = PrefillLinear(attn.in_proj_qkv, (32,))
            attn.in_proj_z = PrefillLinear(attn.in_proj_z, (32, 61, 64))
        else:
            attn = block.self_attn
            attn.k_proj = PrefillLinear(attn.k_proj, (32, 61, 64))
            attn.v_proj = PrefillLinear(attn.v_proj, (32, 61, 64))
            attn.q_proj = PrefillLinear(attn.q_proj, (32,))

    def chain_projection(self, layer, x):
        """Score small row groups with the single-row affine QMV reduction order."""
        mx = self._xp
        width = x.shape[-1]
        rows = x.size // width
        out = layer.weight.shape[0]
        bits = getattr(layer, "bits", 0)
        group = getattr(layer, "group_size", 0)
        # affine_qmv_fast uses two packed words per lane. For other native
        # shapes use the pinned single-row operation in the same lazy graph.
        if (bits not in (4, 8) or layer.mode != "affine" or group < 64 // bits
                or width % 512 or out % 8 or x.dtype != mx.bfloat16
                or layer.scales.dtype != x.dtype):
            call = getattr(layer, "as_linear", layer)
            flat = x.reshape(rows, width)
            return mx.concatenate([call(flat[i:i+1]) for i in range(rows)]).reshape(*x.shape[:-1], out)
        if self._chain_qmv is None:
            self._chain_qmv = mx.fast.metal_kernel(
                name="minimesh_chain_qmv",
                input_names=["x", "weight", "scales", "biases"], output_names=["y"],
                source=_CHAIN_QMV)
        result, = self._chain_qmv(inputs=[x, layer.weight, layer.scales, layer.biases],
                                  template=[("T", x.dtype), ("Rows", rows), ("Width", width),
                                            ("Out", out), ("Group", group), ("Bits", bits)],
                                  grid=(32, out, 1), threadgroup=(32, 4, 1),
                                  output_shapes=[(*x.shape[:-1], out)], output_dtypes=[x.dtype])
        return result + layer.bias if "bias" in layer else result

    def chain_attention(self, attn, x, cache):
        """Project once, then reproduce native one-query SDPA for each causal prefix."""
        mx = self._xp
        batch, steps, _ = x.shape
        qg = self.chain_projection(attn.q_proj, x).reshape(batch, steps, attn.num_attention_heads, -1)
        q, gate = mx.split(qg, 2, axis=-1)
        kv_shape = (batch, steps, attn.num_key_value_heads, -1)
        k = self.chain_projection(attn.k_proj, x).reshape(kv_shape)
        v = self.chain_projection(attn.v_proj, x).reshape(kv_shape).transpose(0, 2, 1, 3)
        base = cache.offset
        q = attn.rope(attn.q_norm(q).transpose(0, 2, 1, 3), offset=base)
        k = attn.rope(attn.k_norm(k).transpose(0, 2, 1, 3), offset=base)
        k, v = cache.update_and_fetch(k, v)
        rows = [mx.fast.scaled_dot_product_attention(q[:, :, i:i+1], k[:, :, :base+i+1],
                                                      v[:, :, :base+i+1], scale=attn.scale)
                for i in range(steps)]
        out = mx.concatenate(rows, axis=2).transpose(0, 2, 1, 3).reshape(batch, steps, -1)
        return self.chain_projection(attn.o_proj, out * mx.sigmoid(gate.reshape(out.shape)))

    def chain_mlp(self, block, residual):
        x = block.post_attention_layernorm(residual)
        mlp = block.mlp
        if not hasattr(mlp, "switch_mlp"):
            return residual + self.chain_dense_mlp(mlp, x)
        # Stay on the native single-row gather kernel. Sorting or sufficiently
        # many routes per expert can select a different BF16 reduction.
        routes = x.shape[1] * mlp.top_k
        if routes >= 64 or (routes >= 16 and routes >= 4 * mlp.num_experts):
            rows = [mlp(x[:, i:i+1]) for i in range(x.shape[1])]
            return residual + self._xp.concatenate(rows, axis=1)
        gates = self.chain_projection(mlp.gate, x)
        ids, scores = self.qwen_moe_routes(gates, mlp.top_k, mlp.norm_topk_prob)
        routed = (mlp.switch_mlp(x, ids) * scores[..., None]).sum(axis=-2)
        shared = self.chain_dense_mlp(mlp.shared_expert, x)
        gate = self._xp.sigmoid(self.chain_projection(mlp.shared_expert_gate, x))
        return residual + (routed + gate * shared)

    def chain_dense_mlp(self, mlp, x):
        from mlx_lm.models.activations import swiglu
        up = self.chain_projection(mlp.up_proj, x)
        gate = self.chain_projection(mlp.gate_proj, x)
        return self.chain_projection(mlp.down_proj, swiglu(gate, up))

    def qwen35_chain_block(self, block, hidden, cache, reduce=None):
        """Batch the pinned decoder projections, exposing the carry after each delta step.

        Single-request, unpadded qwen3_5 inference. Fused delta kernels accept
        projected rows and an FP32 carry. No decoder weights enter the history.
        """
        import mlx.nn as nn
        from mlx_lm.models.gated_delta import gated_delta_update

        mx = self._xp
        x = block.input_layernorm(hidden)
        if not block.is_linear:
            partial = self.chain_attention(block.self_attn, x, cache)
            if reduce is not None:
                residual = hidden + reduce(partial)
                return residual + reduce(self.chain_dense_mlp(block.mlp, block.post_attention_layernorm(residual))), ()
            return self.chain_mlp(block, hidden + partial), ()
        attn = block.linear_attn
        batch, steps, _ = x.shape
        qkv = self.chain_projection(attn.in_proj_qkv, x)
        z = self.chain_projection(attn.in_proj_z, x).reshape(batch, steps, attn.num_v_heads, attn.head_v_dim)
        a, b = self.chain_projection(attn.in_proj_a, x), self.chain_projection(attn.in_proj_b, x)
        width = attn.conv_kernel_size - 1
        prefix = cache[0] if cache[0] is not None else mx.zeros((batch, width, attn.conv_dim), x.dtype)
        window = mx.concatenate((prefix, qkv), axis=1)
        projected = nn.silu(attn.conv1d(window))
        q, k, v = mx.split(projected, [attn.key_dim, 2 * attn.key_dim], axis=-1)
        q = q.reshape(batch, steps, attn.num_k_heads, attn.head_k_dim)
        k = k.reshape(q.shape)
        v = v.reshape(z.shape)
        scale = attn.head_k_dim ** -0.5
        q = scale**2 * mx.fast.rms_norm(q, None, 1e-6)
        k = scale * mx.fast.rms_norm(k, None, 1e-6)
        carry = cache[1]
        outputs, states = [], []
        for i in range(steps):
            row = slice(i, i + 1)
            y, carry = gated_delta_update(q[:, row], k[:, row], v[:, row], a[:, row], b[:, row],
                                          attn.A_log, attn.dt_bias, carry)
            outputs.append(y)
            states.append((mx.contiguous(window[:, i+1:i+1+width]), carry))
        cache[0], cache[1] = states[-1]
        result = attn.norm(mx.concatenate(outputs, axis=1), z)
        partial = self.chain_projection(attn.out_proj, result.reshape(batch, steps, -1))
        if reduce is not None:
            residual = hidden + reduce(partial)
            return residual + reduce(self.chain_dense_mlp(block.mlp, block.post_attention_layernorm(residual))), states
        residual = hidden + partial
        return self.chain_mlp(block, residual), states

    def qwen_moe_routes(self, logits, top_k, normalize):
        mx = self._xp
        mass = mx.softmax(logits, axis=-1, precise=True)
        ids = mx.argpartition(mass, kth=-top_k, axis=-1)[..., -top_k:]
        scores = mx.take_along_axis(mass, ids, axis=-1)
        if normalize:
            scores = scores / scores.sum(axis=-1, keepdims=True)
        return ids, scores

    def qwen_local_switch(self, switch, rows, local_indices, *, sorted_qmm):
        """Match the source's MLX 0.32.2 gather kernel after EP changes B and E.

        GatherQMM::eval_gpu selects the sorted RHS matrix kernel at B/E >= 4,
        B >= 16, M == 1. Its BF16 accumulation differs from the vector kernel.
        """
        mx = self._xp
        count = len(local_indices)
        ids = self.array(local_indices, "int32")
        x = rows[:, None, :]
        if sorted_qmm:
            minimum = max(16, 4 * switch.gate_proj.num_experts)
            if count < minimum:
                pad = minimum - count
                x = mx.concatenate([x, mx.zeros((pad, 1, rows.shape[-1]), dtype=rows.dtype)])
                ids = mx.concatenate([ids, mx.zeros((pad,), dtype=ids.dtype)])
            order = mx.argsort(ids)
            ids, x = ids[order], x[order]
        up = switch.up_proj(x, ids, sorted_indices=sorted_qmm)
        gate = switch.gate_proj(x, ids, sorted_indices=sorted_qmm)
        result = switch.down_proj(switch.activation(up, gate), ids, sorted_indices=sorted_qmm)
        if sorted_qmm:
            result = result[mx.argsort(order)[:count]]
        return result[:, 0, :]

    def native_shared_moe(self, block, hidden, routed):
        return routed + self._xp.sigmoid(block.shared_expert_gate(hidden)) * block.shared_expert(hidden)

    def qwen_attention_residual(self, layer, hidden, cache):
        from mlx_lm.models.base import create_attention_mask, create_ssm_mask
        if layer.is_linear:
            mask = create_ssm_mask(hidden, cache)
            attention = layer.linear_attn
        else:
            mask = create_attention_mask(hidden, cache)
            attention = layer.self_attn
        return hidden + attention(layer.input_layernorm(hidden), mask, cache)

    def load_qwen_ep_model(self, directory, local_count):
        from mlx import nn
        from mlx_lm.models.qwen3_5_moe import Model, ModelArgs
        from mlx_lm.utils import load_model

        class LocalModel(Model):
            def __init__(self, args):
                global_count = args.text_config["num_experts"]
                local = ModelArgs(args.model_type, dict(args.text_config, num_experts=local_count))
                super().__init__(local)
                self.language_model.args.num_experts = global_count
                for layer in self.language_model.layers:
                    layer.mlp.gate = nn.Linear(self.language_model.args.hidden_size, global_count, bias=False)
                    layer.mlp.num_experts = global_count

        model, _ = load_model(directory, get_model_classes=lambda config: (LocalModel, ModelArgs))
        return model

    def bind_qwen_shadows(self, model, directory, local_ids):
        weights = self._xp.load(str(directory / "shadow.safetensors"))
        for i, (block, ids) in enumerate(zip(model.language_model.layers, local_ids, strict=True)):
            for name in ("gate_proj", "up_proj", "down_proj"):
                projection = getattr(block.mlp.switch_mlp, name)
                for field in ("weight", "scales", "biases"):
                    key = f"language_model.model.layers.{i}.mlp.switch_mlp.{name}.{field}"
                    extra, base = weights.pop(key), getattr(projection, field)
                    if extra.shape != (len(ids), *base.shape[1:]) or extra.dtype != base.dtype:
                        raise ValueError(f"invalid shadow tensor {key}")
                    joined = self._xp.concatenate((base, extra), axis=0)
                    self.eval(joined)
                    setattr(projection, field, joined)
        if weights:
            raise ValueError("unexpected shadow tensors")

    def native_layer_bindings(self, family):
        """Load native neural-network constructors only for an explicitly selected MLX runtime."""
        from importlib import import_module
        from types import SimpleNamespace

        import mlx.nn as nn
        from mlx_lm.models.cache import ArraysCache, KVCache
        return SimpleNamespace(nn=nn, model=import_module("mlx_lm.models." + family), ArraysCache=ArraysCache, KVCache=KVCache)

    def __init__(self):
        try:
            import mlx.core as mx
        except (ImportError, OSError) as exc:
            raise RuntimeError("MINIMESH_BACKEND=mlx requires an available mlx.core runtime") from exc
        super().__init__(mx)
        self._quantizers = {}
        self._chain_qmv = None
        self._decode_blocks = mx.compile(lambda codes, scales: codes.astype(mx.float32) * scales)

    def quantize_blocks(self, blocks, limit):
        """Schedule the reductions and pointwise codec for all tokens on Metal together."""
        if limit not in self._quantizers:
            def quantize(rows):
                scales, codes = self._block_codes(rows, limit)
                return scales, codes, self._xp.all(self._xp.isfinite(rows))
            self._quantizers[limit] = self._xp.compile(quantize)
        scales, codes, finite = self._quantizers[limit](blocks)
        self.eval(scales, codes, finite)
        if not finite.item():
            raise ValueError("integer wire modes require finite activations")
        return scales, codes

    def dequantize_blocks(self, codes, scales):
        return self._decode_blocks(codes, scales)

    def array(self, value, dtype: str | None = None) -> Array:
        if isinstance(value, self._xp.array):
            return value if dtype is None else self.cast(value, dtype)
        if isinstance(value, range):
            value = tuple(value)
        if isinstance(value, (tuple, list)) and value and isinstance(value[0], np.ndarray):
            value = np.asarray(value)
        return self._xp.array(value, dtype=getattr(self._xp, dtype) if dtype else None)

    def cast(self, value, dtype):
        if isinstance(value, (np.ndarray, np.generic)):
            return self.array(value, dtype)
        return super().cast(value, dtype)

    def eval(self, *arrays: Array) -> None:
        self._xp.eval(*arrays)

    def stack(self, values, axis=0):
        return super().stack(tuple(self.array(value) for value in values), axis=axis)

    def to_bytes(self, value, dtype):
        if dtype == "bfloat16":
            native = self.cast(value, dtype)
            if byteorder == "little":
                # MLX exports evaluated BF16 storage through PEP 3118, including strides.
                return memoryview(native).tobytes(order="C")
            return super().to_bytes(native.view(self._xp.uint16), "uint16")
        return super().to_bytes(value, dtype)

    def from_bytes(self, data, shape, dtype):
        if dtype == "bfloat16":
            # The frame is already resident in host memory. A CPU-stream bit view
            # avoids starting a Metal command buffer just to reinterpret host bytes.
            bits = np.frombuffer(data, dtype="<u2").reshape(shape)
            return self.array(bits, "uint16").view(self._xp.bfloat16, stream=self._xp.cpu)
        return super().from_bytes(data, shape, dtype)

    def store_bytes(self, destination, value):
        if value.dtype == self._xp.bfloat16:
            value = value.view(self._xp.uint16)
        super().store_bytes(destination, value)

    def _affine_rows(self, weight, scales, offsets, group_size, bits):
        if group_size not in (32, 64, 128):
            raise ValueError("MLX affine kernels require group_size 32, 64 or 128")
        return self._xp.dequantize(weight, self.cast(scales, "float32"), self.cast(offsets, "float32"),
                                   group_size=group_size, bits=bits)

    def _affine_matmul(self, hidden, weight, scales, offsets, group_size, bits):
        if group_size not in (32, 64, 128):
            raise ValueError("MLX affine kernels require group_size 32, 64 or 128")
        return self._xp.quantized_matmul(hidden, weight, self.cast(scales, "float32"),
                                         self.cast(offsets, "float32"), transpose=True,
                                         group_size=group_size, bits=bits)



class Qwen4ResidentPLE:
    """Read selected affine PLE ranges once, then gather on Metal."""

    def __init__(self, mx, manifest, embedding, first, last):
        import fcntl
        import json

        self.mx = mx
        data = json.loads(manifest.read_text())
        shards = data["shards"]
        if (data["layout"] != "safetensors_ranges"
                or data["quantization"] != {"bits": 4, "group_size": 32, "mode": "affine"}
                or not 0 <= first < last <= len(shards)):
            raise ValueError("expected contiguous affine Q4 PLE shards")
        self.width = data["row_width"]
        self.begin = shards[first]["row_start"]
        self.end = shards[last - 1]["row_start"] + shards[last - 1]["row_count"]
        offsets = embedding.ngram_heads_offsets.tolist()
        sizes = embedding.ngram_heads_vocab_sizes.tolist()
        self.heads = len(offsets)
        self.tables = {}
        root = manifest.parent / data["source_root"]
        for head, (offset, size) in enumerate(zip(offsets, sizes, strict=True)):
            start, stop = max(self.begin, offset), min(self.end, offset + size)
            if start >= stop:
                continue
            tensors = []
            for name, dtype, columns in (("weight", "<u4", self.width // 8),
                                         ("scales", "<u2", self.width // 32),
                                         ("biases", "<u2", self.width // 32)):
                rows = np.empty((stop - start, columns), dtype=dtype)
                stride = rows.strides[0]
                written = 0
                for shard in shards[first:last]:
                    base = shard["row_start"]
                    lo, hi = max(start, base), min(stop, base + shard["row_count"])
                    if lo >= hi:
                        continue
                    tensor = shard[name]
                    if tensor["shape"] != [shard["row_count"], columns]:
                        raise ValueError("invalid Qwen4 PLE extent shape")
                    target = memoryview(rows[lo - start:hi - start]).cast("B")
                    with (root / tensor["file"]).open("rb") as stream:
                        fcntl.fcntl(stream, fcntl.F_NOCACHE, 1)
                        stream.seek(tensor["offset"] + (lo - base) * stride)
                        if stream.readinto(target) != len(target):
                            raise ValueError("short Qwen4 PLE extent")
                    target.release()
                    written += hi - lo
                if written != stop - start:
                    raise ValueError("incomplete Qwen4 PLE extent")
                value = mx.asarray(rows, copy=True)
                if name != "weight":
                    value = value.view(mx.bfloat16)
                mx.eval(value)
                tensors.append(value)
            self.tables[head] = (start, stop, *tensors)
        self.incoming = None

    def __call__(self, row_ids):
        from time import perf_counter

        started = perf_counter()
        mx = self.mx
        partial = self.incoming
        first_head = min(self.tables)
        result = [] if partial is None else [partial[..., h, :] for h in range(first_head)]
        for head, (start, stop, weight, scales, biases) in self.tables.items():
            ids = row_ids[..., head]
            rows = mx.clip(ids - start, 0, stop - start - 1).astype(mx.int32)
            values = mx.dequantize(weight[rows], scales[rows], biases[rows], group_size=32, bits=4)
            if partial is not None and head < partial.shape[-2]:
                # Select the original BF16 row, including its signed zero bits.
                values = mx.where((ids < start)[..., None], partial[..., head, :], values)
            result.append(values)
        result = mx.stack(result, axis=-2)
        if partial is not None:
            mx.eval(result)
            self.receiver_lookup_seconds = perf_counter() - started
        return result


class Qwen4Stage:
    """Rank-local execution with the installed Qwen4 kernels and cache types."""

    @staticmethod
    def configure_resident_runtime(backend, rank):
        if rank < 2:
            # Leave physical memory for macOS and limit cached Metal allocations.
            backend._xp.set_wired_limit((8192 + rank * 512) * 2**20)
            backend._xp.set_cache_limit(64 * 2**20)

    def __init__(self, directory, rank=None, ranges=None, *, weight_map=None, ple_manifest=None):
        import json

        import mlx.nn as nn
        from mlx_vlm.models.base import project_logits
        from mlx_vlm.models.qwen4_exp import language
        from mlx_vlm.models.qwen4_exp.qwen4_exp import Model
        from mlx_vlm.models.qwen4_moe.config import ModelConfig, TextConfig
        from mlx_vlm.utils import load_model_weights

        self.backend = MLXBackend()
        self.mx = mx = self.backend._xp
        self.native = language
        self.project_logits = project_logits
        self.array_cache = language.ArraysCache
        config = json.loads((directory / "config.json").read_text())
        self.pipe2 = None
        if weight_map is None:
            descriptor = json.loads((directory / "pp_stage.json").read_text())
            if descriptor["format"] != "qwen4-pp-v1":
                raise ValueError("unsupported Qwen4 stage format")
            rank, ranges = descriptor["rank"], descriptor["layer_ranges"]
            quantized_head = descriptor["quantized_head"]
            active = directory / descriptor["files"]["active"]
            weights = mx.load(str(active))
            self.pipe2 = descriptor.get("pipe2")
            if self.pipe2 and self.pipe2.get("shared_active"):
                index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
                weights = {key: weights[key] for key, filename in index.items() if filename == active.name}
            if ple_manifest is None and "ple" in descriptor["files"]:
                ple_manifest = directory / "ple-store.json"
        else:
            index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
            quantized_head = "language_model.lm_head.scales" in index
            # mx.load is lazy; only the selected stage's arrays are evaluated.
            files = {}
            weights = {}
            for key, filename in weight_map.items():
                if filename not in files:
                    files[filename] = mx.load(str(directory / filename))
                weights[key] = files[filename][key]

        self.rank = rank
        self.last = rank == len(ranges) - 1
        start, end = ranges[rank]
        if self.pipe2 is not None:
            if ple_manifest is not None:
                raise ValueError("resident PLE cannot be paired with an mmap manifest")
            config["text_config"].pop("ple_storage", None)
        elif ple_manifest is not None:
            config["text_config"]["ple_storage"] = {"manifest": str(ple_manifest.resolve()), "cache_rows": 0}
        model_config = ModelConfig.from_dict(config)
        args = TextConfig.from_dict(config["text_config"])
        model_config.text_config = args
        self.hidden_width = args.hc_count * args.hidden_size
        self.stream_count = args.hc_count
        quantization = config.get("quantization")
        head_quantization = None if quantization is None else quantization.get("language_model.lm_head", quantization)
        self.invariant_decode = (
            not quantized_head
            or head_quantization is not None and head_quantization.get("mode", "affine") == "affine"
            and head_quantization["bits"] in (4, 5, 8)
            and args.hidden_size % 512 == 0 and args.vocab_size % 8 == 0
        )

        root = nn.Module()
        root.config = model_config
        root.language_model = text = nn.Module()
        text.model = core = nn.Module()
        core.layers = [nn.Module() for _ in range(start)]
        self.layers = [language.Qwen4ExpDecoderLayer(args, i) for i in range(start, end)]
        core.layers.extend(self.layers)
        if rank == 0:
            core.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        if self.last:
            core.hyper_connection_mixer = language.Qwen4ExpGatedResidual(args, use_combine=False)
            text.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)
        self.core = core
        self.text = text
        self.directory = directory
        self.model_config = model_config
        self.config_dict = config
        self.vision = None
        if self.pipe2 is not None and rank < 2:
            if rank == 0:
                embedding = language.Qwen4ExpNGramEmbedding(args, args.ple_embed_dim, 1, 0)
            else:
                embedding = self.layers[0].ple.ple_embedding
            self.pipe2_tables = Qwen4ResidentPLE(
                mx, directory / "ple-store.json", embedding, *self.pipe2["shards"],
            )
            embedding.ngram_embedding = self.pipe2_tables
            self.pipe2_partial_heads = self.pipe2["left_heads"]
            if rank == 0:
                self.pipe2_embedding = embedding
        if ple_manifest is not None or self.pipe2 is not None:
            # External PLE storage owns the table and bypasses the FP8 sidecar.
            weights = {key: value for key, value in weights.items()
                       if ".ple.ple_embedding.ngram_embedding." not in key}
        weights = Model.sanitize(root, weights)
        load_model_weights(root, config, weights, directory, strict=True)
        if self.last:
            head = text.lm_head
            actual = (
                not isinstance(head, nn.QuantizedLinear)
                or language._QWEN4_BATCH_INVARIANT_FORWARD.can_quantized_head(head)
            )
            if actual != self.invariant_decode:
                raise ValueError("Qwen4 LM head dispatch differs from the pipeline contract")

    def load_mtp(self):
        import json

        import mlx.nn as nn
        from mlx_vlm.speculative.drafters.qwen4_exp_mtp.config import Qwen4ExpMTPConfig
        from mlx_vlm.speculative.drafters.qwen4_exp_mtp.split import Qwen4ExpMTPSplitter
        from mlx_vlm.utils import load_model_weights

        if not self.last:
            raise ValueError("only the tail stage can load MTP")
        manifest = json.loads((self.directory / "pp_stage.json").read_text())
        weights = self.mx.load(str(self.directory / manifest["files"]["mtp"]))
        embed_prefix = "language_model.model.embed_tokens."
        embedding = {key.removeprefix(embed_prefix): weights.pop(key)
                     for key in list(weights) if key.startswith(embed_prefix)}
        splitter = Qwen4ExpMTPSplitter()
        weights = splitter.transform(weights, self.config_dict["text_config"], False)
        config = Qwen4ExpMTPConfig(text_config=self.model_config.text_config)
        model = splitter.draft_model_cls(config)
        quantization = splitter.quantization_from_source(weights, self.config_dict)
        load_model_weights(model, {"quantization": quantization} if quantization else {},
                           weights, self.directory, strict=True)

        args = config.text_config
        target = nn.Module()
        target.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        embed_quantization = {}
        if "scales" in embedding:
            quant = self.config_dict["quantization"]
            embed_quantization = {"quantization": {
                **quant, "embed_tokens": quant.get(embed_prefix[:-1], quant),
            }}
        load_model_weights(target, embed_quantization,
                           {"embed_tokens." + key: value for key, value in embedding.items()},
                           self.directory, strict=True)
        target.lm_head = self.text.lm_head
        return Qwen4TailMTP(self, model, target)

    def begin_verification(self, caches, length, *, pipe2_state=None):
        from mlx_vlm.speculative.cache_state import start_speculative_cache

        indexes = [(cache, layer.self_attn.indexer.block_topk,
                    layer.self_attn.indexer.compress_ratio,
                    cache.index_block_keys, cache.index_block_ratio)
                   for layer, cache in zip(self.layers, caches, strict=True) if not layer.is_linear]
        tracked = caches if pipe2_state is None else [*caches, pipe2_state]
        return start_speculative_cache(tracked, length), indexes

    def commit_verification(self, caches, verification, retained, *, fast=False, pipe2_state=None):
        transaction, indexes = verification
        if fast and retained == transaction.length:
            # Plain single-sequence caches already reference the full window's
            # final tensors. Retire histories without re-slicing these tensors.
            transaction.validate([retained])
            tracked = caches if pipe2_state is None else [*caches, pipe2_state]
            for cache in tracked:
                if isinstance(cache, self.array_cache):
                    cache._speculation = None
            transaction._active = False
            return
        computed = [(cache.index_block_keys, cache.index_block_ratio) for cache, *_ in indexes]
        transaction.commit(retained)
        for (cache, budget, ratio, initial_keys, initial_ratio), (keys, _) in zip(
            indexes, computed, strict=True,
        ):
            count = cache.offset // ratio
            if not fast and count <= budget:
                # L=1 dense decode leaves the prefill index untouched.
                cache.index_block_keys = initial_keys
                cache.index_block_ratio = initial_ratio
            elif keys is not None and count:
                cache.index_block_keys = keys[:, :, :count]
                cache.index_block_ratio = ratio
        if not fast:
            self.mx.eval([cache.state for cache in caches])

    def fresh_state(self):
        return [
            self.array_cache(size=4 if "ple" in layer else 2)
            if layer.is_linear else self.native.QSAKVCache()
            for layer in self.layers
        ]

    def snapshot(self, caches):
        """Capture the committed prefix, including PLE history and QSA block keys."""
        mx = self.mx
        copies = []

        def copy_state(value):
            if isinstance(value, mx.array):
                result = mx.array(value)
                mx.eval(result)
                return result
            if isinstance(value, list):
                return [copy_state(item) for item in value]
            if isinstance(value, tuple):
                return tuple(copy_state(item) for item in value)
            return value

        for cache, clone in zip(caches, self.fresh_state(), strict=True):
            clone.state = copy_state(cache.state)
            copies.append(clone)
        return copies

    def ple_stats(self):
        return next(
            (getattr(layer.ple.ple_embedding.ngram_embedding, "stats", None)
             for layer in self.layers if "ple" in layer),
            None,
        )

    def pipe2_prepare(self, ids, state):
        mx = self.mx
        ids = mx.array(ids, dtype=mx.int32)
        partial = self.pipe2_embedding(ids, state)
        mx.async_eval(partial)
        return partial

    def pipe2_pack(self, hidden, ids, partial, *, retained=None):
        mx = self.mx
        words = self._pipe2_metadata(ids, retained).view(mx.bfloat16)
        return mx.concatenate((hidden, words, partial), axis=-1)

    def _pipe2_metadata(self, ids, retained):
        mx = self.mx
        tokens = mx.array(ids, dtype=mx.int32)[..., None]
        if retained is None:
            return tokens
        return mx.concatenate((tokens, mx.full(tokens.shape, retained, dtype=mx.int32)), axis=-1)

    def pipe2_unpack(self, frame, ids, *, retained=None):
        mx = self.mx
        width = self.hidden_width
        span = self.pipe2_partial_heads * self.pipe2_tables.width
        payload = width + (2 if retained is None else 4)
        if frame.shape != (len(ids), len(ids[0]), payload + span):
            raise ValueError("invalid Qwen4 Pipe2 activation frame")
        words = frame[..., width:payload].view(mx.int32)
        if not mx.array_equal(words, self._pipe2_metadata(ids, retained)).item():
            raise ValueError("Qwen4 Pipe2 activation metadata differs from the control frame")
        return frame[..., :width], frame[..., payload:].reshape(
            *frame.shape[:2], self.pipe2_partial_heads, self.pipe2_tables.width,
        )

    def vision_inputs(self, ids, pixels, grid, *, weight_map=None):
        """Use the stock embedding merge and 3D indexing on the ingress rank."""
        import mlx.nn as nn
        from types import SimpleNamespace
        from mlx_vlm.models.qwen4_exp.qwen4_exp import Model
        from mlx_vlm.models.qwen4_exp.vision import VisionModel
        from mlx_vlm.utils import load_model_weights

        if self.rank != 0:
            raise ValueError("only the ingress rank owns the vision tower")
        if self.vision is None:
            mx = self.mx
            vision = nn.Module()
            vision.config = self.model_config
            vision.vision_tower = VisionModel(self.model_config.vision_config)
            weights = {}
            if weight_map is None:
                weights = mx.load(str(self.directory / "vision.safetensors"))
            else:
                files = {}
                for name, filename in weight_map.items():
                    if filename not in files:
                        files[filename] = mx.load(str(self.directory / filename))
                    weights[name] = files[filename][name]
            weights = Model.sanitize(vision, weights)
            load_model_weights(vision, self.config_dict, weights, self.directory, strict=True)
            self.vision = vision.vision_tower
        rope_owner = SimpleNamespace(config=self.model_config)
        language_model = SimpleNamespace(
            model=self.core,
            get_rope_index=lambda *args, **kwargs: self.native.LanguageModel.get_rope_index(rope_owner, *args, **kwargs),
        )
        model = SimpleNamespace(
            config=self.model_config, vision_tower=self.vision, language_model=language_model,
            merge_input_ids_with_image_features=Model.merge_input_ids_with_image_features,
        )
        mx = self.mx
        features = Model.get_input_embeddings(model, mx.array(ids, dtype=mx.int32),
                                               pixel_values=mx.array(pixels), image_grid_thw=mx.array(grid))
        mx.eval(features.inputs_embeds, features.position_ids, features.rope_deltas)
        return features.inputs_embeds, features.position_ids.tolist(), int(features.rope_deltas.item())

    def forward(self, ids, hidden, caches, offset, *, project=True, positions=None, embeddings=None,
                verification=False, capture_hidden=False, native_batch=False):
        mx = self.mx
        native = self.native
        inputs = mx.array(ids, dtype=mx.int32)
        batch, length = inputs.shape
        if self.rank == 0:
            embeddings = self.core.embed_tokens(inputs) if embeddings is None else embeddings
            hidden = mx.tile(embeddings, (1, 1, self.stream_count))
        elif hidden.shape != (batch, length, self.hidden_width) or hidden.dtype != mx.bfloat16:
            raise ValueError("Qwen4 activation shape or dtype differs from the stage contract")

        if positions is None:
            position_ids = mx.broadcast_to(mx.arange(offset, offset + length)[None, :], (batch, length))
        else:
            position_ids = mx.array(positions, dtype=mx.int32)
            if position_ids.shape != (3, batch, length):
                raise ValueError("Qwen4 MRoPE position shape differs from the stage contract")
        if verification and not native_batch and not self.invariant_decode:
            return self._verify_native_rows(inputs, hidden, caches, position_ids, capture_hidden)

        invariant = not native_batch and (length == 1 or verification) and self.invariant_decode
        exact = native._QWEN4_BATCH_INVARIANT_FORWARD
        attention = next((cache for cache, layer in zip(caches, self.layers) if not layer.is_linear), None)
        recurrent = next((cache for cache, layer in zip(caches, self.layers) if layer.is_linear), None)
        fa_mask = (native._create_qwen3_5_attention_mask if invariant
                   else native._create_qwen4_exp_attention_mask)(hidden, attention)
        ssm_mask = native._create_qwen3_5_ssm_mask(hidden, recurrent)
        for layer, cache in zip(self.layers, caches, strict=True):
            mask = ssm_mask if layer.is_linear else fa_mask
            if invariant:
                hidden = exact._layer(layer, hidden, inputs, mask, cache, position_ids)
                mx.async_eval(hidden)
            else:
                hidden = layer(hidden, inputs, mask, cache, position_ids)

        # Evaluate the transmitted tensor at the stage boundary.
        mx.eval(hidden)
        if not self.last:
            return hidden
        if not project:
            return (None, hidden) if capture_hidden else None
        if invariant:
            mixed = exact._hyper_connection(self.core.hyper_connection_mixer, hidden)
            result = exact._linear(self.text.lm_head, mixed)
        else:
            mixed = self.core.hyper_connection_mixer(hidden)
            result = self.project_logits(mixed, self.text.lm_head, 0 if native_batch else 1)
        mx.eval(result)
        return (result, hidden) if capture_hidden else result


    def _verify_native_rows(self, inputs, hidden, caches, positions, capture_hidden):
        """Run one pipeline block with L=1 kernels for unsupported checkpoint heads.

        Keep all positions local at each stage. The installed row-invariant
        quantized path does not cover affine 6-bit projections. Using native
        batched kernels there changes the outputs of single-token decode.
        """
        mx = self.mx
        ids = [inputs[:, i:i+1] for i in range(inputs.shape[1])]
        if self.rank == 0:
            rows = [mx.tile(self.core.embed_tokens(token), (1, 1, self.stream_count)) for token in ids]
        else:
            rows = [hidden[:, i:i+1] for i in range(inputs.shape[1])]
        for layer, cache in zip(self.layers, caches, strict=True):
            mask_for = (self.native._create_qwen3_5_ssm_mask if layer.is_linear
                        else self.native._create_qwen4_exp_attention_mask)
            rows = [layer(row, token, mask=mask_for(row, cache), cache=cache,
                          position_ids=positions[..., i:i+1])
                    for i, (token, row) in enumerate(zip(ids, rows, strict=True))]
        hidden = mx.concatenate(rows, axis=1)
        mx.eval(hidden)
        if not self.last:
            return hidden
        logits = mx.concatenate(
            [self.text.lm_head(self.core.hyper_connection_mixer(row)) for row in rows], axis=1,
        )
        mx.eval(logits)
        return (logits, hidden) if capture_hidden else logits


class Qwen4TailMTP:
    """Tail-local native drafter for a single greedy text sequence."""

    def __init__(self, stage, model, target):
        self.stage = stage
        self.model = model
        self.target = target
        self.reset()

    def reset(self):
        self.model.reset(self.target)
        self.pending = None
        self.seed_hidden = None
        self.draft_index = None
        self.offset = 0

    def snapshot(self):
        mx = self.stage.mx
        return tuple(mx.array(value) if isinstance(value, mx.array) else value
                     for value in (*self.model._cache[0].state, self.pending, self.offset))

    def restore(self, snapshot):
        self.reset()
        *state, self.pending, self.offset = snapshot
        mx = self.stage.mx
        self.pending = mx.array(self.pending) if self.pending is not None else None
        self.model._cache[0].state = tuple(mx.array(value) if isinstance(value, mx.array) else value
                                           for value in state)
        self.model._next_position = self.model._cache[0].offset

    def prefill(self, ids, hidden, bonus):
        mx = self.stage.mx
        tokens = ids[1:]
        hiddens = hidden[:, :-1]
        if self.pending is not None:
            tokens = ids[:1] + tokens
            hiddens = mx.concatenate((self.pending, hiddens), axis=1)
        self.pending = hidden[:, -1:]
        self.offset += len(ids)
        if tokens:
            self._append(tokens, hiddens)
        if bonus is not None:
            self._seed(bonus, self.pending)
            self.pending = None

    def _append(self, ids, hidden):
        mx = self.stage.mx
        return self.model._forward_tokens(mx.array([ids], dtype=mx.int32), hidden, mx.int32)

    def _seed(self, token, hidden, *, sync=True):
        mx = self.stage.mx
        mixed, self.seed_hidden = self._append([token], hidden)
        self.model._set_seed_from_hidden(mixed, None, True)
        self.model._seed_hidden = self.seed_hidden
        if sync:
            mx.eval(self.model.draft_eval_state())
        if self.model._cache[0].offset != self.offset or self.model._next_position != self.offset:
            raise RuntimeError("Qwen4 MTP cache cursor diverged from the target")

    def propose(self, bonus, k):
        mx = self.stage.mx
        cache = self.model._cache[0]
        self.draft_index = (cache.index_block_keys, cache.index_block_ratio)
        drafts = self.model.draft_block(bonus, self.seed_hidden, None, k + 1, None, greedy=True)
        return [bonus, *drafts.tolist()[0]]

    def settle(self, proposal, retained, reward, hidden, *, sync=True):
        # Draft recurrence uses the MTP block's own HC output. Only target HC
        # states are authoritative after verification, even for accepted IDs.
        cache = self.model._cache[0]
        trim = cache.offset - self.offset
        if trim:
            if cache.trim(trim) != trim:
                raise RuntimeError("Qwen4 MTP could not rewind draft inputs")
            cache.index_block_keys, cache.index_block_ratio = self.draft_index
            self.model._next_position -= trim
        self.draft_index = None
        for i in range(retained - 1):
            self._append([proposal[i + 1]], hidden[:, i:i + 1])
        self.offset += retained
        self._seed(reward, hidden[:, retained - 1:retained], sync=sync)


def get_backend(name: str | None = None) -> ArrayBackend:
    name = os.environ.get("MINIMESH_BACKEND", "numpy") if name is None else name
    if name == "numpy":
        return NumpyBackend()
    if name == "mlx":
        return MLXBackend()
    raise ValueError(f"unknown MiniMesh backend {name!r}, expected numpy or mlx")
