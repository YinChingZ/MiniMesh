"""MiniMesh v1 frames.

Network-order prefix: magic[4], type/source/dtype/mode/ndim (one byte each),
step (u64), payload length (u32), then ndim u32 dimensions. Tensor payloads
use little endian. Floating activations retain their logical FP16/FP32 dtype
on decode. The last axis holds channels. INT8 stores FP32 token scales followed by signed codes.
INT4 stores a network-order u16 group size, FP32 scales, then signed nibbles,
low nibble first. Only the final odd element needs a padding nibble.
"""

from __future__ import annotations

import io
import math
import struct
import threading
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from enum import Enum, IntEnum

from minimesh.core.backend import Array, ArrayBackend, get_backend


class MsgType(IntEnum):
    DATA = 1
    BROADCAST = 2
    REDUCE = 3
    ALL_TO_ALL = 4
    CLOCK_PING = 5
    CLOCK_PONG = 6
    TREE_PROPOSAL = 7
    TREE_DECISION = 8
    TREE_READY = 9
    TREE_COMMIT = 10
    TREE_ACK = 11
    TREE_DRAFT_PROBS = 12
    TREE_CAPACITY = 13
    MOE_ROUTES = 14
    MOE_DISPATCH = 15
    MOE_RETURN = 16
    MOE_STATUS = 17
    PP_ACTIVATION = 24
    PP_LOGITS = 25
    TP_REDUCE = 26
    WORKER_MEMORY = 32
    WORKER_PULSE = 33
    WORKER_FINISH = 34
    WORKER_ADMISSION = 35


class QuantMode(IntEnum):
    FP16 = 1
    INT8 = 2
    INT4 = 3
    RAW = 4  # Byte-exact uint8 control messages.
    FP32 = 5  # Exact accumulation and logits between model shards.
    BF16 = 6  # Preserve all 16 source bits, including exponent and NaN payload.


class WirePolicy(str, Enum):
    """Sender-side policy. Only concrete QuantMode codes appear on the wire."""

    ADAPTIVE = "adaptive"


def resolve_wire_mode(mode, shape, dtype=None) -> QuantMode:
    """Measure activation size in uncompressed FP16 bytes, excluding framing."""
    if mode == WirePolicy.ADAPTIVE:
        if 2 * math.prod(shape) >= 128 * 1024:
            return QuantMode.INT8
        return QuantMode.BF16 if dtype == "bfloat16" else QuantMode.FP16
    return QuantMode(mode)


MAGIC = b"MM01"
PREFIX = struct.Struct("!4sBBBBBQI")
GROUP = struct.Struct("!H")
DEFAULT_GROUP_SIZE = 32
MAX_BYTES = 256 * 1024 * 1024
MAX_NDIM = 32
_DTYPES = ("uint8", "float16", "float32", "bfloat16")
_FIXED = {QuantMode.RAW: "uint8", QuantMode.FP16: "float16",
          QuantMode.FP32: "float32", QuantMode.BF16: "bfloat16"}


def _token_layout(shape: tuple[int, ...]) -> tuple[int, int]:
    return math.prod(shape[:-1]), shape[-1] if shape else 1


def _payload_size(shape, mode, group_size=DEFAULT_GROUP_SIZE):
    tokens, width = _token_layout(shape)
    count = tokens * width
    if mode == QuantMode.RAW:
        return count
    if mode in (QuantMode.FP16, QuantMode.BF16):
        return 2 * count
    if mode == QuantMode.FP32:
        return 4 * count
    if mode == QuantMode.INT8:
        return count + (4 * tokens if count else 0)
    groups = (width + group_size - 1) // group_size
    return GROUP.size + 4 * tokens * groups + (count + 1) // 2


@dataclass(frozen=True)
class FrameHeader:
    msg_type: MsgType
    rank_src: int
    step_id: int
    shape: tuple[int, ...]
    dtype: str
    quant_mode: QuantMode
    payload_size: int

    @classmethod
    def from_layout(cls, msg_type, rank_src, step_id, shape, dtype, mode, group_size=DEFAULT_GROUP_SIZE):
        """Validate a tensor's wire layout before allocating or posting a send."""
        mode = resolve_wire_mode(mode, shape, dtype)
        if mode == QuantMode.INT4 and not 1 <= group_size <= 65535:
            raise ValueError("INT4 group size must fit a positive u16")
        header = cls(MsgType(msg_type), rank_src, step_id, tuple(shape), dtype, mode,
                     _payload_size(shape, mode, group_size))
        header.validate()
        return header

    @property
    def wire_size(self) -> int:
        return PREFIX.size + 4 * len(self.shape) + self.payload_size

    def validate(self):
        if len(self.shape) > MAX_NDIM or any(d < 0 or d > 0xFFFFFFFF for d in self.shape):
            raise ValueError("invalid tensor dimensions")
        if not 0 <= self.rank_src <= 255 or not 0 <= self.step_id < 2**64:
            raise ValueError("invalid source rank or step ID")
        if self.dtype not in _DTYPES or (self.quant_mode == QuantMode.RAW) != (self.dtype == "uint8"):
            raise ValueError("wire mode and logical dtype disagree")
        if self.quant_mode == QuantMode.BF16 and self.dtype != "bfloat16":
            raise ValueError("BF16 passthrough requires BF16 logical values")
        itemsize = {"uint8": 1, "float16": 2, "float32": 4, "bfloat16": 2}[self.dtype]
        if math.prod(self.shape) * itemsize > MAX_BYTES or not 0 <= self.payload_size <= MAX_BYTES:
            raise ValueError("tensor exceeds frame size limit")
        if self.quant_mode != QuantMode.INT4:
            if self.payload_size != _payload_size(self.shape, self.quant_mode):
                raise ValueError("payload length disagrees with tensor shape")
        elif not (_payload_size(self.shape, self.quant_mode, 65535) <= self.payload_size
                  <= _payload_size(self.shape, self.quant_mode, 1)):
            raise ValueError("invalid INT4 payload length")

    def pack(self) -> bytes:
        self.validate()
        prefix = PREFIX.pack(MAGIC, self.msg_type, self.rank_src, _DTYPES.index(self.dtype),
                             self.quant_mode, len(self.shape), self.step_id, self.payload_size)
        return prefix + struct.pack(f"!{len(self.shape)}I", *self.shape)

    @classmethod
    def read(cls, read_exact: Callable[[int], bytes]) -> FrameHeader:
        prefix = read_exact(PREFIX.size)
        if len(prefix) != PREFIX.size:
            raise ValueError("truncated frame prefix")
        magic, kind, src, dtype, mode, ndim, step, size = PREFIX.unpack(prefix)
        if magic != MAGIC or ndim > MAX_NDIM or dtype >= len(_DTYPES):
            raise ValueError("invalid frame prefix")
        dims = read_exact(4 * ndim)
        if len(dims) != 4 * ndim:
            raise ValueError("truncated tensor shape")
        header = cls(MsgType(kind), src, step, struct.unpack(f"!{ndim}I", dims),
                     _DTYPES[dtype], QuantMode(mode), size)
        header.validate()
        return header


@dataclass(frozen=True)
class Frame:
    header: FrameHeader
    payload: bytes

    def __post_init__(self):
        self.header.validate()
        if len(self.payload) != self.header.payload_size:
            raise ValueError("truncated or oversized payload")
        if self.header.quant_mode == QuantMode.INT4:
            group_size, = GROUP.unpack_from(self.payload)
            if not group_size or len(self.payload) != _payload_size(
                self.header.shape, QuantMode.INT4, group_size
            ):
                raise ValueError("invalid INT4 group layout")

    def to_bytes(self) -> bytes:
        return self.header.pack() + self.payload

    @classmethod
    def from_bytes(cls, data: bytes) -> Frame:
        reader = io.BytesIO(data)
        header = FrameHeader.read(reader.read)
        if len(data) != header.wire_size:
            raise ValueError("frame length mismatch")
        return cls(header, reader.read())


def _encode(values, backend, header, group_size):
    mode = header.quant_mode
    if mode in _FIXED:
        dtype = _FIXED[mode]
        return Frame(header, backend.to_bytes(backend.cast(values, dtype), dtype))
    group_header = GROUP.pack(group_size) if mode == QuantMode.INT4 else b""
    tokens, width = _token_layout(header.shape)
    if not tokens * width:
        return Frame(header, group_header)
    block = width if mode == QuantMode.INT8 else min(group_size, width)
    padded = ((width + block - 1) // block) * block
    rows = backend.cast(values, "float32").reshape(tokens, width)
    blocks = backend.pad_width(rows, padded).reshape(tokens, -1, block)
    scales, codes = backend.quantize_blocks(blocks, 127 if mode == QuantMode.INT8 else 7)
    codes = codes.reshape(tokens, padded)[:, :width]
    if mode == QuantMode.INT4:
        data = backend.to_bytes(backend.pack_nibbles(codes), "uint8")
    else:
        data = backend.to_bytes(codes, "int8")
    return Frame(header, group_header + backend.to_bytes(scales, "float32") + data)


def decode_tensor(frame: Frame, *, backend: ArrayBackend | None = None) -> Array:
    backend = backend if backend is not None else get_backend()
    h = frame.header
    if h.quant_mode in _FIXED:
        dtype = _FIXED[h.quant_mode]
        return backend.cast(backend.from_bytes(frame.payload, h.shape, dtype), h.dtype)
    tokens, width = _token_layout(h.shape)
    if not tokens * width:
        return backend.zeros(h.shape, h.dtype)
    payload = memoryview(frame.payload)
    if h.quant_mode == QuantMode.INT4:
        block = min(GROUP.unpack_from(payload)[0], width)
        payload = payload[GROUP.size:]
    else:
        block = width
    groups = (width + block - 1) // block
    scale_bytes = 4 * tokens * groups
    scales = backend.from_bytes(payload[:scale_bytes], (tokens, groups, 1), "float32")
    data = payload[scale_bytes:]
    if h.quant_mode == QuantMode.INT4:
        packed = backend.from_bytes(data, (len(data),), "uint8")
        codes = backend.unpack_nibbles(packed, tokens * width)
    else:
        codes = backend.from_bytes(data, (tokens * width,), "int8")
    codes = backend.pad_width(codes.reshape(tokens, width), groups * block)
    blocks = backend.dequantize_blocks(codes.reshape(tokens, groups, block), scales)
    return backend.cast(blocks.reshape(tokens, -1)[:, :width].reshape(h.shape), h.dtype)


class ErrorFeedback:
    """Carry FP32 rounding error across steps. Layout changes reset that stream's residual."""

    def __init__(self):
        self._lock = threading.Lock()
        self._buffers = {}

    def clear(self):
        with self._lock:
            self._buffers.clear()

    def _encode(self, stream, values, backend, header, group_size):
        signature = (backend.name, header.shape, header.dtype, header.quant_mode, group_size)
        with self._lock:
            corrected = backend.cast(values, "float32")
            previous = self._buffers.get(stream)
            if previous is not None and signature == previous[0]:
                corrected = backend.add(corrected, previous[1])
            frame = _encode(corrected, backend, header, group_size)
            decoded = backend.cast(decode_tensor(frame, backend=backend), "float32")
            residual = backend.subtract(corrected, decoded)
            backend.eval(residual)
            self._buffers[stream] = (signature, residual)
            return frame


def encode_tensor(value: Array, *, rank_src: int, step_id: int,
                  msg_type: MsgType = MsgType.DATA, mode: QuantMode | WirePolicy = QuantMode.FP16,
                  group_size: int = DEFAULT_GROUP_SIZE, backend: ArrayBackend | None = None,
                  feedback: ErrorFeedback | None = None, stream: Hashable = None) -> Frame:
    backend = backend if backend is not None else get_backend()
    value = backend.array(value)
    header = FrameHeader.from_layout(msg_type, rank_src, step_id, value.shape, backend.dtype(value),
                                     mode, group_size)
    if feedback is not None:
        if header.quant_mode in (QuantMode.RAW, QuantMode.BF16):
            raise ValueError("error feedback requires a floating-point conversion, not bit passthrough")
        return feedback._encode(stream, value, backend, header, group_size)
    return _encode(value, backend, header, group_size)
