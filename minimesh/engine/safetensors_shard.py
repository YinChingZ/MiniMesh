"""Local Qwen checkpoint metadata and exact safetensors byte-range loading.

Projection matrices use the checkpoint's [output, input] layout. TP splits Q,
K, V, gate and up on outputs, and attention-output and down on inputs. Both
affine sidecars follow the corresponding packed-weight slice. Packed words
remain uint32 in the loaded shard.
"""

import json
import math
import os
import re
import struct
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from functools import cached_property
from operator import index
from pathlib import Path

from minimesh.core.backend import get_backend
from minimesh.engine.checkpoint_schema import audit_checkpoint


def _int(value, name, minimum=0):
    try:
        n = index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if isinstance(value, bool) or n < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return n


def _object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key {key!r}")
        out[key] = value
    return out


def _text_config(data):
    text = data.get("text_config", data)
    if not isinstance(text, Mapping):
        raise ValueError("text_config must be an object")
    if text is data:
        return data
    # HF wrapper settings are inherited only where the decoder has no override.
    return {**{k: data[k] for k in ("tie_word_embeddings", "model_type") if k in data}, **text}


def _canonical_name(name):
    for prefix in ("model.language_model.", "language_model."):
        if name.startswith(prefix):
            key = name[len(prefix):]
            if key.split(".", 1)[0] in ("layers", "embed_tokens", "norm", "rotary_emb"):
                return "model." + key
            return key
    return name


@dataclass(frozen=True)
class QwenConfig:
    model_type: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    rope_scaling: dict | None
    max_position_embeddings: int
    hidden_act: str
    tie_word_embeddings: bool
    attention_bias: bool
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    norm_topk_prob: bool
    sliding_window: int | None
    use_sliding_window: bool
    max_window_layers: int
    layer_types: tuple | None
    decoder_sparse_step: int
    mlp_only_layers: tuple
    use_qk_norm: bool | None
    rms_norm_add_unit_offset: bool
    unsupported_features: tuple

    def is_moe_layer(self, layer):
        return (bool(self.num_experts) and layer not in self.mlp_only_layers
                and (layer + 1) % self.decoder_sparse_step == 0)

    @classmethod
    def parse(cls, data, *, model_engine="minimesh"):
        data = _text_config(data)
        family = data.get("model_type")
        delegated = model_engine == "mlx_lm"
        native_family = family.removesuffix("_text") if family in ("qwen3_5_text", "qwen3_5_moe_text") else family
        hybrid = delegated and native_family in ("qwen3_next", "qwen3_5", "qwen3_5_moe")
        if delegated and native_family not in ("qwen2", "qwen2_moe", "qwen3", "qwen3_moe",
                                               "qwen3_5", "qwen3_5_moe", "qwen3_next"):
            raise ValueError(f"no pinned mlx-lm decoder for model_type {family!r}")
        if not hybrid and (not isinstance(family, str) or not re.fullmatch(
                r"qwen(?:2|3(?:[_.](?:5|6|8))?)(?:_moe)?(?:_text)?", family)):
            raise ValueError(f"unsupported Qwen model_type {family!r}")
        def positive(key, default=None):
            return _int(data.get(key, default), key, 1)
        hidden = positive("hidden_size")
        heads = positive("num_attention_heads")
        kv = positive("num_key_value_heads", heads)
        if heads % kv or ("head_dim" not in data and hidden % heads):
            raise ValueError("incompatible Qwen hidden size or attention head counts")
        n = positive("num_hidden_layers")
        expert_count = _int(data.get("num_experts", 0), "num_experts")
        if "_moe" in family and not expert_count:
            raise ValueError("Qwen MoE requires positive num_experts")
        top_k = _int(data.get("num_experts_per_tok", 1 if expert_count else 0), "num_experts_per_tok")
        if top_k > expert_count or (expert_count and top_k == 0):
            raise ValueError("invalid Qwen routed expert count")
        ffn = positive("intermediate_size", data.get("moe_intermediate_size"))
        eps = float(data.get("rms_norm_eps", 1e-6))
        rope = data.get("rope_parameters") or {}
        scaling = data.get("rope_scaling") or rope
        if not isinstance(scaling, Mapping) or not isinstance(rope, Mapping):
            raise ValueError("RoPE parameters must be an object")
        theta = float(data.get("rope_theta", rope.get("rope_theta", scaling.get("rope_theta", 10000))))
        if not all(math.isfinite(v) and v > 0 for v in (eps, theta)):
            raise ValueError("invalid RMSNorm epsilon or RoPE base")
        dim = positive("head_dim", hidden // heads)
        features = []
        if dim % 2:
            features.append("rotary head_dim must be even")
        types = data.get("layer_types")
        if types is not None:
            if not isinstance(types, list) or len(types) != n or any(not isinstance(k, str) for k in types):
                raise ValueError("layer_types must list one attention type per decoder layer")
            allowed = {"full_attention", "sliding_attention", "linear_attention"} if hybrid else {
                "full_attention", "sliding_attention"}
            for kind in sorted(set(types) - allowed):
                features.append(f"unsupported attention layer type {kind!r} (requires a different attention kernel)")
            if hybrid:
                interval = positive("full_attention_interval", 4)
                for i, layer_kind in enumerate(types):
                    native_kind = "full_attention" if (i + 1) % interval == 0 else "linear_attention"
                    if native_kind != layer_kind:
                        features.append(f"layer_types[{i}]={layer_kind} disagrees with pinned "
                                        f"full_attention_interval={interval}")
        elif hybrid:
            interval = positive("full_attention_interval", 4)
            types = ["full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(n)]
        elif any(k.startswith("linear_") for k in data) or data.get("full_attention_interval", 1) != 1:
            features.append("linear/hybrid attention (Gated DeltaNet)")
        if "sliding_attention" in (types or ()) or data.get("use_sliding_window"):
            _int(data.get("sliding_window"), "sliding_window", 1)
        kind = scaling.get("rope_type", scaling.get("type", "default"))
        if kind not in ("default", "linear", "yarn"):
            features.append(f"unsupported rope_type {kind!r}")
        if kind in ("linear", "yarn"):
            factor = scaling.get("factor", 1)
            if not isinstance(factor, (int, float)) or not math.isfinite(factor) or factor <= 0:
                features.append("invalid rotary scaling factor")
        if kind == "yarn":
            if theta <= 1:
                features.append("YaRN requires rope_theta > 1")
            for name in ("beta_fast", "beta_slow", "original_max_position_embeddings", "attention_factor"):
                value = scaling.get(name, 1)
                if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                    features.append(f"invalid YaRN parameter {name}")
        if not hybrid and (data.get("partial_rotary_factor", 1) != 1 or scaling.get("partial_rotary_factor", 1) != 1
                           or data.get("rotary_pct", 1) != 1):
            features.append("partial rotary dimensions")
        if any(k in scaling for k in ("full_attention", "sliding_attention", "linear_attention")) or (
                not hybrid and any(k in scaling for k in ("mrope_section", "mrope_interleaved"))):
            features.append("multiaxis or layer-specific RoPE")
        for key in ("attn_output_gate", "attention_output_gate", "use_attention_gate",
                    "rope_interleaved", "use_qk_l2norm"):
            if data.get(key) and not (hybrid and key in ("attn_output_gate", "attention_output_gate", "use_attention_gate")):
                features.append(key)
        if delegated and ("sliding_attention" in (types or ()) or data.get("use_sliding_window")):
            features.append("sliding-window support is unavailable in the pinned native decoder")
        if data.get("hidden_act", "silu") not in ("silu", "swish"):
            features.append(f"unsupported MLP activation {data['hidden_act']!r}")
        if expert_count and (data.get("scoring_func", "softmax") != "softmax"
                             or data.get("routed_scaling_factor", 1) != 1):
            features.append("unsupported expert routing score or scaling")
        mlp_only = tuple(_int(i, "mlp_only_layers") for i in (data.get("mlp_only_layers") or ()))
        if any(i >= n for i in mlp_only):
            raise ValueError("mlp_only_layers index outside decoder layer range")
        if delegated:
            if native_family in ("qwen2_moe", "qwen3_5", "qwen3_5_moe", "qwen3_next") and expert_count and not _int(
                    data.get("shared_expert_intermediate_size", 0), "shared_expert_intermediate_size"):
                features.append("native sparse block requires shared_expert_intermediate_size")
            if native_family in ("qwen2_moe", "qwen3_5_moe", "qwen3_5") and expert_count and (
                    mlp_only or data.get("decoder_sparse_step", 1) != 1):
                features.append("pinned native sparse block requires routed experts in every layer")
            if str(native_family).startswith("qwen2") and data.get("attention_bias") is False:
                features.append("pinned Qwen2 attention requires Q/K/V biases")
            if str(native_family).startswith("qwen2") and heads * dim != hidden:
                features.append("pinned Qwen2 attention requires hidden_size = num_attention_heads * head_dim")
            if native_family == "qwen2_moe" and data.get("tie_word_embeddings"):
                features.append("pinned Qwen2-MoE requires an independent output head")
            if native_family in ("qwen3", "qwen3_moe") and data.get("attention_bias"):
                features.append("pinned Qwen3 attention uses bias-free Q/K/V projections")
        qk_norm = data.get("use_qk_norm", data.get("qk_norm"))
        unit_offset = data.get("rms_norm_add_unit_offset", False)
        if (qk_norm is not None and not isinstance(qk_norm, bool)) or not isinstance(unit_offset, bool):
            raise ValueError("Q/K norm and RMSNorm unit-offset options must be boolean")
        return cls(family, positive("vocab_size"), hidden, ffn, n, heads, kv,
                   dim, eps, theta, dict(scaling) or None,
                   positive("max_position_embeddings", 32768), data.get("hidden_act", "silu"),
                   bool(data.get("tie_word_embeddings", delegated and native_family == "qwen2")),
                   bool(data.get("attention_bias", family.startswith("qwen2"))), expert_count, top_k,
                   _int(data.get("moe_intermediate_size", ffn if expert_count else 0), "moe_intermediate_size"),
                   _int(data.get("shared_expert_intermediate_size", 0), "shared_expert_intermediate_size"),
                   bool(data.get("norm_topk_prob", hybrid and native_family != "qwen3_next")), data.get("sliding_window"),
                   bool(data.get("use_sliding_window", False)), _int(data.get("max_window_layers", n), "max_window_layers"),
                   tuple(types) if types is not None else None,
                   positive("decoder_sparse_step", 1), mlp_only,
                   qk_norm, unit_offset, tuple(features))


@dataclass(frozen=True)
class ShardPlan:
    layer_start: int
    layer_stop: int
    tp_rank: int = 0
    tp_size: int = 1
    expert_ids: tuple[int, ...] | None = None

    def __post_init__(self):
        start = _int(self.layer_start, "layer_start")
        stop = _int(self.layer_stop, "layer_stop")
        rank = _int(self.tp_rank, "tp_rank")
        size = _int(self.tp_size, "tp_size", 1)
        if start > stop or rank >= size:
            raise ValueError("invalid PP bounds or TP rank")
        if self.expert_ids is not None:
            ids = tuple(sorted(_int(e, "expert id") for e in self.expert_ids))
            if len(set(ids)) != len(ids):
                raise ValueError("duplicate expert IDs")
            object.__setattr__(self, "expert_ids", ids)


@dataclass
class LoadedShard:
    config: QwenConfig
    plan: ShardPlan
    tensors: dict
    backend: object
    _affine: dict
    raw_config: dict | None = None
    model_engine: str = "minimesh"
    native_layer_types: tuple = ()
    native_needs_norm_shift: bool = False
    native_activation_dtype: str | None = None

    def quantization(self, prefix):
        """Return (group_size, bits) for a packed projection/embedding, else None."""
        return self._affine.get(prefix)


# Storage dtypes, including packed MLX weights and native Qwen BF16 tensors.
_TYPES = {"BOOL": ("bool", 1), "I8": ("int8", 1), "U8": ("uint8", 1),
          "I16": ("int16", 2), "U16": ("uint16", 2), "I32": ("int32", 4),
          "U32": ("uint32", 4), "I64": ("int64", 8), "U64": ("uint64", 8),
          "F16": ("float16", 2), "BF16": ("bfloat16", 2), "F32": ("float32", 4),
          "F64": ("float64", 8), "F8_E4M3": ("float8_e4m3", 1),
          "F8_E5M2": ("float8_e5m2", 1), "F8_E8M0": ("float8_e8m0", 1)}
_LAYER = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
_EXPERT = re.compile(r"^mlp\.experts\.(\d+)\.")
_STACKED = re.compile(r"^mlp\.(?:switch_mlp|experts)\.(?:gate_proj|up_proj|gate_up_proj|down_proj)(?:\.|$)")
_HEADER_LIMIT = 100_000_000


@dataclass(frozen=True)
class _Tensor:
    path: Path
    offset: int
    dtype: str
    shape: tuple
    itemsize: int


def _header(path):
    with path.open("rb", buffering=0) as file:
        size = os.fstat(file.fileno()).st_size
        prefix = file.read(8)
        if len(prefix) != 8:
            raise ValueError(f"truncated safetensors header in {path.name}")
        length, = struct.unpack("<Q", prefix)
        if not 2 <= length <= min(_HEADER_LIMIT, size - 8):
            raise ValueError(f"invalid safetensors header length in {path.name}")
        header = json.loads(file.read(length), object_pairs_hook=_object)
    return _parse_header(path, header, length, size)


def _parse_header(path, header, length, size):
    if not isinstance(header, dict):
        raise ValueError("safetensors header must be an object")
    base = 8 + length
    tensors = {}
    intervals = []
    for name, descriptor in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(descriptor, dict) or descriptor.get("dtype") not in _TYPES:
            raise ValueError(f"invalid or unsupported dtype for {name}")
        dtype, width = _TYPES[descriptor["dtype"]]
        if not isinstance(descriptor.get("shape"), list):
            raise ValueError(f"invalid safetensors shape for {name}")
        shape = tuple(_int(v, "shape dimension") for v in descriptor["shape"])
        if len(shape) > 32:
            raise ValueError(f"too many dimensions for {name}")
        offsets = descriptor.get("data_offsets")
        if not isinstance(offsets, list) or len(offsets) != 2:
            raise ValueError(f"invalid safetensors offsets for {name}")
        lo, hi = (_int(v, "tensor offset") for v in offsets)
        if hi - lo != math.prod(shape) * width or hi > size - base:
            raise ValueError(f"invalid safetensors extent for {name}")
        tensors[name] = _Tensor(path, base + lo, dtype, shape, width)
        intervals.append((lo, hi))
    end = 0
    for lo, hi in sorted(intervals):
        if lo != end:
            raise ValueError(f"overlap or gap in {path.name} tensor offsets")
        end = hi
    if end != size - base:
        raise ValueError(f"unexpected trailing data in {path.name}")
    return tensors


def _manifest(directory, paths, headers):
    rows, errors = [], []
    for path in sorted(paths):
        try:
            if path not in headers:
                headers[path] = _header(path)
            for name, info in headers[path].items():
                rows.append({"name": name, "canonical_name": _canonical_name(name),
                             "filename": path.relative_to(directory).as_posix(),
                             "shape": info.shape, "dtype": info.dtype, "offset": info.offset,
                             "nbytes": math.prod(info.shape) * info.itemsize})
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(f"{path.name}: {exc}")
    return tuple(rows), tuple(errors)


def _shard_paths(directory, indexed):
    # The model directory and index-referenced shard directories may each contain
    # an extra file. Unrelated nested checkpoint directories are separate models.
    parents = {directory, *(path.parent for path in indexed)}
    return set(indexed).union(path for parent in parents for path in parent.glob("*.safetensors"))


def physical_tensor_manifest(directory, *, allow_incomplete=False):
    """Read physical tensor headers, even for a model with an unsupported text config."""
    directory = Path(directory).resolve()
    idx = directory / "model.safetensors.index.json"
    indexed = set()
    if idx.is_file():
        raw = json.loads(idx.read_bytes(), object_pairs_hook=_object)
        for filename in raw["weight_map"].values():
            relative = Path(filename)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("shard path outside checkpoint")
            indexed.add(directory / relative)
    rows, errors = _manifest(directory, _shard_paths(directory, indexed), {})
    if errors and not allow_incomplete:
        raise ValueError("; ".join(errors))
    return rows


def _expert_runs(ids):
    spans = []
    for expert in ids:
        if spans and spans[-1][1] == expert:
            spans[-1] = (spans[-1][0], expert + 1)
        else:
            spans.append((expert, expert + 1))
    return tuple(spans)


def _ranges(shape, axes):
    """Yield contiguous element spans in result order without materializing row indices."""
    if any(not selected for selected in axes):
        return
    split = next((d for d in reversed(range(len(shape))) if axes[d] != ((0, shape[d]),)), None)
    if split is None:
        yield 0, math.prod(shape)
        return
    trailing = math.prod(shape[split + 1:])
    def descend(axis, offset):
        if axis == split:
            for lo, hi in axes[axis]:
                yield (offset * shape[axis] + lo) * trailing, (hi - lo) * trailing
        else:
            for lo, hi in axes[axis]:
                for i in range(lo, hi):
                    yield from descend(axis + 1, offset * shape[axis] + i)
    yield from descend(0, 0)


class LazyShardLoader:
    """Index-only initialization. load reads and returns only the requested local weights."""
    def __init__(self, directory, *, backend=None, model_engine="minimesh"):
        self.directory = Path(directory).resolve()
        raw = json.loads((self.directory / "config.json").read_bytes(), object_pairs_hook=_object)
        if model_engine not in ("minimesh", "mlx_lm"):
            raise ValueError("model_engine must be minimesh or mlx_lm")
        self.model_engine = model_engine
        self.raw_config = raw
        self.config = QwenConfig.parse(raw, model_engine=model_engine)
        self.backend = backend if backend is not None else get_backend()
        text = _text_config(raw)
        cfg = self.config
        self.native_layer_types = cfg.layer_types or ("full_attention",) * cfg.num_hidden_layers
        self.native_linear_dims = None
        if model_engine == "mlx_lm" and "linear_attention" in self.native_layer_types:
            # Defaults from the pinned qwen3_5.TextModelArgs dataclass. Qwen3Next
            # requires all five explicitly in its model args.
            defaults = (16, 64, 192, 128, 4) if cfg.model_type.startswith("qwen3_5") else (None,) * 5
            names = ("linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim",
                     "linear_value_head_dim", "linear_conv_kernel_dim")
            self.native_linear_dims = tuple(_int(text.get(k, default), k, 1) for k, default in zip(names, defaults))
            hk, hv, _, _, _ = self.native_linear_dims
            if hv % hk:
                raise ValueError("linear_num_value_heads must be divisible by linear_num_key_heads")
        quant = (text.get("quantization") or text.get("quantization_config") or
                 raw.get("quantization") or raw.get("quantization_config") or {})
        if not isinstance(quant, Mapping):
            raise ValueError("quantization config must be an object")
        self._quant = {_canonical_name(k): v for k, v in quant.items()}
        self._text_only = "text_config" in raw and "vision_config" in raw
        self.payload_bytes_read = 0
        self._headers = {}
        self._affine = {}
        self._audit = None
        self._mapping_errors = []
        idx = self.directory / "model.safetensors.index.json"
        if idx.is_file():
            mapping = json.loads(idx.read_bytes(), object_pairs_hook=_object).get("weight_map")
            if not isinstance(mapping, dict) or not mapping:
                raise ValueError("index requires a nonempty weight_map")
            paths = {}
            for filename in set(mapping.values()):
                if not isinstance(filename, str):
                    raise ValueError("safetensors filename must be a string")
                relative = Path(filename)
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError("shard path outside checkpoint")
                # Native HF snapshots store these files as symlinks to the
                # model repository's sibling blobs directory. Preserve the
                # snapshot file path for both index and single-file models.
                paths[filename] = self.directory / relative
            physical = {name: paths[filename] for name, filename in mapping.items()}
        else:
            files = list(self.directory.glob("*.safetensors"))
            if len(files) != 1:
                raise ValueError("expected one safetensors file or model.safetensors.index.json")
            self._headers[files[0]] = _header(files[0])
            physical = dict.fromkeys(self._headers[files[0]], files[0])
        self._files, self._storage_names = {}, {}
        for name, path in physical.items():
            key = _canonical_name(name)
            if key in self._files:
                self._mapping_errors.append(f"{name} and {self._storage_names[key]} name the same tensor")
            self._files[key] = path
            self._storage_names[key] = name
        self._physical_paths = _shard_paths(self.directory, set(physical.values()))
        self.stage_range = None
        self.catalog_only = False
        stage_path = self.directory / "pp_stage.json"
        if stage_path.is_file():
            stage = json.loads(stage_path.read_bytes(), object_pairs_hook=_object)
            rank, ranges = stage["rank"], stage["layer_ranges"]
            self.catalog_only = rank is None
            if (rank is not None and not 0 <= rank < len(ranges)) or ranges[0][0] != 0 or ranges[-1][1] != cfg.num_hidden_layers or any(
                a >= b or (i and a != ranges[i-1][1]) for i, (a, b) in enumerate(ranges)
            ):
                raise ValueError("invalid PP stage partition")
            catalog = stage["catalog"]
            if set(catalog) != {f"stage-{i}.safetensors" for i in range(len(ranges))} or (
                self._physical_paths != {self.directory / name for name in catalog}
            ):
                raise ValueError("PP stage index and header catalog disagree")
            for filename, desc in catalog.items():
                path = self.directory / filename
                self._headers[path] = _parse_header(path, desc["header"], desc["header_bytes"], desc["size"])
            if self.catalog_only:
                return
            self.stage_range = tuple(ranges[rank])
            local = self.directory / f"stage-{rank}.safetensors"
            if self._headers[local] != _header(local):
                raise ValueError("PP resident tensor header differs from the fleet catalog")
            plan = ShardPlan(*self.stage_range)
            if any(self._owned(n, plan) != (path == local) for n, path in self._files.items()):
                raise ValueError("PP resident tensors disagree with layer ownership")

    @cached_property
    def native_needs_norm_shift(self):
        if self.model_engine != "mlx_lm":
            return False
        if self.config.model_type == "qwen3_next":
            return any(n.endswith(".mlp.experts.0.up_proj.weight") for n in self._files)
        return self.config.model_type.startswith("qwen3_5") and any(
            self._info(n).shape[-1] != 1 for n in self._files if n.endswith(".linear_attn.conv1d.weight"))

    @cached_property
    def native_activation_dtype(self):
        if self.model_engine != "mlx_lm":
            return None
        dtype = self._info("model.embed_tokens.weight").dtype
        return self._info("model.embed_tokens.scales").dtype if dtype == "uint32" else dtype

    def _info(self, name):
        if name not in self._files:
            raise ValueError(f"missing checkpoint tensor {name}")
        path = self._files[name]
        if path not in self._headers:
            try:
                self._headers[path] = _header(path)
            except (KeyError, TypeError) as exc:
                raise ValueError(f"invalid safetensors header in {path.name}: {exc}") from exc
        storage_name = self._storage_names[name]
        if storage_name not in self._headers[path]:
            raise ValueError(f"index names {name} in the wrong shard")
        return self._headers[path][storage_name]

    def tensor_manifest(self, *, allow_incomplete=False):
        """Physical tensor inventory, including explicitly unused multimodal weights."""
        rows, errors = _manifest(self.directory, self._physical_paths, self._headers)
        if errors and not allow_incomplete:
            raise ValueError("; ".join(errors))
        return rows

    def audit_schema(self):
        """Check executable text equations, physical headers and index coverage without payload I/O."""
        if self._audit is None:
            rows, errors = _manifest(self.directory, self._physical_paths, self._headers)
            self._audit = audit_checkpoint(self, rows, (*errors, *self._mapping_errors))
        return self._audit

    def checkpoint_metadata(self):
        """Canonical, location-independent descriptors for fleet admission consensus."""
        tensors = []
        for name in sorted(self._files):
            info = self._info(name)
            tensors.append((name, info.path.relative_to(self.directory).as_posix(),
                            info.dtype, info.shape, info.offset))
        metadata = {"config": self.config.__dict__, "quantization": self._quant, "tensors": tensors}
        if self.model_engine == "mlx_lm":
            metadata.update(model_engine=self.model_engine, raw_config=self.raw_config)
        return metadata

    def _quantization(self, prefix):
        if prefix in self._affine:
            return self._affine[prefix]
        w = self._info(prefix + ".weight")
        has_sidecars = any(prefix + "." + suffix in self._files for suffix in ("scales", "biases"))
        if w.dtype != "uint32" and not has_sidecars:
            self._affine[prefix] = None
            return None
        q = self._quant
        if not isinstance(q, Mapping) or not q:
            raise ValueError(f"missing affine quantization configuration for {prefix}")
        override = q.get(prefix, {})
        if not isinstance(override, Mapping):
            raise ValueError(f"invalid affine quantization override for {prefix}")
        group = _int(override.get("group_size", q.get("group_size")), "group_size", 1)
        bits = _int(override.get("bits", q.get("bits")), "bits", 1)
        mode = override.get("mode", q.get("mode", "affine"))
        if mode != "affine" or bits not in (2, 3, 4, 5, 6, 8):
            raise ValueError(f"unsupported affine mode or precision for {prefix}")
        if (self.backend.name == "mlx" or self.model_engine == "mlx_lm") and group not in (32, 64, 128):
            raise ValueError(f"MLX affine group_size {group} for {prefix} is unsupported; use 32, 64 or 128")
        s, b = (self._info(prefix + "." + suffix) for suffix in ("scales", "biases"))
        if (w.dtype != "uint32" or len(w.shape) < 2 or s.shape != b.shape or b.dtype != s.dtype
                or s.dtype not in ("float16", "bfloat16", "float32") or s.shape[:-1] != w.shape[:-1]
                or w.shape[-1] * 32 != s.shape[-1] * group * bits):
            raise ValueError(f"incompatible affine weight/scales/biases for {prefix}")
        self._affine[prefix] = (group, bits)
        return group, bits

    def _owned(self, name, plan):
        if self.model_engine == "mlx_lm" and self.config.tie_word_embeddings and name.startswith("lm_head."):
            return False
        match = _LAYER.match(name)
        if match:
            i = int(match[1])
            if not plan.layer_start <= i < plan.layer_stop:
                return False
            expert = _EXPERT.match(match[2])
            return not expert or plan.expert_ids is None or int(expert[1]) in plan.expert_ids
        if name.startswith("model.embed_tokens."):
            return plan.layer_start == 0 or (self.config.tie_word_embeddings
                                             and plan.layer_stop == self.config.num_hidden_layers)
        if name.startswith(("model.norm.", "lm_head.")):
            return plan.layer_stop == self.config.num_hidden_layers
        # Rotary tables used by older checkpoints belong to every owning stage.
        return name.startswith("model.rotary_emb.")

    def _select(self, name, info, plan):
        shape = info.shape
        axes = [((0, size),) for size in shape]
        layer = _LAYER.match(name)
        suffix = name.rsplit(".", 1)[-1]
        prefix = name.rpartition(".")[0]
        affine = self._quantization(prefix) if suffix in ("weight", "scales", "biases") else None
        if not layer:
            return axes, affine
        stacked = _STACKED.match(layer[2])
        if stacked:
            if not shape or shape[0] != self.config.num_experts:
                raise ValueError(f"invalid stacked expert axis for {name}")
            if plan.expert_ids is not None:
                axes[0] = _expert_runs(plan.expert_ids)
        if plan.tp_size == 1:
            return axes, affine
        proj = prefix.rsplit(".", 1)[-1] if suffix in ("weight", "scales", "biases", "bias") else suffix
        native_hybrid = self.model_engine == "mlx_lm" and self.config.model_type.startswith("qwen3_5")
        if native_hybrid and layer[2].startswith("linear_attn."):
            hk, hv, dk, dv, _ = self.native_linear_dims
            if hk % plan.tp_size or hv % plan.tp_size:
                raise ValueError("linear attention TP split would divide a head")
            if proj in ("in_proj_qkv", "conv1d"):
                runs, offset = [], 0
                for width in (hk * dk, hk * dk, hv * dv):
                    chunk = width // plan.tp_size
                    start = offset + plan.tp_rank * chunk
                    runs.append((start, start + chunk))
                    offset += width
                if offset != shape[0]:
                    raise ValueError(f"incorrect fused QKV channels for {name}")
                axes[0] = tuple(runs)
                return axes, affine
            if proj in ("in_proj_z", "in_proj_a", "in_proj_b", "dt_bias", "A_log"):
                width = hv * dv if proj == "in_proj_z" else hv
                if width != shape[0]:
                    raise ValueError(f"incorrect value head layout for {name}")
                chunk = width // plan.tp_size
                axes[0] = ((chunk * plan.tp_rank, chunk * (plan.tp_rank + 1)),)
                return axes, affine
        column = proj in ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj", "gate_up_proj")
        row = proj in ("o_proj", "down_proj") or (native_hybrid and proj == "out_proj")
        if not column and not row or (row and suffix == "bias"):
            return axes, affine
        axis = -2 if column and suffix != "bias" else -1
        if len(shape) < -axis or (stacked and len(shape) == -axis):
            raise ValueError(f"invalid projection shape for {name}")
        width = shape[axis]
        if column and proj in ("q_proj", "k_proj", "v_proj"):
            q = self.config
            heads = q.num_attention_heads if proj == "q_proj" else q.num_key_value_heads
            if width != heads * q.head_dim * (2 if native_hybrid and proj == "q_proj" else 1):
                raise ValueError(f"attention projection width disagrees with head layout for {name}")
            if proj != "q_proj" and heads < plan.tp_size:
                if plan.tp_size % heads:
                    raise ValueError("KV heads cannot be replicated evenly across the TP group")
                head = plan.tp_rank // (plan.tp_size // heads)
                axes[axis] = ((head * q.head_dim, (head + 1) * q.head_dim),)
                return axes, affine
            if heads % plan.tp_size:
                raise ValueError("attention TP split would divide a head")
        if proj == "gate_up_proj":
            if width % (2 * plan.tp_size):
                raise ValueError(f"unaligned fused gate/up projection for {name}")
            half = width // 2
            chunk = half // plan.tp_size
            lo = plan.tp_rank * chunk
            axes[axis] = ((lo, lo + chunk), (half + lo, half + lo + chunk))
            return axes, affine
        if width % plan.tp_size:
            raise ValueError(f"tensor dimension or quantization group is not TP aligned for {name}")
        if row and affine and suffix == "weight":
            group, bits = affine
            if (width // plan.tp_size * 32) % (group * bits):
                raise ValueError(f"row-parallel slice cuts an affine group in {name}")
        chunk = width // plan.tp_size
        axes[axis] = ((plan.tp_rank * chunk, (plan.tp_rank + 1) * chunk),)
        return axes, affine

    def _requests(self, plan):
        if not isinstance(plan, ShardPlan):
            raise TypeError("expected a ShardPlan")
        if plan.layer_stop > self.config.num_hidden_layers:
            raise ValueError("shard plan exceeds layer count")
        native_tp = (plan.tp_size == 2 and self.config.model_type in ("qwen3_5", "qwen3_5_text")
                     and not self.config.num_experts and self.config.num_key_value_heads % 2 == 0)
        if self.model_engine == "mlx_lm" and ((plan.tp_size != 1 and not native_tp) or plan.expert_ids is not None):
            raise ValueError("the mlx-lm delegate requires whole native layers with tp_size=1 and all experts")
        if plan.expert_ids and plan.expert_ids[-1] >= self.config.num_experts:
            raise ValueError("shard plan exceeds expert count")
        for name in self._files:
            if self._owned(name, plan):
                info = self._info(name)
                axes, quant = self._select(name, info, plan)
                yield name, info, axes, quant

    def tensor_footprints(self, plan):
        """Yield name, resident bytes, extra import bytes, FP32 cast and affine decode work."""
        cpu = self.backend.name == "numpy"
        for name, info, axes, affine in self._requests(plan):
            count = math.prod(sum(b - a for a, b in runs) for runs in axes)
            widened = info.dtype == "bfloat16" and cpu
            resident = count * (4 if widened else info.itemsize)
            payload = count * info.itemsize
            # NumPy adopts ordinary source bytes. MLX can retain them during
            # device import; NumPy BF16 conversion also needs a uint32 temporary.
            loading = min(payload, 4 * 1024**2) + (payload if not cpu or widened else 0)
            if widened:
                loading += resident
            cast = 4 * count if info.dtype in ("float16", "bfloat16") and not widened else 0
            decode = 0
            if affine and name.endswith(".weight") and cpu and count:
                width = sum(b - a for a, b in axes[-1]) * 32 // affine[1]
                cells = min(count * 32 // affine[1], max(1 << 18, width))
                # CPU affine matmul tiles the decoded coefficient matrix.
                decode = 32 * cells + 48 * width
            yield name, resident, loading, cast, decode

    def resident_tensor_bytes(self, plan):
        """Estimate the native resident tensors from headers without reading any payload."""
        return {name: size for name, size, *_ in self.tensor_footprints(plan)}

    def load(self, plan):
        if self.catalog_only:
            raise ValueError("catalog-only draft rank cannot load target weights")
        if self.stage_range and (plan.layer_start, plan.layer_stop) != self.stage_range:
            raise ValueError("requested layers differ from the resident PP stage")
        self.audit_schema().require_supported()
        requests = list(self._requests(plan))
        affine = {name.rpartition(".")[0]: quant for name, _, _, quant in requests if quant is not None}
        result = {}
        with ExitStack() as stack:
            files = {}
            for name, info, axes, _ in requests:
                if info.path not in files:
                    files[info.path] = stack.enter_context(info.path.open("rb", buffering=0))
                fd = files[info.path].fileno()
                shape = tuple(sum(b - a for a, b in runs) for runs in axes)
                data = bytearray(math.prod(shape) * info.itemsize)
                target = memoryview(data)
                cursor = 0
                for element, count in _ranges(info.shape, axes):
                    offset = info.offset + element * info.itemsize
                    remaining = count * info.itemsize
                    while remaining:
                        chunk = os.pread(fd, min(4 * 1024**2, remaining), offset)
                        if not chunk:
                            raise EOFError(f"truncated tensor payload for {name}")
                        n = len(chunk)
                        target[cursor:cursor + n] = chunk
                        del chunk
                        remaining -= n
                        cursor += n
                        offset += n
                        self.payload_bytes_read += n
                result[name] = self.backend.checkpoint_from_bytes(data, shape, info.dtype)
                # Finish the host import while this tensor owns the staging buffer.
                # The governor reserves one such temporary per rank at load time.
                self.backend.eval(result[name])
                del target, data
        return LoadedShard(self.config, plan, result, self.backend, affine, self.raw_config, self.model_engine,
                           self.native_layer_types, self.native_needs_norm_shift, self.native_activation_dtype)
