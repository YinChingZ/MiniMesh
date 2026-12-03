"""Pre-allocation memory admission for heterogeneous MiniMesh ranks.

All sizes are bytes. Admission reserves 15% of the lesser of the effective
wired budget and observed available memory. A zero Darwin wired override uses
a conservative two-thirds-of-physical default. Swap is recorded independently:
already-swapped pages do not measure the bytes available for another model.
"""

from dataclasses import asdict, dataclass, fields
from decimal import Decimal
from functools import lru_cache
from itertools import accumulate
from operator import index
from pathlib import Path
import platform
import re
import socket
import subprocess

from minimesh.engine.expert_placement import ExpertPlacement, ExpertPlacementPlanner
from minimesh.engine.hybrid_cache import HybridCacheManager
from minimesh.engine.hybrid_pipeline import PipelineLayout
from minimesh.engine.paged_kv import PagedKVCache
from minimesh.engine.safetensors_shard import ShardPlan
from minimesh.transport.base import validate_world


def _size(value, name, minimum=0):
    try:
        result = index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if isinstance(value, bool) or result < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return result


@dataclass(frozen=True)
class NodeProfile:
    physical_bytes: int
    wired_limit_bytes: int = 0
    available_bytes: int | None = None
    swap_used_bytes: int = 0
    pressure: str = "normal"
    platform: str = "synthetic"
    hostname: str = ""
    swap_total_bytes: int = 0

    def __post_init__(self):
        _size(self.physical_bytes, "physical_bytes", 1)
        for name in ("wired_limit_bytes", "swap_used_bytes", "swap_total_bytes"):
            _size(getattr(self, name), name)
        if self.available_bytes is not None:
            _size(self.available_bytes, "available_bytes")
        if self.pressure not in ("normal", "warning", "critical", "unknown"):
            raise ValueError("unrecognized memory pressure level")

    @property
    def effective_wired_limit(self):
        default = self.physical_bytes if self.platform.lower() == "linux" else self.physical_bytes * 2 // 3
        return min(self.physical_bytes, self.wired_limit_bytes or default)

    @property
    def safe_bytes(self):
        limit = self.effective_wired_limit
        if self.available_bytes is not None:
            limit = min(limit, self.available_bytes)
        return limit * 85 // 100

    def as_dict(self):
        return {**asdict(self), "effective_wired_limit": self.effective_wired_limit, "safe_bytes": self.safe_bytes}

    @classmethod
    def from_dict(cls, data):
        return cls(**{f.name: data[f.name] for f in fields(cls) if f.name in data})


def _sysctl(name):
    return subprocess.check_output(["sysctl", "-n", name], text=True, stderr=subprocess.DEVNULL,
                                   timeout=3).strip()


def _darwin_swap(text):
    values = {}
    for key, number, unit in re.findall(r"(total|used|free)\s*=\s*(\d+(?:\.\d+)?)\s*([KMGT]?)", text):
        values[key] = int(Decimal(number) * 1024 ** (" KMGT".index(unit or " ")))
    if not {"used", "total"} <= values.keys():
        raise ValueError("could not parse vm.swapusage")
    return values["used"], values["total"]


def _linux_meminfo(text):
    return {key: int(value) * 1024 for key, value in
            re.findall(r"^([A-Za-z_()]+):\s*(\d+)\s+kB\s*$", text, re.MULTILINE)}


def sample_host_swap_used_bytes():
    """Low-overhead host swap sample for worker telemetry, or None when unavailable."""
    try:
        if platform.system() == "Darwin":
            return _darwin_swap(_sysctl("vm.swapusage"))[0]
        info = _linux_meminfo(Path("/proc/meminfo").read_text())
        return info["SwapTotal"] - info["SwapFree"]
    except (OSError, KeyError, ValueError, subprocess.SubprocessError):
        return None


def probe_local_memory(*, system=None, read_sysctl=None, read_file=None, read_vm_stat=None, hostname=None):
    """Probe the current host. Tests can inject sysctl, vm_stat and procfs providers."""
    system = system or platform.system()
    hostname = hostname if hostname is not None else socket.gethostname()
    read_file = read_file or (lambda path: Path(path).read_text())
    if system == "Darwin":
        sysctl = read_sysctl or _sysctl
        physical = int(sysctl("hw.memsize"))
        try:
            wired = int(sysctl("iogpu.wired_limit_mb")) * 1024**2
        except (OSError, KeyError, subprocess.SubprocessError):
            wired = 0
        swap, swap_total = _darwin_swap(sysctl("vm.swapusage"))
        try:
            level = str(sysctl("kern.memorystatus_vm_pressure_level")).strip().lower()
            pressure = {"1": "normal", "2": "warning", "4": "critical",
                        "normal": "normal", "warning": "warning", "critical": "critical"}.get(level, "unknown")
        except (OSError, KeyError, subprocess.SubprocessError):
            pressure = "unknown"
        available = None
        if read_vm_stat is not None or read_sysctl is None:
            try:
                stats = read_vm_stat() if read_vm_stat else subprocess.check_output(
                    ["vm_stat"], text=True, timeout=3, stderr=subprocess.DEVNULL)
                page_size = re.search(r"page size of (\d+) bytes", stats)
                pages = dict(re.findall(r"Pages (free|inactive):\s*(\d+)", stats))
                if page_size and "free" in pages and "inactive" in pages:
                    available = int(page_size[1]) * sum(map(int, pages.values()))
            except (OSError, subprocess.SubprocessError):
                pass
        return NodeProfile(physical, wired, available, swap, pressure, system, hostname, swap_total)
    if system != "Linux":
        raise ValueError(f"unsupported memory probe platform {system!r}")
    info = _linux_meminfo(read_file("/proc/meminfo"))
    physical = info["MemTotal"]
    available = info.get("MemAvailable", info.get("MemFree", 0))
    # A container's host MemAvailable may exceed the process cgroup budget.
    try:
        maximum = read_file("/sys/fs/cgroup/memory.max").strip()
        if maximum != "max":
            limit = int(maximum)
            current = int(read_file("/sys/fs/cgroup/memory.current"))
            available = min(available, max(0, limit - current))
    except (OSError, KeyError):
        pass
    swap_total = info.get("SwapTotal", 0)
    return NodeProfile(physical, 0, available, swap_total - info.get("SwapFree", 0),
                       "unknown", system, hostname, swap_total)


@dataclass(frozen=True)
class _CheckpointWork:
    layer: tuple
    shared: int
    embedding_import: int
    embedding_head: int
    head: int
    activations: int
    history_per_layer: int
    logits: int
    proposals: int


@dataclass(frozen=True)
class GovernorModel:
    """Local TP-lane weight sizes. layer_bytes includes every expert before EP filtering.

    required_tokens covers the maximum simultaneous prefix plus staged candidates.
    activation_scratch_bytes is a byte reservation per rank or a common value.
    """
    layer_bytes: tuple = ()
    num_kv_heads: int = 1
    head_dim: int = 1
    block_size: int = 16
    required_tokens: int = 1
    max_tree_nodes: int = 0
    activation_scratch_bytes: int | tuple = 0
    tp_size: int = 1
    sink_tokens: int = 0
    quantize: bool = False
    embedding_bytes: int = 0
    head_bytes: int = 0
    shared_weight_bytes: int = 0
    tied_embeddings: bool = False
    draft_weight_bytes: int = 0
    draft_kv_bytes: int = 0
    expert_bytes: tuple = ()
    routing_histogram: object = None
    top_h: int = 0
    replica_copies: int | None = None
    checkpoint_work: _CheckpointWork | None = None
    native_layer_types: tuple = ()
    native_recurrent_state_bytes: int = 0
    chain_window: int = 0
    native_hidden_size: int = 0
    native_sanitizer_bytes: tuple = ()

    def __post_init__(self):
        for name in ("layer_bytes", "expert_bytes"):
            object.__setattr__(self, name, tuple(_size(n, name) for n in getattr(self, name)))
        for name in ("num_kv_heads", "head_dim", "block_size", "tp_size"):
            _size(getattr(self, name), name, 1)
        if max(self.tp_size, self.num_kv_heads) % min(self.tp_size, self.num_kv_heads):
            raise ValueError("KV heads must split evenly across TP lanes or replicate evenly within them")
        for name in ("required_tokens", "max_tree_nodes", "sink_tokens", "embedding_bytes",
                     "head_bytes", "shared_weight_bytes", "chain_window", "draft_weight_bytes", "draft_kv_bytes", "top_h"):
            _size(getattr(self, name), name)

    @classmethod
    def from_checkpoint(cls, loader, **options):
        """Price exactly the loader's native sliced tensors, including affine companions.

        The loader uses equal-width TP partitions or replicated KV heads, so
        lane zero's shapes apply to every lane. This call reads headers only.
        """
        cfg = loader.config
        native = getattr(loader, "model_engine", None) == "mlx_lm"
        tp = options.get("tp_size", 1)
        costs = loader.tensor_footprints(ShardPlan(0, cfg.num_hidden_layers, 0, tp))
        layers = [0] * cfg.num_hidden_layers
        experts = [0] * cfg.num_experts
        # Separate endpoint costs from interior layers. A tied final head may
        # need a whole FP32 embedding cast, while the ingress embeds only its tokens.
        buckets = [[0, 0, 0] for _ in range(len(layers) + 3)]
        conversions = [0] * len(layers)
        embed = head = shared = 0
        for name, size, load, cast, decode in costs:
            if name.startswith("model.embed_tokens."):
                bucket = buckets[-3]
                embed += size
            elif name.startswith(("model.norm.", "lm_head.")):
                bucket = buckets[-2]
                head += size
            elif name.startswith("model.layers."):
                layer = int(name.split(".", 3)[2])
                bucket = buckets[layer]
                layers[layer] += size
                individual = re.search(r"\.mlp\.experts\.(\d+)\.", name)
                if individual:
                    experts[int(individual[1])] += size
                elif re.search(r"\.mlp\.(?:switch_mlp|experts)\.(?:gate_proj|up_proj|gate_up_proj|down_proj)(?:\.|$)", name):
                    if not experts or size % len(experts):
                        raise ValueError(f"invalid expert storage for {name}")
                    for e in range(len(experts)):
                        experts[e] += size // len(experts)
                if native:
                    # Raw HF layouts coexist with stacked/transposed leaves
                    # until this layer is bound and releases its source tensors.
                    is_expert = ".mlp.experts." in name or ".gate_up_proj" in name
                    norm_or_conv = name.endswith((".input_layernorm.weight", ".post_attention_layernorm.weight",
                                                  ".q_norm.weight", ".k_norm.weight", ".conv1d.weight"))
                    if is_expert or (norm_or_conv and loader.native_needs_norm_shift):
                        conversions[layer] += size
            else:
                bucket = buckets[-1]
                shared += size
            bucket[0] = max(bucket[0], load)
            # Native packed/float modules consume their original dtype. The
            # MiniMesh CPU/reference implementation separately promotes tensors.
            bucket[1] += 0 if native else cast
            bucket[2] = max(bucket[2], decode)
        if any(not size for size in layers):
            raise ValueError("checkpoint is missing transformer-layer weights")
        def transient(bucket):
            # No compute is active during import. FP32 casts in one lazy layer
            # may overlap until the engine evaluates the attention or MLP block.
            return max(bucket[0], bucket[1] + bucket[2])
        tree = options.get("max_tree_nodes", 0)
        rows = _size(options.pop("max_forward_tokens", max(1, options.get("required_tokens", 1), tree)),
                     "max_forward_tokens", 1)
        micro = min(rows, _size(options.pop("microbatch_size", rows), "microbatch_size", 1))
        tile = max(micro, options.get("block_size", 16))
        qh = cfg.num_attention_heads // tp
        kw = max(1, cfg.num_key_value_heads // tp) * cfg.head_dim
        # FP32 residual/projection/SwiGLU temporaries, attention scores and
        # gathered pages, a complete tree mask and buffered network activations.
        active = (4 * micro * (16 * cfg.hidden_size + 12 * cfg.intermediate_size // tp
                               + 12 * qh * cfg.head_dim + 8 * kw)
                  + 32 * qh * micro * tile + 24 * tile * qh * cfg.head_dim
                  + 4 * tree * options.get("required_tokens", 1))
        if native:
            # Native full attention gathers the prefix out of its paged store.
            # Reserve FP32 copies for gathering and concatenating the K/V view,
            # plus a dense causal mask and score workspace for the largest call.
            capacity = _size(options.get("required_tokens", 1), "required_tokens", 1)
            active += 32 * capacity * kw + 8 * micro * capacity * (qh + 1)
            if cfg.num_experts:
                active += 32 * micro * (cfg.num_experts + cfg.num_experts_per_tok * cfg.moe_intermediate_size
                                        + cfg.shared_expert_intermediate_size)
            state_bytes = 0
            if loader.native_linear_dims:
                hk, hv, dk, dv, kernel = loader.native_linear_dims
                channels = 2 * hk * dk + hv * dv
                # FP32 bound for convolution history and recurrent accumulator.
                state_bytes = 4 * ((kernel - 1) * channels + hv * dk * dv)
                active += 32 * (micro + kernel) * (channels + hv * dv)
            options.update(native_layer_types=loader.native_layer_types, native_sanitizer_bytes=tuple(conversions),
                           native_recurrent_state_bytes=state_bytes, native_hidden_size=cfg.hidden_size)
        work = _CheckpointWork(tuple(map(transient, buckets[:-3])), transient(buckets[-1]),
                               buckets[-3][0], transient(buckets[-3]), transient(buckets[-2]),
                               active, 16 * max(micro, tree) * kw,
                               (16 * options["chain_window"] if options.get("chain_window") else 48 * (rows + 1)) * cfg.vocab_size, 64 * (tree + 1) * cfg.vocab_size)
        return cls(tuple(layers), cfg.num_key_value_heads, cfg.head_dim, embedding_bytes=embed,
                   head_bytes=head, shared_weight_bytes=shared, tied_embeddings=cfg.tie_word_embeddings,
                   expert_bytes=tuple(experts), checkpoint_work=work, **options)

    def native_cache_bytes(self, start, stop, blocks):
        """Byte ceiling for this stage's paged GQA plus recurrent state/replay storage."""
        if not self.native_layer_types or not 0 <= start <= stop <= len(self.native_layer_types):
            raise ValueError("native cache pricing requires a valid delegated layer span")
        recurrent = self.native_layer_types[start:stop].count("linear_attention")
        attention = stop - start - recurrent
        if self.chain_window:
            # Two preallocated half-precision KV banks. One durable recurrent
            # state, a checkpoint per tentative input and one in-flight result.
            kv = 4 * attention * blocks * self.block_size * self.num_kv_heads * self.head_dim
            return kv + recurrent * (self.chain_window + 2) * self.native_recurrent_state_bytes
        paged = (PagedKVCache.required_bytes(attention, blocks, self.block_size, self.num_kv_heads, self.head_dim,
                                            sink_tokens=self.sink_tokens, quantize=self.quantize,
                                            max_tree_nodes=self.max_tree_nodes) if attention else 0)
        return HybridCacheManager.required_bytes(paged, recurrent * self.native_recurrent_state_bytes,
                                                max_tree_nodes=self.max_tree_nodes, recurrent_layers=recurrent,
                                                hidden_size=self.native_hidden_size, hidden_itemsize=4)

    @classmethod
    def for_experts(cls, num_experts, expert_bytes, **options):
        n = _size(num_experts, "num_experts", 1)
        try:
            index(expert_bytes)
        except TypeError:
            sizes = tuple(expert_bytes)
        else:
            sizes = (expert_bytes,) * n
        if len(sizes) != n:
            raise ValueError("expected one positive byte size per expert")
        sizes = tuple(_size(size, "expert_bytes", 1) for size in sizes)
        return cls(expert_bytes=sizes, **options)


@dataclass(frozen=True)
class RankMemoryPlan:
    rank: int
    shard_plan: ShardPlan | None
    expert_ids: tuple
    weight_bytes: int
    activation_scratch_bytes: int
    kv_bytes: int
    num_blocks: int
    max_blocks: int
    safe_bytes: int

    @property
    def total_bytes(self):
        return self.weight_bytes + self.activation_scratch_bytes + self.kv_bytes

    def as_dict(self):
        return {**asdict(self), "total_bytes": self.total_bytes}


@dataclass(frozen=True)
class SafeShardPlan:
    mode: str
    ranks: tuple
    layer_ranges: tuple
    placement: ExpertPlacement | None = None

    def as_dict(self):
        return {"mode": self.mode, "ranks": [r.as_dict() for r in self.ranks],
                "layer_ranges": self.layer_ranges, "placement": asdict(self.placement) if self.placement else None}


class UnsafeShardPlan(MemoryError):
    """The requested work exceeds at least one current rank budget."""


def checkpoint_stage_workspace(model, start, stop):
    """Model import and device scratch for a contiguous stage."""
    work = model.checkpoint_work
    if work is None:
        return 0, 0
    front, last = start == 0, stop == len(model.layer_bytes)
    import_bytes = max(work.shared, max(work.layer[start:stop], default=0),
                       work.embedding_import if front else 0, work.head if last else 0,
                       work.embedding_head if last and model.tied_embeddings else 0)
    activations = work.activations + (stop - start) * work.history_per_layer
    if model.native_sanitizer_bytes:
        activations += max(max(model.native_sanitizer_bytes[start:stop], default=0),
                           4 * model.native_hidden_size if last else 0)
    if front or last:
        activations += work.logits
    return activations, import_bytes


def full_native_stage_reservation(model):
    """Price the entire rank-local decoder, including transactional continuation."""
    layers = len(model.layer_bytes)
    if not model.native_layer_types or model.tp_size != 1:
        raise ValueError("a local native decoder requires complete layers on one lane")
    blocks = (max(model.required_tokens, model.max_tree_nodes, 1) + model.block_size - 1) // model.block_size
    weights = sum(model.layer_bytes) + model.embedding_bytes + model.head_bytes + model.shared_weight_bytes
    compute, imported = checkpoint_stage_workspace(model, 0, layers)
    return weights, compute + imported, model.native_cache_bytes(0, layers, blocks), blocks


def compute_safe_shard_plan(node_profiles, model_config, mode, *, layer_ranges=None, primary_by_expert=None):
    """Admit a full fleet plan before loading weights or allocating pages.

    DP selects contiguous layer boundaries minimizing the worst rank's budget
    utilization at the requested KV capacity. num_blocks is the right-sized
    allocation. max_blocks is the exact maximum at the same fixed tree size.
    Supplied baseline ownership is re-admitted against the current profiles.
    """
    profiles = tuple(p if isinstance(p, NodeProfile) else NodeProfile.from_dict(p) for p in node_profiles)
    world = len(profiles)
    validate_world(world)
    model = model_config if isinstance(model_config, GovernorModel) else GovernorModel(**model_config)
    if mode not in ("pp_blocking", "pp_overlap_bf16", "pp_adaptive_int8", "pp_adaptive", "speculative", "ep_uniform", "ep_shadow"):
        raise ValueError(f"unknown governed mode {mode!r}")
    if model.native_layer_types and mode.startswith("ep_"):
        raise ValueError("the native mlx-lm delegate requires whole PP layers and all of each layer's experts")
    def label(r):
        p = profiles[r]
        return (f"rank {r} ({p.hostname or 'local'}): safe={p.safe_bytes} B, "
                f"effective_wired={p.effective_wired_limit} B, swap_used={p.swap_used_bytes} B, "
                f"pressure={p.pressure}")
    budgets = [p.safe_bytes for p in profiles]
    for r, p in enumerate(profiles):
        if p.pressure == "critical":
            raise UnsafeShardPlan(f"{label(r)}. Release memory and re-probe the critical-pressure rank")
    try:
        common = index(model.activation_scratch_bytes)
    except TypeError:
        scratch = tuple(_size(n, "activation_scratch_bytes") for n in model.activation_scratch_bytes)
        if len(scratch) != world:
            raise ValueError("activation scratch requires one size per rank")
    else:
        scratch = (_size(common, "activation_scratch_bytes"),) * world
    for r in range(world):
        if scratch[r] > budgets[r]:
            raise UnsafeShardPlan(f"{label(r)}. Activation scratch needs {scratch[r]} B. Reduce the microbatch size")
    layers = len(model.layer_bytes)
    min_blocks = (max(model.required_tokens, model.max_tree_nodes, model.sink_tokens, 1)
                  + model.block_size - 1) // model.block_size
    @lru_cache(maxsize=None)
    def kv(start, stop, blocks):
        if start == stop:
            return 0
        if model.native_layer_types:
            return model.native_cache_bytes(start, stop, blocks)
        return PagedKVCache.required_bytes(stop - start, blocks, model.block_size,
                                           max(1, model.num_kv_heads // model.tp_size), model.head_dim,
                                           sink_tokens=model.sink_tokens, quantize=model.quantize,
                                           max_tree_nodes=model.max_tree_nodes)

    @lru_cache(maxsize=None)
    def workspace(r, start, stop, draft=False):
        if draft:
            proposals = model.checkpoint_work.proposals if model.checkpoint_work is not None else 0
            return max(scratch[r], proposals)
        compute, imported = checkpoint_stage_workspace(model, start, stop)
        if model.chain_window:
            # Binding finishes before prefill/verification starts. Both phases
            # coexist with resident weights and budgeted cache, not with each other.
            return max(scratch[r], compute, imported)
        return max(scratch[r], compute) + imported

    def rank_plan(r, weight, span=None, experts=(), draft=False):
        count = span.layer_stop - span.layer_start if span else 0
        pages = min_blocks if count else 0
        start, stop = (span.layer_start, span.layer_stop) if span else (0, 0)
        needed = model.draft_kv_bytes if draft else kv(start, stop, pages)
        active = workspace(r, span.layer_start if span else 0, span.layer_stop if span else 0, draft)
        available = budgets[r] - weight - active
        if needed > available:
            raise UnsafeShardPlan(f"{label(r)}. Weights={weight}, scratch={active}, KV={needed} B. "
                                  "Reduce context, model size or microbatch, or free rank memory")
        maximum = 0
        if pages:
            stride = kv(start, stop, pages + 1) - needed
            # Recurrent-only ownership needs fixed bytes at every sequence length.
            maximum = pages + (available - needed) // stride if stride else pages
        return RankMemoryPlan(r, span, tuple(experts), weight, active, needed, pages, maximum, budgets[r])

    if mode.startswith("ep_"):
        if layer_ranges is not None:
            raise ValueError("fixed pipeline layer ranges require a pipeline mode")
        if model.tp_size != 1 or not model.expert_bytes:
            raise ValueError("expert placement needs expert byte sizes and one lane per owner")
        common_weights = model.embedding_bytes + model.head_bytes + model.shared_weight_bytes
        if layers:
            unsharded = sum(model.layer_bytes) - sum(model.expert_bytes)
            if unsharded < 0:
                raise ValueError("expert byte totals exceed configured layer weights")
            common_weights += unsharded
        room = []
        for r in range(world):
            left = budgets[r] - common_weights - workspace(r, 0, layers) - kv(0, layers, min_blocks)
            if left < 0:
                raise UnsafeShardPlan(f"{label(r)}. Shared weights, scratch and KV exceed the budget. Reduce context or model size")
            room.append(left)
        planner = ExpertPlacementPlanner(len(model.expert_bytes), world, room, model.expert_bytes)
        try:
            placement = planner.plan(model.routing_histogram, top_h=model.top_h if mode == "ep_shadow" else 0,
                                     replica_copies=model.replica_copies, primary_by_expert=primary_by_expert)
        except MemoryError as exc:
            details = ", ".join(f"{label(r)} (expert capacity={room[r]} B)" for r in range(world))
            raise UnsafeShardPlan(f"{exc}. {details}. Use smaller experts or more rank memory") from exc
        ranks = []
        for r, weight in enumerate(placement.bytes_per_rank):
            experts = placement.experts_for_rank(r)
            plan = ShardPlan(0, layers, expert_ids=experts) if layers else None
            ranks.append(rank_plan(r, common_weights + weight, plan, experts))
        return SafeShardPlan(mode, tuple(ranks), (), placement)

    if primary_by_expert is not None:
        raise ValueError("fixed primary experts require an EP mode")
    first = int(mode == "speculative")
    target_count = world - first
    tp = model.tp_size
    if tp not in (1, 2) or target_count % tp:
        raise ValueError("target rank count must be divisible by pipeline TP size (1 or 2)")
    stages = target_count // tp
    if layers < stages:
        raise ValueError("each target stage requires at least one layer")
    draft_plan = rank_plan(0, model.draft_weight_bytes, draft=True) if first else None
    cumulative = [0, *accumulate(model.layer_bytes)]
    def weights(a, b):
        embedding = a == 0 or (model.tied_embeddings and b == layers)
        return (cumulative[b] - cumulative[a] + model.shared_weight_bytes
                + (model.embedding_bytes if embedding else 0) + (model.head_bytes if b == layers else 0))

    def admit_ranges(ranges):
        layout = PipelineLayout(world, tp_size=tp, draft=bool(first), layer_ranges=ranges)
        plans = [draft_plan] if first else []
        for r in layout.targets:
            span = layout.shard_plan(r, layers)
            weight = weights(span.layer_start, span.layer_stop)
            plans.append(rank_plan(r, weight, span))
        return SafeShardPlan(mode, tuple(plans), layout.layer_ranges)

    if layer_ranges is not None:
        return admit_ranges(layer_ranges)

    # For each prefix length retain the best reachable cut, then extend by one stage.
    states = {0: (0.0, 0.0, ())}
    for stage in range(stages):
        members = range(first + stage * tp, first + (stage + 1) * tp)
        next_states = {}
        for start, (peak, square_sum, path) in states.items():
            for stop in range(start + 1, layers - (stages - stage - 1) + 1):
                if stage == stages - 1 and stop != layers:
                    continue
                working = weights(start, stop) + kv(start, stop, min_blocks)
                if any(working + workspace(r, start, stop) > budgets[r] for r in members):
                    continue
                load = max((working + workspace(r, start, stop)) / max(budgets[r], 1) for r in members)
                candidate = max(peak, load), square_sum + load**2, path + ((start, stop),)
                if stop not in next_states or candidate < next_states[stop]:
                    next_states[stop] = candidate
        if not next_states:
            details = ", ".join(label(r) for r in members)
            raise UnsafeShardPlan(f"no safe contiguous layer split reaches stage {stage} ({details}). "
                                  f"Requested {min_blocks} KV blocks per layer. Reduce context or model size, "
                                  "lower the microbatch scratch, or release node memory")
        states = next_states
    return admit_ranges(states[layers][2])


class MemoryGovernor:
    """Inject a local profile probe and admit a plan from the gathered fleet profiles."""
    def __init__(self, profile_provider=probe_local_memory):
        self._profile_provider = profile_provider

    def probe(self):
        profile = self._profile_provider()
        return profile if isinstance(profile, NodeProfile) else NodeProfile.from_dict(profile)

    compute_safe_shard_plan = staticmethod(compute_safe_shard_plan)
