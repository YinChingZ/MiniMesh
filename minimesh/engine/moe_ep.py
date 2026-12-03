"""Capacity-aware expert parallelism over sparse point-to-point activation exchanges."""

from collections import Counter, defaultdict
from contextlib import nullcontext
from math import isfinite
from numbers import Real
from struct import Struct

from minimesh.core.backend import get_backend
from minimesh.core.protocol import FrameHeader, MsgType, QuantMode, WirePolicy
from minimesh.engine.expert_placement import ExpertPlacement, ExpertPlacementPlanner
from minimesh.engine.shadow_routing import plan_shadow_routes
from minimesh.engine.qwen_expert import QwenExpertFFN, load_qwen_experts
from minimesh.transport.base import combine

__all__ = ["DenseExpertFFN", "QwenExpertFFN", "DistributedMoELayer", "ExpertPlacement", "ExpertPlacementPlanner",
           "Qwen35MoEEPLayer"]

# The demand report contains common width/dtype/codec/cap and sparse (expert, slots).
_CONFIG = Struct("!IBBd")
_GROUP = Struct("!II")
_SMALL_GROUP = Struct("!BB")
_LENGTH = Struct("!I")


def _encode_counts(ids, experts):
    """Choose the smallest lossless count encoding for this source rank."""
    counts = Counter(ids)
    if max(counts.values(), default=0) <= 255:
        if experts <= len(counts) * _SMALL_GROUP.size:
            return bytes([0, *(counts.get(e, 0) for e in range(experts))])
        if max(counts, default=0) <= 255:
            return b"\x01" + b"".join(_SMALL_GROUP.pack(*item) for item in counts.items())
    return b"\x02" + b"".join(_GROUP.pack(*item) for item in counts.items())


def _decode_counts(packet, experts):
    if not packet:
        raise ValueError("missing MoE histogram encoding")
    mode, data = packet[0], packet[1:]
    if mode == 0 and len(data) == experts:
        return data
    if mode in (1, 2):
        layout = _SMALL_GROUP if mode == 1 else _GROUP
        if len(data) % layout.size == 0:
            counts = dict(layout.iter_unpack(data))
            if len(counts) * layout.size == len(data) and all(counts.values()):
                return counts
    raise ValueError("malformed MoE histogram")


class DenseExpertFFN:
    """A local bias-free expert computing ReLU(x @ up) @ down."""

    def __init__(self, up, down, *, backend=None):
        self.backend = backend if backend is not None else get_backend()
        self.up = self.backend.array(up)
        self.down = self.backend.array(down)
        self.dtype = self.backend.dtype(self.up)
        if (self.dtype not in ("float16", "float32") or self.dtype != self.backend.dtype(self.down)
                or self.up.ndim != 2 or min(self.up.shape) < 1 or self.down.shape != self.up.shape[::-1]):
            raise ValueError("expert weights require matching float [hidden, intermediate] and transposed shapes")

    @property
    def nbytes(self):
        return self.up.nbytes + self.down.nbytes

    def __call__(self, rows):
        b = self.backend
        middle = b.matmul(b.cast(rows, self.dtype), self.up)
        return b.matmul(b.relu(middle), self.down)


class DistributedMoELayer:
    """One rank's resident experts. Replicas must contain the same weights as their primary.

    Local inputs can have different token counts, including zero. All ranks use
    the same placement, feature width, logical dtype, wire mode and step ID.
    A callable expert accepts a matrix of rows and returns one hidden vector
    per row. Both wire directions apply the selected codec to remote rows.
    Resident rows retain their original logical precision throughout.
    """

    def __init__(self, transport, placement, local_experts, *, shared_expert=None, shared_expert_gate=None, stacked_experts=None):
        if placement.world_size != transport.world_size:
            raise ValueError("placement and transport must have the same world_size")
        expected = set(placement.experts_for_rank(transport.rank))
        self.stacked_experts = stacked_experts
        self.local_experts = dict(local_experts)
        if stacked_experts is None and (set(self.local_experts) != expected
                                       or not all(map(callable, self.local_experts.values()))):
            raise ValueError("local_experts must contain one callable per assigned primary or replica")
        self.transport = transport
        self.backend = transport.backend
        self.placement = placement
        if shared_expert_gate is not None and shared_expert is None:
            raise ValueError("shared_expert_gate requires a shared expert")
        self.shared_expert, self.shared_expert_gate = shared_expert, shared_expert_gate
        self.router = None

    @classmethod
    def from_checkpoint(cls, transport, placement, shard, layer_index):
        """Bind only the local primary/shadow experts and replicated router/shared weights."""
        cfg = shard.config
        if shard.backend.name != transport.backend.name or cfg.num_experts != placement.num_experts:
            raise ValueError("checkpoint backend and expert count must agree with the placement")
        ids = placement.experts_for_rank(transport.rank)
        experts, router, shared, gate = load_qwen_experts(shard, layer_index, ids)
        layer = cls(transport, placement, experts, shared_expert=shared, shared_expert_gate=gate)
        layer.router = router
        layer.top_k, layer.norm_topk_prob = cfg.num_experts_per_tok, cfg.norm_topk_prob
        return layer

    def forward_hidden(self, hidden_states, *, step_id, mode=QuantMode.FP16, timeout=30.0,
                       max_local_load_ratio=1.15, routing_plan=None):
        """Evaluate the checkpoint's router, then run the ordinary expert-parallel forward."""
        if self.router is None:
            raise ValueError("forward_hidden requires a checkpoint-backed router")
        options = dict(step_id=step_id, mode=mode, timeout=timeout,
                       max_local_load_ratio=max_local_load_ratio, routing_plan=routing_plan)
        try:
            hidden = self.backend.array(hidden_states)
            with self.transport._span("compute", op="moe_router", step=step_id):
                ids, gates = self._route(hidden)
        except Exception as exc:
            # Participate in input rejection so a bad local router cannot strand other ranks.
            try:
                self.forward(hidden_states, None, None, **options)
            except Exception as rejected:
                raise exc from rejected
            raise
        return self.forward(hidden, ids, gates, **options)

    def _route(self, hidden):
        return self.backend.topk_router(self.router(hidden), self.top_k, self.norm_topk_prob)

    def _combine_shared(self, hidden, routed, dtype):
        shared = self.shared_expert(hidden)
        if self.shared_expert_gate is not None:
            shared = shared * self.backend.sigmoid(self.shared_expert_gate(hidden))
        combined = self.backend.cast(self.backend.add(routed, shared), dtype)
        self.backend.eval(combined)
        return combined

    def _post_exchange(self, packets, destinations, sources, step, kind, mode):
        """Post active edges and return a future. Local tensors stay on this backend."""
        net = self.transport
        incoming = {s: net.recv(s, step, msg_type=kind) for s in sources if s != net.rank}
        sent = [net.send(packets[d], d, step, mode, msg_type=kind) for d in destinations if d != net.rank]

        def finish(results):
            received = dict(zip(incoming, results[len(sent):], strict=True))
            if net.rank in packets:
                received[net.rank] = packets[net.rank]
            return received

        return combine([*sent, *incoming.values()], finish)

    def _control(self, local, step, kind, merge, timeout):
        """Gather bytes at rank zero, merge, and distribute the reply without a self frame."""
        net, be = self.transport, self.backend
        peers = range(1, net.world_size)
        if net.rank:
            value = be.from_bytes(local, (len(local),), "uint8")
            reply = self._post_exchange({0: value}, (0,), (0,), step, kind, QuantMode.RAW).result(timeout)
            return be.to_bytes(reply[0], "uint8")

        incoming = self._post_exchange({}, (), peers, step, kind, QuantMode.RAW).result(timeout)
        problem = None
        try:
            payload = merge([local, *(be.to_bytes(incoming[s], "uint8") for s in peers)])
            FrameHeader.from_layout(kind, net.rank, step, (len(payload),), "uint8", QuantMode.RAW)
        except Exception as exc:
            # Always release peers waiting for a decision, including on oversize metadata.
            payload, problem = b"", exc
        value = be.from_bytes(payload, (len(payload),), "uint8")
        net.send_to_peers(value, peers, step, QuantMode.RAW, msg_type=kind).result(timeout)
        if problem is not None:
            raise problem
        return payload

    def _discover(self, report, step, ratio, timeout):
        def collect(reports):
            if not all(reports):
                return b""
            if any(r[:_CONFIG.size] != reports[0][:_CONFIG.size] for r in reports):
                raise ValueError("MoE width, dtype, wire mode or load ratio differs across ranks")
            return b"".join(_LENGTH.pack(len(r) - _CONFIG.size) + r[_CONFIG.size:] for r in reports)

        data = self._control(report, step, MsgType.MOE_ROUTES, collect, timeout)
        if not data:
            raise ValueError("MoE input validation failed on one or more ranks")
        counts = []
        offset = 0
        for _ in range(self.transport.world_size):
            size, = _LENGTH.unpack_from(data, offset)
            offset += _LENGTH.size
            end = offset + size
            if end > len(data):
                raise ValueError("truncated demand report")
            counts.append(_decode_counts(data[offset:end], self.placement.num_experts))
            offset = end
        if offset != len(data):
            raise ValueError("unexpected trailing demand bytes")
        return plan_shadow_routes(self.placement, counts, ratio)

    def _pack(self, plan, destinations, flat, ids, top_k, step, mode):
        rank = self.transport.rank
        by_edge = defaultdict(lambda: defaultdict(list))
        for slot, (expert, dst) in enumerate(zip(ids, plan.destinations_for(rank, ids), strict=True)):
            by_edge[dst][expert].append(slot)
        inverse = [0] * len(ids)
        batches = {}
        offset = 0
        for dst in destinations:
            groups = by_edge[dst]
            slots = [slot for expert, _ in plan.groups_for(rank, dst) for slot in groups[expert]]
            if dst != rank:
                FrameHeader.from_layout(MsgType.MOE_DISPATCH, rank, step, (len(slots), flat.shape[1]),
                                        self.backend.dtype(flat), mode)
            batches[dst] = self.backend.take_rows(flat, [slot // top_k for slot in slots])
            for packed_index, slot in enumerate(slots, offset):
                inverse[slot] = packed_index
            offset += len(slots)
        return batches, inverse

    def _expert(self, expert, rows, local, dtype, step):
        net = self.transport
        span = (net.tracer.span("compute", op="moe_expert", expert=expert, step=step,
                                rows=rows.shape[0], local_rows=local, remote_rows=rows.shape[0] - local)
                if net.tracer is not None else nullcontext())
        with span:
            value = self.local_experts[expert](rows)
            return self.backend.validate_moe_output(value, *rows.shape, dtype)

    def _local_experts_in_flight(self, plan, local_rows, sources, dtype, step):
        rank = self.transport.rank
        remote_experts = {e for src in sources if src != rank for e, _ in plan.groups_for(src, rank)}
        completed = {}
        offset = 0
        for expert, count in plan.groups_for(rank, rank):
            if expert not in remote_experts:
                completed[expert] = self._expert(expert, local_rows[offset:offset + count], count, dtype, step)
            offset += count
        return completed

    def _run_experts(self, plan, inputs, width, dtype, step, completed):
        be, net = self.backend, self.transport
        if self.stacked_experts is not None:
            return self.stacked_experts(plan, inputs, width, dtype)
        requests = defaultdict(list)
        for src, matrix in sorted(inputs.items()):
            expected = plan.edge_counts[src][net.rank]
            if matrix.shape != (expected, width) or be.dtype(matrix) != dtype:
                raise ValueError(f"incompatible expert dispatch from rank {src}")
            start = 0
            for expert, count in plan.groups_for(src, net.rank):
                requests[expert].append((src, matrix[start:start + count]))
                start += count

        by_source = defaultdict(list)
        for expert, chunks in sorted(requests.items()):
            if expert in completed:
                output = completed[expert]
            else:
                rows = be.concatenate_rows([part for _, part in chunks])
                local = sum(part.shape[0] for src, part in chunks if src == net.rank)
                output = self._expert(expert, rows, local, dtype, step)
            start = 0
            for src, part in chunks:
                end = start + part.shape[0]
                by_source[src].append(output[start:end])
                start = end
        return {src: be.concatenate_rows(chunks) for src, chunks in by_source.items()}

    def forward(self, hidden_states, expert_ids, router_weights, *, step_id, mode=QuantMode.FP16,
                timeout=30.0, max_local_load_ratio=1.15, routing_plan=None):
        """Route [*, hidden] using IDs/weights [*, K] and sum in original slot order in FP32.

        By default all ranks share live histograms and vote on success, including
        ranks with zero tokens. Alternatively every rank may supply the same trusted
        global ShadowRoutePlan. If that plan has no inter-rank edges, independent
        local forwards require no communication and exceptions are rank-local.
        """
        net, be = self.transport, self.backend
        dynamic = routing_plan is None
        problem = None
        status = 0
        try:
            if mode not in (QuantMode.FP16, QuantMode.BF16, QuantMode.INT8, WirePolicy.ADAPTIVE):
                raise ValueError("MoE supports FP16, BF16, INT8 or adaptive wire modes")
            hidden = be.array(hidden_states)
            flat, ids, weights = be.prepare_moe_inputs(hidden, expert_ids, router_weights,
                                                      self.placement.num_experts)
            dtype = be.dtype(flat)
            if dynamic:
                if (isinstance(max_local_load_ratio, bool) or not isinstance(max_local_load_ratio, Real)
                        or not isfinite(max_local_load_ratio) or max_local_load_ratio < 1):
                    raise ValueError("max_local_load_ratio must be finite and >= 1")
                max_local_load_ratio = float(max_local_load_ratio)
                report = _CONFIG.pack(flat.shape[1], {"float16": 0, "float32": 1, "bfloat16": 2}[dtype],
                                      0 if mode == WirePolicy.ADAPTIVE else int(mode), max_local_load_ratio)
                report += _encode_counts(ids, self.placement.num_experts)
                FrameHeader.from_layout(MsgType.MOE_ROUTES, net.rank, step_id, (len(report),),
                                        "uint8", QuantMode.RAW)
        except Exception as exc:
            problem, status, report = exc, 1, b""
        if dynamic:
            try:
                routing_plan = self._discover(report, step_id, max_local_load_ratio, timeout)
            except Exception:
                if problem is not None:
                    raise problem
                raise
        plan = routing_plan
        destinations, sources = plan.peers_for(net.rank)
        try:
            if problem is None:
                if plan.placement != self.placement:
                    raise ValueError("routing_plan must match the layer's expert placement")
                batches, inverse = self._pack(plan, destinations, flat, ids, weights.shape[1], step_id, mode)
        except Exception as exc:
            problem, status = exc, 1
        # A 1-D empty tensor is an abort marker on an otherwise nonempty 2-D edge.
        # Sparse participants still drain both phases before deciding a global error.
        if problem is not None:
            mode = QuantMode.FP16
            batches = dict.fromkeys(destinations, be.zeros((0,), "float16"))
        dispatch = self._post_exchange(batches, destinations, sources, step_id, MsgType.MOE_DISPATCH, mode)
        completed = {}
        if self.stacked_experts is None and problem is None and net.rank in batches and any(src != net.rank for src in sources):
            try:
                completed = self._local_experts_in_flight(plan, batches[net.rank], sources, dtype, step_id)
            except Exception as exc:
                problem, status = exc, 2
        inputs = dispatch.result(timeout)
        outputs = None
        if problem is None and all(x.ndim == 2 for x in inputs.values()):
            try:
                with net._span("compute", op="moe_local_batch", step=step_id):
                    outputs = self._run_experts(plan, inputs, flat.shape[1], dtype, step_id, completed)
            except Exception as exc:
                problem, status = exc, 2
        if outputs is None:
            outputs = dict.fromkeys(sources, be.zeros((0,), "float16"))
        returned = self._post_exchange(outputs, sources, destinations, step_id, MsgType.MOE_RETURN, mode).result(timeout)
        if problem is None and all(x.ndim == 2 for x in returned.values()):
            try:
                for dst, value in returned.items():
                    if value.shape != batches[dst].shape or be.dtype(value) != dtype:
                        raise ValueError(f"incorrect MoE return tensor from rank {dst}")
                packed = be.concatenate_rows([returned[d] for d in destinations]) if destinations else flat[:0]
                out_dtype = "float32" if self.shared_expert is not None and dtype != "bfloat16" else dtype
                result = be.combine_moe(packed, inverse, weights, hidden.shape, out_dtype)
                if self.shared_expert is not None and flat.shape[0]:
                    result = self._combine_shared(hidden, result, dtype)
            except Exception as exc:
                problem, status = exc, 2
        if dynamic or any(plan.remote_routes_by_source):
            votes = self._control(bytes([status]), step_id, MsgType.MOE_STATUS, b"".join, timeout)
            if len(votes) != net.world_size:
                raise ValueError("invalid MoE completion vote")
            failed = [r for r, code in enumerate(votes) if code]
            if failed and problem is None:
                if 1 in votes:
                    raise ValueError(f"MoE input validation failed on ranks {failed}")
                raise RuntimeError(f"MoE computation failed on ranks {failed}")
        if problem is not None:
            raise problem
        return result

class Qwen35MoEEPLayer(DistributedMoELayer):
    """Route with the global native gate, evaluate packed experts by their rank-local slot."""

    def __init__(self, transport, placement, block):
        self.block = block
        self.local_slots = {e: j for j, e in enumerate(placement.experts_for_rank(transport.rank))}
        super().__init__(transport, placement, {}, shared_expert=block.shared_expert,
                         stacked_experts=self._stacked)
        self.router = block.gate
        self.histogram = Counter()

    def _stacked(self, plan, inputs, width, dtype):
        # A source may have a shorter request than its peers. Preserve its
        # original SwitchGLU sorting/kernel decision even when combining edges.
        by_kernel = defaultdict(list)
        rank = self.transport.rank
        for src, rows in inputs.items():
            if rows.shape != (plan.edge_counts[src][rank], width) or self.backend.dtype(rows) != dtype:
                raise ValueError(f"incompatible expert dispatch from rank {src}")
            source_slots = sum(plan.counts_by_source[src])
            sorted_qmm = source_slots >= max(64, 4 * self.placement.num_experts)
            by_kernel[sorted_qmm].append(src)
        outputs = {}
        for sorted_qmm, sources in by_kernel.items():
            indices, spans = [], {}
            for src in sources:
                start = len(indices)
                for expert, count in plan.groups_for(src, rank):
                    indices.extend([self.local_slots[expert]] * count)
                spans[src] = slice(start, len(indices))
            rows = self.backend.concatenate_rows(inputs[src] for src in sources)
            values = self.backend.qwen_local_switch(self.block.switch_mlp, rows, indices, sorted_qmm=sorted_qmm)
            values = self.backend.validate_moe_output(values, len(indices), width, dtype)
            outputs.update((src, values[sl]) for src, sl in spans.items())
        return outputs

    def _route(self, hidden):
        ids, weights = self.backend.qwen_moe_routes(self.router(hidden), self.block.top_k,
                                                    self.block.norm_topk_prob)
        self.histogram.update(ids.reshape(-1).tolist())
        return ids, weights

    def _combine_shared(self, hidden, routed, dtype):
        return self.backend.native_shared_moe(self.block, hidden, routed)

    def forward_hidden(self, hidden_states, *, step_id, max_local_load_ratio=1.15, timeout=30):
        return super().forward_hidden(hidden_states, step_id=step_id, mode=QuantMode.BF16,
                                      max_local_load_ratio=max_local_load_ratio, timeout=timeout)
