"""Capacity-aware token dispatch to resident expert replicas."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from heapq import heappop, heappush
from math import isfinite
from numbers import Real
from operator import index

from minimesh.engine.expert_placement import ExpertPlacement


def _int(value, label):
    try:
        number = index(value)
    except TypeError as exc:
        raise ValueError(f"{label} must be a nonnegative integer") from exc
    if isinstance(value, bool) or number < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return number


def _counts(rows, placement):
    result = []
    for row in rows:
        if isinstance(row, Mapping):
            counts = [0] * placement.num_experts
            for key, count in row.items():
                expert = _int(key, "expert ID")
                if expert >= len(counts):
                    raise ValueError("expert ID outside placement")
                counts[expert] = _int(count, "route count")
        else:
            counts = [_int(value, "route count") for value in row]
            if len(counts) != placement.num_experts:
                raise ValueError("dense histogram needs one count per expert")
        result.append(tuple(counts))
    if len(result) != placement.world_size:
        raise ValueError("expected one routing histogram per source rank")
    return tuple(result)


@dataclass(frozen=True, slots=True)
class ShadowRoutePlan:
    """Integer work quotas for one batch. Loads include all incoming top-k slots.

    overflow_routes counts departures from the uncapped local-or-primary
    assignment, including work diverted from an overloaded nonlocal primary.
    """
    placement: ExpertPlacement
    max_local_load_ratio: float
    counts_by_source: tuple[tuple[int, ...], ...]
    cap: int
    minimum_feasible_cap: int
    effective_cap: int
    loads: tuple[int, ...]
    edge_counts: tuple[tuple[int, ...], ...]
    remote_routes_by_source: tuple[int, ...]
    overflow_routes: int
    _groups: tuple[tuple[tuple[tuple[int, int], ...], ...], ...]
    dispatch_masks: bytes = field(init=False)

    def __post_init__(self):
        # Bit d in source s's byte means that d receives at least one row from s.
        # Every rank derives this from the agreed quotas, including for live discovery.
        masks = bytes(sum(1 << dst for dst, count in enumerate(row) if count) for row in self.edge_counts)
        object.__setattr__(self, "dispatch_masks", masks)

    def peers_for(self, rank):
        """Nonempty destinations and sources, in rank order. The diagonal is local work."""
        rank = self.placement._rank(rank)
        mask = self.dispatch_masks[rank]
        destinations = tuple(dst for dst in range(len(self.dispatch_masks)) if mask & (1 << dst))
        sources = tuple(src for src, route in enumerate(self.dispatch_masks) if route & (1 << rank))
        return destinations, sources

    def groups_for(self, src, dst):
        """Return nonempty (expert ID, row count) groups in packed wire order."""
        return self._groups[self.placement._rank(src)][self.placement._rank(dst)]

    def destinations_for(self, source_rank, flat_expert_ids):
        """Expand quotas in token/slot order, verifying the live histogram."""
        src = self.placement._rank(source_rank)
        runs = [[] for _ in range(self.placement.num_experts)]
        for dst, groups in enumerate(self._groups[src]):
            for expert, amount in groups:
                runs[expert].append([dst, amount])
        for expert, options in enumerate(runs):
            # Consume local, then primary, then other replicas in rank order.
            primary = self.placement.primaries[expert]
            options.sort(key=lambda option: (option[0] != src, option[0] != primary,
                                              option[0]), reverse=True)
        result = []
        for raw_id in flat_expert_ids:
            expert = _int(raw_id, "expert ID")
            if expert >= len(runs) or not runs[expert]:
                raise ValueError("live expert IDs exceed the routing plan histogram")
            dst, remaining = runs[expert][-1]
            result.append(dst)
            if remaining == 1:
                runs[expert].pop()
            else:
                runs[expert][-1][1] -= 1
        if any(runs):
            raise ValueError("live expert IDs do not exhaust the routing plan histogram")
        return tuple(result)


def _minimum_cap(owners, counts, world):
    """Hall's bound is sufficient for this bipartite integral assignment problem.

    For every subset of ranks, all work whose eligible owners lie entirely
    inside that subset must fit. A subset sum transform evaluates these cuts
    in O(world * 2**world), independent of the number of token slots.
    """
    forced = [0] * (1 << world)
    for expert, ranks in enumerate(owners):
        mask = sum(1 << r for r in ranks)
        forced[mask] += sum(row[expert] for row in counts)
    for rank in range(world):
        bit = 1 << rank
        for mask in range(1, len(forced)):
            if mask & bit:
                forced[mask] += forced[mask ^ bit]
    return max((forced[s] + s.bit_count() - 1) // s.bit_count()
               for s in range(1, len(forced)))


@dataclass(slots=True)
class _Edge:
    target: int
    reverse: int
    capacity: int
    cost: int


def _edge(graph, start, target, capacity, cost):
    fwd = _Edge(target, len(graph[target]), capacity, cost)
    rev = _Edge(start, len(graph[start]), 0, -cost)
    graph[start].append(fwd)
    graph[target].append(rev)
    return fwd


def _send_cheapest_flow(graph, sink, demand):
    """Send whole integer quotas using residual paths, including reassignment."""
    potentials = [0] * len(graph)
    while demand:
        distances = [None] * len(graph)
        parents = [None] * len(graph)
        distances[0] = 0
        queue = [(0, 0)]
        while queue:
            distance, start = heappop(queue)
            if distance != distances[start]:
                continue
            for idx, edge in enumerate(graph[start]):
                if not edge.capacity:
                    continue
                target = edge.target
                distance_to_target = distance + edge.cost + potentials[start] - potentials[target]
                if distances[target] is None or distance_to_target < distances[target]:
                    distances[target] = distance_to_target
                    parents[target] = (start, idx)
                    heappush(queue, (distance_to_target, target))
        if parents[sink] is None:
            raise RuntimeError("expert routes unexpectedly exceed the feasible capacity")
        for node, distance in enumerate(distances):
            if distance is not None:
                potentials[node] += distance
        transfer = demand
        node = sink
        while node:
            start, idx = parents[node]
            transfer = min(transfer, graph[start][idx].capacity)
            node = start
        node = sink
        while node:
            start, idx = parents[node]
            edge = graph[start][idx]
            edge.capacity -= transfer
            graph[node][edge.reverse].capacity += transfer
            node = start
        demand -= transfer


def _rebalance(placement, counts, cap, total):
    world = placement.world_size
    fixed_load = [0] * world
    allocations = {}
    # Experts with the same legal destinations and source have identical costs.
    # Combine their demands to keep the graph small even with hundreds of experts.
    movable = defaultdict(list)
    for src, row in enumerate(counts):
        for expert, count in enumerate(row):
            if count:
                owners = placement.owners[expert]
                if len(owners) == 1:
                    fixed_load[owners[0]] += count
                    allocations[src, expert] = [(owners[0], count)]
                else:
                    key = (src, owners[0], tuple(sorted(owners)))
                    movable[key].append((expert, count))

    rank_start = 1 + len(movable)
    sink = rank_start + world
    graph = [[] for _ in range(sink + 1)]
    # One saved network trip outweighs all lower-priority tie breakers for
    # the entire batch. Within that optimum, favor idle owners in load bands.
    remote_cost = (2 * world + 1) * total + 1
    demand_edges = {}
    for node, (key, experts) in enumerate(movable.items(), 1):
        src, primary, owners = key
        count = sum(amount for _, amount in experts)
        _edge(graph, 0, node, count, 0)
        edges = []
        for dst in sorted(owners, key=lambda r: (r != src, r != primary, r)):
            cost = remote_cost * (src != dst) + int(src != dst and dst != primary)
            edges.append((dst, _edge(graph, node, rank_start + dst, count, cost)))
        demand_edges[key] = edges
    ceiling = min(total, cap)
    width = (ceiling + world - 1) // world
    for dst, committed in enumerate(fixed_load):
        for level, lower in enumerate(range(0, ceiling, width)):
            available = min(lower + width, ceiling) - max(committed, lower)
            if available > 0:
                _edge(graph, rank_start + dst, sink, available, 2 * level)
    _send_cheapest_flow(graph, sink, total - sum(fixed_load))
    for key, experts in movable.items():
        src = key[0]
        # The reverse residual of a cohort-to-rank edge is its final flow.
        quotas = iter((dst, graph[edge.target][edge.reverse].capacity)
                      for dst, edge in demand_edges[key] if graph[edge.target][edge.reverse].capacity)
        remaining = 0
        for expert, count in experts:
            destinations = []
            while count:
                if not remaining:
                    dst, remaining = next(quotas)
                batch = min(count, remaining)
                destinations.append((dst, batch))
                remaining -= batch
                count -= batch
            allocations[src, expert] = destinations
    return allocations


def plan_shadow_routes(placement, counts_by_source, max_local_load_ratio=1.15):
    """Plan one batch from *global* top-k slot counts, without dropping tokens.

    Source histograms may be sparse expert-to-count mappings or dense rows.
    The requested capacity is ceil(ratio * total assignments / world_size).
    Fixed owners can make this infeasible. In that case the plan uses the exact
    minimum feasible peak, includes this bound in its diagnostics, and maximizes
    the number of local assignments under the effective cap. If the local-first
    allocation already fits, its existing primary choices are preserved.
    """
    if (isinstance(max_local_load_ratio, bool) or not isinstance(max_local_load_ratio, Real)
            or not isfinite(max_local_load_ratio) or max_local_load_ratio < 1):
        raise ValueError("max_local_load_ratio must be finite and >= 1")
    counts = _counts(counts_by_source, placement)
    world = placement.world_size
    total = sum(map(sum, counts))
    ratio = Fraction(str(max_local_load_ratio))
    cap = -(-(ratio.numerator * total) // (world * ratio.denominator))
    minimum = _minimum_cap(placement.owners, counts, world)
    effective = max(minimum, cap)
    allocations = {}
    baseline_load = [0] * world
    for src, row in enumerate(counts):
        for expert, count in enumerate(row):
            if count:
                preferred = src if src in placement.owners[expert] else placement.primaries[expert]
                allocations[src, expert] = [(preferred, count)]
                baseline_load[preferred] += count
    if max(baseline_load) > effective:
        allocations = _rebalance(placement, counts, effective, total)

    groups = [[[] for _ in range(world)] for _ in range(world)]
    loads = [0] * world
    overflow = 0
    for src, row in enumerate(counts):
        for expert, count in enumerate(row):
            if count:
                preferred = src if src in placement.owners[expert] else placement.primaries[expert]
                for dst, amount in allocations[src, expert]:
                    groups[src][dst].append((expert, amount))
                    loads[dst] += amount
                    if dst != preferred:
                        overflow += amount
    groups = tuple(tuple(tuple(items) for items in row) for row in groups)
    edges = tuple(tuple(sum(amount for _, amount in items) for items in row) for row in groups)
    remote = tuple(sum(row) - row[src] for src, row in enumerate(edges))
    return ShadowRoutePlan(placement, float(max_local_load_ratio), counts, cap, minimum, effective,
                           tuple(loads), edges, remote, overflow, groups)
