"""Budgeted placement of expert weights and local-first dispatch decisions."""

from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import islice
from math import isfinite
from numbers import Integral, Real
from operator import index

from minimesh.transport.base import validate_world


class PlacementSearchExhausted(RuntimeError):
    """The bounded heterogeneous packing search could not establish feasibility."""


def _integer(value, name, minimum=0):
    try:
        number = index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if isinstance(value, bool) or number < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return number


def _indexed(values, length, name):
    if isinstance(values, Mapping):
        if len(values) != length or any(i not in values for i in range(length)):
            raise ValueError(f"{name} requires an entry for each index in [0, {length})")
        return tuple(values[i] for i in range(length))
    try:
        values = tuple(islice(values, length + 1))
    except TypeError as exc:
        raise ValueError(f"{name} requires {length} entries") from exc
    if len(values) != length:
        raise ValueError(f"{name} requires {length} entries")
    return values


@dataclass(frozen=True, slots=True)
class ExpertPlacement:
    """owners[e] contains the primary followed by distinct replica ranks."""
    primaries: tuple[int, ...]
    owners: tuple[tuple[int, ...], ...]
    bytes_per_rank: tuple[int, ...]
    hot_experts: tuple[int, ...]

    @property
    def world_size(self):
        return len(self.bytes_per_rank)

    @property
    def num_experts(self):
        return len(self.primaries)

    def _rank(self, rank):
        rank = _integer(rank, "rank")
        if rank >= self.world_size:
            raise ValueError("rank exceeds world_size")
        return rank

    def experts_for_rank(self, rank):
        """Expert IDs whose weights must be loaded on this rank."""
        rank = self._rank(rank)
        return tuple(e for e, ranks in enumerate(self.owners) if rank in ranks)

    def rank_for(self, expert_id, source_rank):
        """Execute locally on any owner. Other sources send to the primary."""
        expert_id = _integer(expert_id, "expert_id")
        if expert_id >= self.num_experts:
            raise ValueError("expert_id outside placement")
        rank = self._rank(source_rank)
        return rank if rank in self.owners[expert_id] else self.primaries[expert_id]


class ExpertPlacementPlanner:
    """Place one primary per expert, then spend spare bytes on top-H replicas.

    Budgets are *available bytes for expert weights* per rank. expert_bytes
    describes one complete resident expert (a common size or per-expert sizes).
    The first choice is even primary counts (difference at most one). Equal-size
    experts use a greedy allocation. For mixed sizes the planner retains a
    legal fallback while searching for an even packing. Each backtracking
    search visits at most max_search_states. Hotness ties break by expert ID.
    """
    def __init__(self, num_experts, world_size, memory_budgets, expert_bytes, *, max_search_states=4096):
        self.world_size = _integer(world_size, "world_size")
        validate_world(self.world_size)
        self.num_experts = _integer(num_experts, "num_experts", 1)
        self.max_search_states = _integer(max_search_states, "max_search_states", 1)
        self.memory_budgets = tuple(_integer(v, "rank memory budget")
                                    for v in _indexed(memory_budgets, self.world_size, "memory_budgets"))
        if isinstance(expert_bytes, Integral):
            self.expert_bytes = (_integer(expert_bytes, "expert size", 1),) * self.num_experts
        else:
            self.expert_bytes = tuple(_integer(v, "expert size", 1)
                                      for v in _indexed(expert_bytes, self.num_experts, "expert_bytes"))

    def _pack(self, order, lower, upper, backtrack=False, best_fit=False):
        """Largest-first search with count and capacity bounds and symmetric-bin pruning."""
        n, w = self.num_experts, self.world_size
        free = list(self.memory_budgets)
        counts = [0] * w
        primaries = [-1] * n
        cheapest = [0]
        for expert in reversed(order):
            cheapest.append(cheapest[-1] + self.expert_bytes[expert])
        # At each depth prefer fewer experts, then fewer used bytes; break further ties
        # by spare capacity for the larger items, then rank. Cache failed capacity states.
        def options(depth):
            remaining = n - depth
            deficits = [max(0, lower - c) for c in counts]
            slots = [min(upper - c, bisect_right(cheapest, f, hi=remaining + 1) - 1)
                     for c, f in zip(counts, free)]
            needed = sum(deficits)
            if needed > remaining or sum(slots) < remaining or any(
                need > allowed for need, allowed in zip(deficits, slots)
            ):
                return ()
            size = self.expert_bytes[order[depth]]
            eligible = [r for r in range(w) if slots[r] and free[r] >= size
                        and (needed < remaining or deficits[r])]
            if best_fit:
                eligible.sort(key=lambda r: (free[r], r))
            else:
                eligible.sort(key=lambda r: (counts[r], self.memory_budgets[r] - free[r], -free[r], r))
            unique = []
            seen = set()
            for rank in eligible:
                key = (free[rank], counts[rank])
                if key not in seen:
                    seen.add(key)
                    unique.append(rank)
            return unique

        # Explicit stack also handles large expert counts without recursion limits.
        stack = []
        failed = set()
        depth = 0
        visited = 0
        while depth < n:
            if len(stack) == depth:
                if backtrack and visited >= self.max_search_states:
                    raise PlacementSearchExhausted(
                        f"packing search reached its state limit ({visited}) without a solution")
                visited += 1
                state = tuple(sorted(zip(free, counts))) if backtrack else None
                candidates = () if state in failed else options(depth)
                stack.append((state, iter(candidates)))
            state, candidates = stack[-1]
            rank = next(candidates, None)
            if rank is None:
                if not backtrack or depth == 0:
                    return None
                failed.add(state)
                stack.pop()
                depth -= 1
                previous = order[depth]
                rank = primaries[previous]
                counts[rank] -= 1
                free[rank] += self.expert_bytes[previous]
            else:
                expert = order[depth]
                primaries[expert] = rank
                counts[rank] += 1
                free[rank] -= self.expert_bytes[expert]
                depth += 1
        return primaries

    def _primary_owners(self):
        if sum(self.expert_bytes) > sum(self.memory_budgets) or max(self.expert_bytes) > max(self.memory_budgets):
            raise MemoryError("expert weights exceed the primary placement budgets")
        order = sorted(range(self.num_experts), key=lambda e: (-self.expert_bytes[e], e))
        floor, rem = divmod(self.num_experts, self.world_size)
        ceiling = floor + bool(rem)
        homogeneous = self.expert_bytes[order[0]] == self.expert_bytes[order[-1]]
        even = self._pack(order, floor, ceiling)
        if even is not None:
            return even
        legal = self._pack(order, 0, self.num_experts)
        if not homogeneous:
            if legal is None:
                legal = self._pack(order, 0, self.num_experts, best_fit=True)
            if legal is not None and all(floor <= legal.count(r) <= ceiling for r in range(self.world_size)):
                return legal
            try:
                even = self._pack(order, floor, ceiling, backtrack=True)
            except PlacementSearchExhausted:
                even = None
            if even is not None:
                return even
            if legal is None:
                # Exhaustion here is inconclusive. Propagate it distinctly from
                # a complete search which proved no legal placements exist.
                legal = self._pack(order, 0, self.num_experts, backtrack=True)
        if legal is not None:
            return legal
        raise MemoryError("no placement fits all indivisible primary experts within the rank budgets")

    def _hot(self, histogram, top_h):
        if histogram is None:
            if top_h:
                raise ValueError("hot replication requires a routing_histogram")
            return ()
        if isinstance(histogram, Mapping):
            dense = [0] * self.num_experts
            for expert, value in histogram.items():
                expert = _integer(expert, "histogram expert ID")
                if expert >= self.num_experts:
                    raise ValueError("histogram expert ID outside placement")
                dense[expert] = value
        else:
            dense = _indexed(histogram, self.num_experts, "routing_histogram")
        masses = []
        for value in dense:
            if isinstance(value, bool) or not isinstance(value, Real) or value < 0:
                raise ValueError("histogram masses must be finite nonnegative numbers")
            mass = int(value) if isinstance(value, Integral) else float(value)
            if not isinstance(mass, int) and not isfinite(mass):
                raise ValueError("histogram masses must be finite nonnegative numbers")
            masses.append(mass)
        return tuple(sorted(range(self.num_experts), key=lambda e: (-masses[e], e))[:top_h])

    def plan(self, routing_histogram=None, *, top_h=0, replica_copies=None, primary_by_expert=None):
        """replica_copies limits *additional* copies per hot expert (default all feasible ranks).

        Priority is hottest first. For a limited number of copies choose the ranks
        with the most remaining memory, breaking ties by rank. A budget shortfall
        skips the replica. Every primary must fit. A supplied primary_by_expert
        retains the comparison run's primary owners under the current budgets.
        """
        top_h = _integer(top_h, "top_h")
        if top_h > self.num_experts:
            raise ValueError("top_h exceeds num_experts")
        copies = self.world_size - 1 if replica_copies is None else _integer(replica_copies, "replica_copies")
        hot = self._hot(routing_histogram, top_h)
        if primary_by_expert is None:
            primaries = self._primary_owners()
        else:
            owners_by_id = _indexed(primary_by_expert, self.num_experts, "primary_by_expert")
            primaries = tuple(_integer(owner, "primary owner rank") for owner in owners_by_id)
            if any(owner >= self.world_size for owner in primaries):
                raise ValueError("primary owner rank exceeds world_size")
        owners = [[rank] for rank in primaries]
        used = [0] * self.world_size
        for expert, rank in enumerate(primaries):
            used[rank] += self.expert_bytes[expert]
        for rank, total in enumerate(used):
            if total > self.memory_budgets[rank]:
                raise MemoryError(f"primary experts on rank {rank} need {total} B "
                                  f"and its current expert budget is {self.memory_budgets[rank]} B")
        for expert in hot:
            size = self.expert_bytes[expert]
            ranks = [r for r, budget in enumerate(self.memory_budgets)
                     if r != primaries[expert] and budget - used[r] >= size]
            ranks.sort(key=lambda r: (used[r] - self.memory_budgets[r], r))
            for rank in ranks[:copies]:
                owners[expert].append(rank)
                used[rank] += size
        return ExpertPlacement(tuple(primaries), tuple(tuple(row) for row in owners), tuple(used), hot)
