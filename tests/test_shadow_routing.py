"""Independent assignment oracle for replica capacity and global overflow."""
from collections import Counter
from itertools import product
from random import Random

import pytest

from minimesh.engine.expert_placement import ExpertPlacement
from minimesh.engine.shadow_routing import plan_shadow_routes


def placement(world, owners):
    owners = tuple(tuple(ranks) for ranks in owners)
    return ExpertPlacement(tuple(ranks[0] for ranks in owners), owners, (1,) * world,
                           tuple(i for i, ranks in enumerate(owners) if len(ranks) > 1))


@pytest.mark.parametrize("world", range(2, 8))
def test_hot_source_spills_only_excess_and_preserves_slot_order(world):
    config = placement(world, [tuple(range(world)), (0,)])
    # Cold rows pinned to rank zero consume capacity before its hot replica.
    local_ids = [0, 1, 0] * 12 + [0] * 80
    rows = [Counter(local_ids), *({} for _ in range(world - 1))]
    plan = plan_shadow_routes(config, rows)
    assert plan.cap == (115 * len(local_ids) + 100 * world - 1) // (100 * world)
    assert max(plan.loads) == plan.loads[0] == plan.cap == plan.effective_cap
    assert plan.overflow_routes == len(local_ids) - plan.cap
    assert all(plan.loads)
    destinations = plan.destinations_for(0, local_ids)
    assert len(destinations) == len(local_ids)
    assert all(dst in config.owners[expert] for dst, expert in zip(destinations, local_ids))
    assert tuple(destinations.count(r) for r in range(world)) == plan.loads
    assert plan.edge_counts[0] == plan.loads
    assert sum(plan.remote_routes_by_source) == plan.overflow_routes
    for rank in range(world):
        expected = Counter(expert for dst, expert in zip(destinations, local_ids) if dst == rank)
        assert plan.groups_for(0, rank) == tuple(sorted(expected.items()))
    assert plan == plan_shadow_routes(config, [[104, 12], *([0, 0] for _ in range(world - 1))])


def test_exact_minimum_when_two_owners_cannot_reach_all_ranks():
    config = placement(4, [(1, 2), (1,), (0, 3)])
    plan = plan_shadow_routes(config, [[0, 0, 10], [90, 20, 0], [0] * 3, [0] * 3], 1)
    # The {1,2} cut forces 110 routes into two owners. Single-rank and
    # cluster-average bounds alone would incorrectly declare 30 feasible.
    assert (plan.cap, plan.minimum_feasible_cap, plan.effective_cap) == (30, 55, 55)
    assert plan.loads == (10, 55, 55, 0)
    assert plan.destinations_for(1, [0] * 90 + [1] * 20).count(1) == 55


def test_exhaustive_assignment_oracle():
    rng = Random(40101)
    world = 3
    subsets = [(0,), (1,), (2,), (0, 1), (1, 2), (0, 2), (0, 1, 2)]
    for _ in range(100):
        owners = [tuple(rng.sample(s, len(s))) for s in rng.choices(subsets, k=3)]
        config = placement(world, owners)
        sources = [[rng.randrange(3) for _ in range(rng.randrange(3))] for _ in range(world)]
        plan = plan_shadow_routes(config, [Counter(ids) for ids in sources], rng.choice([1, 1.15]))
        slots = [(r, e) for r, ids in enumerate(sources) for e in ids]
        enumeration = []
        for destinations in product(*(owners[e] for _, e in slots)):
            peak = max(destinations.count(rank) for rank in range(world))
            remote = sum(src != dst for (src, _), dst in zip(slots, destinations))
            enumeration.append((peak, remote))
        exact_minimum = min(peak for peak, _ in enumeration)
        exact_remote = min(remote for peak, remote in enumeration if peak <= max(plan.cap, exact_minimum))
        actual = tuple(dst for src, ids in enumerate(sources) for dst in plan.destinations_for(src, ids))
        assert plan.minimum_feasible_cap == exact_minimum
        assert max(plan.loads) <= plan.effective_cap == max(plan.cap, exact_minimum)
        assert sum(plan.remote_routes_by_source) == exact_remote
        assert plan.loads == tuple(actual.count(rank) for rank in range(world))
        assert all(dst in owners[e] for dst, (_, e) in zip(actual, slots))


def test_balanced_local_primary_and_empty_batches():
    config = placement(3, [(1, 0), (2, 0), (2,)])
    plan = plan_shadow_routes(config, [{0: 2}, {2: 2}, {0: 2}])
    assert plan.loads == (2, 2, 2)
    assert plan.overflow_routes == 0
    assert plan.destinations_for(0, [0, 0]) == (0, 0)
    assert plan.destinations_for(1, [2, 2]) == (2, 2)
    assert plan.destinations_for(2, [0, 0]) == (1, 1)
    plan = plan_shadow_routes(config, [{}, {}, {}])
    assert plan.minimum_feasible_cap == plan.effective_cap == 0
    assert plan.loads == (0, 0, 0)
    assert plan.destinations_for(1, []) == ()


def test_live_histogram_and_validation():
    config = placement(2, [(0, 1), (1,)])
    plan = plan_shadow_routes(config, [{0: 3}, {}])
    for ids in ([], [0, 0, 0, 0], [1, 0, 0], [-1, 0, 0], [2, 0, 0]):
        with pytest.raises(ValueError):
            plan.destinations_for(0, ids)
    for ratio in (float("nan"), float("inf"), True, 0.999):
        with pytest.raises(ValueError, match="ratio"):
            plan_shadow_routes(config, [{}, {}], ratio)
    for rows in ([{}], [{0: -1}, {}], [{2: 0}, {}], [[0], [0]], [{0: 2.4}, {}]):
        with pytest.raises(ValueError):
            plan_shadow_routes(config, rows)
