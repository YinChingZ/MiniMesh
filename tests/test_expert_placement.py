"""Independent resident-byte and small exhaustive assignment oracles."""

from dataclasses import FrozenInstanceError
from itertools import product
from random import Random

import pytest

from minimesh.engine.expert_placement import ExpertPlacementPlanner, PlacementSearchExhausted


def _audit(placement, sizes, budgets):
    for rank, budget in enumerate(budgets):
        local = [e for e in range(len(sizes)) if rank in placement.owners[e]]
        assert placement.experts_for_rank(rank) == tuple(local)
        assert sum(sizes[e] for e in local) == placement.bytes_per_rank[rank] <= budget
        for e in range(len(sizes)):
            dest = placement.rank_for(e, rank)
            assert dest == (rank if e in local else placement.primaries[e])
    for e, owners in enumerate(placement.owners):
        assert owners[0] == placement.primaries[e]
        assert len(owners) == len(set(owners))
        assert all(0 <= rank < placement.world_size for rank in owners)


@pytest.mark.parametrize("world", range(2, 8))
@pytest.mark.parametrize("experts", (64, 128))
def test_uniform_placement_even_for_every_world_size(experts, world):
    size = 512
    budgets = [size * experts] * world
    planner = ExpertPlacementPlanner(experts, world, budgets, size)
    plan = planner.plan()
    assert plan.num_experts == experts and plan.world_size == world and not plan.hot_experts
    assert plan.primaries == tuple(e % world for e in range(experts))
    assert plan == planner.plan()
    _audit(plan, [size] * experts, budgets)
    with pytest.raises(FrozenInstanceError):
        plan.owners = ()


def test_indivisible_primary_weights_and_heterogeneous_capacity():
    sizes = [3, 3, 2, 2, 2]
    budgets = [6, 6]
    plan = ExpertPlacementPlanner(5, 2, budgets, sizes).plan()
    # Greedy distributes the two size-three experts then runs out of space.
    assert plan.primaries[0] == plan.primaries[1] and plan.bytes_per_rank == (6, 6)
    _audit(plan, sizes, budgets)

    planner = ExpertPlacementPlanner(6, 3, [2, 20, 12], 4)
    plan = planner.plan()
    assert plan.bytes_per_rank == (0, 12, 12)
    _audit(plan, [4] * 6, [2, 20, 12])
    # Total capacity is sufficient but two four-byte experts leave disjoint one-byte holes.
    with pytest.raises(MemoryError):
        ExpertPlacementPlanner(3, 2, [5, 5], [4, 4, 2]).plan()


def test_hot_replication_with_exact_byte_charges_and_dense_or_sparse_histogram():
    sizes = [4, 4, 4, 4, 4, 4]
    budgets = [16, 12, 8]
    planner = ExpertPlacementPlanner(6, 3, dict(enumerate(budgets)), sizes)
    pure = planner.plan()
    mixed = planner.plan({0: 10, 1: 10, 3: 1}, top_h=2)
    assert mixed == planner.plan([10, 10, 0, 1, 0, 0], top_h=2)
    assert mixed.primaries == pure.primaries and mixed.hot_experts == (0, 1)
    assert mixed.bytes_per_rank == (12, 12, 8)
    assert all(len(mixed.owners[e]) == 1 for e in range(2, 6))
    assert all(len(mixed.owners[e]) == 2 for e in (0, 1))
    _audit(mixed, sizes, budgets)
    assert planner.plan({0: 1}, top_h=1, replica_copies=0).owners == pure.owners

    roomy = ExpertPlacementPlanner(6, 4, [80] * 4, sizes)
    all_copies = roomy.plan({4: 99, 2: 15}, top_h=2)
    one_copy = roomy.plan({4: 99, 2: 15}, top_h=2, replica_copies=1)
    assert all(len(all_copies.owners[e]) == 4 and len(one_copy.owners[e]) == 2 for e in (2, 4))
    _audit(all_copies, sizes, [80] * 4)
    _audit(one_copy, sizes, [80] * 4)


def test_compares_with_exhaustive_small_assignments():
    rng = Random(20841)
    for _ in range(42):
        n, w = rng.randint(3, 6), 3
        sizes = [rng.randint(1, 7) for _ in range(n)]
        budgets = [rng.randint(2, 12) for _ in range(w)]
        feasible = even = False
        for ranks in product(range(w), repeat=n):
            if all(sum(sizes[e] for e in range(n) if ranks[e] == r) <= budgets[r] for r in range(w)):
                feasible = True
                counts = [ranks.count(r) for r in range(w)]
                if max(counts) - min(counts) <= 1:
                    even = True
                    break
        planner = ExpertPlacementPlanner(n, w, budgets, sizes)
        if not feasible:
            with pytest.raises(MemoryError):
                planner.plan()
            continue
        plan = planner.plan()
        _audit(plan, sizes, budgets)
        counts = [plan.primaries.count(r) for r in range(w)]
        assert (max(counts) - min(counts) <= 1) == even


@pytest.mark.parametrize("bad", ([-1, 0], [2], [float('nan'), 0], {2: 5}, {0: float('inf')}))
def test_rejects_invalid_histograms(bad):
    with pytest.raises(ValueError):
        ExpertPlacementPlanner(2, 2, [10, 10], 3).plan(bad, top_h=1)


def test_heterogeneous_search_limit_preserves_feasible_greedy_and_distinguishes_exhaustion():
    inputs = (5, 3, [15, 15, 17], [9, 7, 8, 8, 10])
    with pytest.raises(PlacementSearchExhausted, match="state limit"):
        ExpertPlacementPlanner(*inputs, max_search_states=1).plan()
    _audit(ExpertPlacementPlanner(*inputs).plan(), inputs[3], inputs[2])
    sizes = [3, 3, 2, 2, 2]
    _audit(ExpertPlacementPlanner(5, 2, [6, 6], sizes, max_search_states=1).plan(), sizes, [6, 6])
    # One nearly full rank makes even placement impossible for these 128 experts.
    sizes = [12 + e % 5 for e in range(128)]
    budgets = [2] + [512] * 6
    plan = ExpertPlacementPlanner(len(sizes), len(budgets), budgets, sizes, max_search_states=1).plan()
    _audit(plan, sizes, budgets)
