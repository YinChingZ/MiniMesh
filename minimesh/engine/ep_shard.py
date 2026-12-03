"""Placement and local expert ID ordering shared by the offline slicer and Metal runner."""

from pathlib import Path
import json

from minimesh.engine.expert_placement import ExpertPlacement
from minimesh.transport.base import validate_world


def placement_from_config(world, count, config=None):
    validate_world(world)
    if isinstance(config, ExpertPlacement):
        if config.world_size != world or config.num_experts != count:
            raise ValueError("supplied placement dimensions disagree with checkpoint or fleet")
        config = {"primaries": config.primaries, "owners": config.owners}
    config = config or {}
    primaries = tuple(config.get("primaries", [e % world for e in range(count)]))
    if len(primaries) != count or any(type(r) is not int or not 0 <= r < world for r in primaries):
        raise ValueError("invalid primary expert owners")
    owners = tuple(tuple(rs) for rs in config.get("owners", [(r,) for r in primaries]))
    if len(owners) != count or any(
        not rs
        or rs[0] != p
        or len(set(rs)) != len(rs)
        or any(type(r) is not int or not 0 <= r < world for r in rs)
        for p, rs in zip(primaries, owners)
    ):
        raise ValueError("invalid expert replica owners")
    if any(not any(r in rs for rs in owners) for r in range(world)):
        raise ValueError("each rank needs at least one resident expert")
    hot = tuple(e for e, rs in enumerate(owners) if len(rs) > 1)
    return ExpertPlacement(primaries, owners, (0,) * world, hot)


def rank_manifest(placement, rank):
    ids = placement.experts_for_rank(rank)
    return dict(
        format_version=1,
        world_size=placement.world_size,
        rank=rank,
        placement=dict(primaries=placement.primaries, owners=placement.owners),
        global_to_local={str(e): i for i, e in enumerate(ids)},
        primary_ids=[e for e in ids if placement.primaries[e] == rank],
        shadow_ids=[e for e in ids if placement.primaries[e] != rank],
    )


def read_rank_manifest(directory, rank, world, count):
    manifest = json.loads((Path(directory) / "ep_shard_manifest.json").read_text())
    placement = placement_from_config(world, count, manifest["placement"])
    expected = rank_manifest(placement, rank)
    if any(manifest.get(k) != v for k, v in json.loads(json.dumps(expected)).items()):
        raise ValueError("rank shard manifest disagrees with the requested fleet or local expert ordering")
    return placement


def ep_directories(directory):
    directory = Path(directory)
    path = directory / "shadow_manifest.json"
    if path.is_file():
        return directory.with_name("moe_q4_ep7"), json.loads(path.read_bytes())
    return directory, None


def shadow_layout(directory, meta, rank, world, layers, count):
    """Validate rank-local shadow order and derive the capacity-aware placement per layer."""
    if not meta:
        return None
    if meta["rank"] != rank or len(meta["hot"]) != layers or len(meta["fleet"]) != world:
        raise ValueError("shadow manifest does not match rank or model")
    if (Path(directory)/"shadow.safetensors").stat().st_size != meta["fleet"][rank]["size"]:
        raise ValueError("shadow weight size differs from the fleet inventory")
    primaries = [e % world for e in range(count)]
    layouts = []
    for row in meta["hot"]:
        owners = [[p] for p in primaries]
        if len(row) != world:
            raise ValueError("shadow layer must list every rank")
        for r, ids in enumerate(row):
            for e in ids:
                if type(e) is not int or not 0 <= e < count or r in owners[e]:
                    raise ValueError("invalid shadow ID or duplicate ownership")
                owners[e].append(r)
        layouts.append(placement_from_config(world, count, dict(primaries=primaries, owners=owners)))
    return layouts
