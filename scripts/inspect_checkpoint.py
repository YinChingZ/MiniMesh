#!/usr/bin/env python3
"""Inspect local safetensors metadata and model MiniMesh rank memory before launch."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path

from minimesh.core.memory_governor import GovernorModel, NodeProfile, UnsafeShardPlan, compute_safe_shard_plan
from minimesh.engine.safetensors_shard import LazyShardLoader
from minimesh.transport.base import MIN_WORLD_SIZE, validate_world


@dataclass(frozen=True)
class _StorageProfile:
    # tensor_footprints needs only the target storage ABI. No MLX import or device allocation.
    name: str


def _plan(loader, profiles, layout, tp, context, prefill, micro, block, tree_nodes):
    cfg = loader.config
    world = len(profiles)
    if layout == "EP" and not cfg.num_experts:
        return {"status": "not_applicable", "reason": "Dense checkpoint has no routed experts", "ranks": []}
    draft = int(layout == "Speculative PP" or (layout == "TPxPP" and world % tp != 0))
    target_count = min((world - draft) // tp, cfg.num_hidden_layers) * tp
    active = world if layout == "EP" else draft + target_count
    if active < 2:
        return {"status": "unavailable", "reason": "Fewer than two active ranks for this topology", "ranks": []}
    mode = "ep_uniform" if layout == "EP" else ("speculative" if draft else "pp_blocking")
    tree = tree_nodes if draft else 0
    scratch = 0
    if draft:
        # Same context-only draft and speculative probability buffers used by the runner.
        scratch = (128 * 1024 + 48 * tree * cfg.vocab_size + 128 * context,) + (0,) * (active - 1)
    elif layout == "EP":
        # Worst-case concentration of all ranks' top-k routes at one expert owner.
        routed = world * min(micro, prefill) * cfg.num_experts_per_tok
        scratch = routed * (32 * cfg.hidden_size + 64) + 128 * 1024
    model = GovernorModel.from_checkpoint(
        loader, tp_size=tp, required_tokens=context + tree, block_size=block, max_tree_nodes=tree,
        max_forward_tokens=max(tree, prefill), microbatch_size=max(tree, micro), activation_scratch_bytes=scratch,
    )
    reason = None
    try:
        plan = compute_safe_shard_plan(profiles[:active], model, mode)
    except UnsafeShardPlan as error:
        # Still show ownership and required bytes when the provided ranks cannot admit
        # the request. The alternate cut uses generous equal budgets only for sizing.
        reason = str(error)
        sizing = NodeProfile(physical_bytes=2**62, wired_limit_bytes=2**62)
        plan = compute_safe_shard_plan([sizing] * active, model, mode)
    rows = []
    for p in plan.ranks:
        shard = p.shard_plan
        rows.append({
            "rank": p.rank, "role": "expert" if layout == "EP" else "draft" if shard is None else "target",
            "layers": [shard.layer_start, shard.layer_stop] if shard else None,
            "tp_rank": shard.tp_rank if shard else None, "expert_ids": list(p.expert_ids),
            "weight_bytes": p.weight_bytes, "scratch_bytes": p.activation_scratch_bytes,
            "kv_bytes": p.kv_bytes, "total_bytes": p.total_bytes, "safe_bytes": profiles[p.rank].safe_bytes,
            "headroom_bytes": profiles[p.rank].safe_bytes - p.total_bytes,
        })
    for rank in range(active, world):
        rows.append(dict(rank=rank, role="idle", layers=None, tp_rank=None, expert_ids=[], weight_bytes=0,
                         scratch_bytes=0, kv_bytes=0, total_bytes=0, safe_bytes=profiles[rank].safe_bytes,
                         headroom_bytes=profiles[rank].safe_bytes))
    status = "fits"
    if reason:
        status = "critical_pressure" if any(p.pressure == "critical" for p in profiles[:active]) else "over_budget"
    return {"status": status, "reason": reason,
            "active_ranks": active, "tp_size": tp, "stage_ranges": list(plan.layer_ranges), "ranks": rows}


def inspect_checkpoint(directory, *, world_size=None, tp_size=2, backend="mlx", model_engine="minimesh", context_tokens=None,
                       prefill_tokens=None, microbatch_size=128, block_size=32, tree_nodes=6,
                       profiles=None, node_gib=16, wired_limit_gib=0):
    """Return schema issues and byte estimates. Never load a tensor or run a model."""
    if world_size is None:
        world_size = len(profiles) if profiles is not None else MIN_WORLD_SIZE
    validate_world(world_size)
    if tp_size not in (1, 2) or backend not in ("numpy", "mlx"):
        raise ValueError("tp_size must be 1 or 2 and backend must be numpy or mlx")
    for name, value in (("context_tokens", context_tokens), ("prefill_tokens", prefill_tokens),
                        ("microbatch_size", microbatch_size), ("block_size", block_size), ("tree_nodes", tree_nodes)):
        if value is not None and (type(value) is not int or value < (0 if name == "tree_nodes" else 1)):
            raise ValueError(f"invalid {name}")
    if profiles is None:
        if (not math.isfinite(node_gib) or node_gib <= 0 or not math.isfinite(wired_limit_gib)
                or wired_limit_gib < 0):
            raise ValueError("node GiB must be positive and the wired override nonnegative")
        profiles = [NodeProfile(int(node_gib * 2**30), int(wired_limit_gib * 2**30), platform="darwin")
                    for _ in range(world_size)]
        profile_source = "modeled M4 nodes"
    else:
        if len(profiles) != world_size:
            raise ValueError("provide one rank-ordered node profile per rank")
        profiles = [p if isinstance(p, NodeProfile) else NodeProfile.from_dict(p) for p in profiles]
        profile_source = "supplied profiles"
    directory = Path(directory).expanduser().resolve()
    report = {"directory": str(directory), "world_size": world_size, "backend_cost_model": backend,
              "model_engine": model_engine,
              "profile_source": profile_source, "profiles": [p.as_dict() for p in profiles],
              "plans": {}, "fitting_plans": [], "payload_bytes_read": 0, "ready": False}
    try:
        loader = LazyShardLoader(directory, backend=_StorageProfile(backend), model_engine=model_engine)
    except ValueError as error:
        # Even an unrecognized architecture should tell the operator which tensors
        # are present. Inventory stays independent of executable model support.
        from minimesh.engine.safetensors_shard import physical_tensor_manifest
        manifest = physical_tensor_manifest(directory)
        report.update(tensor_count=len(manifest), disk_payload_bytes=sum(t["nbytes"] for t in manifest),
                      schema=dict(supported=False, unknown=sorted(t["name"] for t in manifest),
                                  missing=[], incompatible=[str(error)], ignored=[]))
        return report
    audit = loader.audit_schema()
    manifest = loader.tensor_manifest(allow_incomplete=not audit.supported)
    report.update(model_type=loader.config.model_type, tensor_count=len(manifest),
                  disk_payload_bytes=sum(t["nbytes"] for t in manifest),
                  schema={"supported": audit.supported, **{k: list(getattr(audit, k))
                          for k in ("unknown", "missing", "incompatible", "ignored")}})
    if not audit.supported:
        return report
    cfg = loader.config
    context = context_tokens or min(2048, cfg.max_position_embeddings)
    prefill = prefill_tokens or min(256, context)
    if prefill > context or context > cfg.max_position_embeddings:
        raise ValueError("prefill must fit the requested context and checkpoint position limit")
    report.update(context_tokens=context, prefill_tokens=prefill, microbatch_size=microbatch_size,
                  block_size=block_size, speculative_tree_nodes=tree_nodes,
                  interpretation="Weights are resident bytes for the header-defined shards. KV and scratch "
                  "are governor reservations. Live process RSS and wired usage require worker measurements.")
    if model_engine == "mlx_lm":
        report["execution_note"] = ("Native stages own complete decoder layers including all routed experts. "
                                    "Cache estimates include paged attention and recurrent state replay.")
    elif cfg.num_experts:
        report["execution_note"] = ("EP prices routed experts on their owners and replicates shared tensors. "
                                    "The EP benchmark runs a synthetic routed layer. The end-to-end generation "
                                    "benchmark currently requires a dense checkpoint.")
    layouts = [("PP", 1), ("TPxPP", tp_size), ("EP", 1)]
    if model_engine == "mlx_lm":
        layouts.append(("Speculative PP", 1))
    for name, lanes in layouts:
        try:
            plan = _plan(loader, profiles, name, lanes, context, prefill, microbatch_size, block_size, tree_nodes)
        except (ValueError, RuntimeError, MemoryError) as error:
            plan = {"status": "unavailable", "reason": str(error), "ranks": []}
        report["plans"][name] = plan
    report["payload_bytes_read"] = loader.payload_bytes_read
    report["fitting_plans"] = [name for name, plan in report["plans"].items() if plan["status"] == "fits"]
    report["ready"] = bool(report["fitting_plans"])
    return report


def _text(report):
    schema = report["schema"]
    print(f"{report.get('model_type', 'Unsupported checkpoint')} | {report['tensor_count']} physical tensors | "
          f"{report['disk_payload_bytes']:,} payload bytes | {report['payload_bytes_read']} payload bytes read")
    for group in ("unknown", "missing", "incompatible", "ignored"):
        for detail in schema[group]:
            print(f"{group}: {detail}")
    if not schema["supported"]:
        return
    print(report["interpretation"])
    print("Fits the supplied budgets: " + (", ".join(report["fitting_plans"]) or "none"))
    print(f"{report['backend_cost_model']} | {report['profile_source']} | {report['context_tokens']} context tokens")
    if "execution_note" in report:
        print(report["execution_note"])
    for layout, plan in report["plans"].items():
        print(f"\n{layout}   {plan['status']}" + (f"   {plan['reason']}" if plan.get("reason") else ""))
        if not plan["ranks"]:
            continue
        print("rank  role    layers [start,stop)  lane    weights B    scratch B         KV B      total B   headroom B")
        for row in plan["ranks"]:
            span = str(row["layers"]) if row["layers"] else "—"
            lane = str(row["tp_rank"]) if row["tp_rank"] is not None else "—"
            print(f"{row['rank']:4}  {row['role']:6}  {span:19}  {lane:>4}  "
                  + "  ".join(f"{row[key]:11,}" for key in
                              ("weight_bytes", "scratch_bytes", "kv_bytes", "total_bytes", "headroom_bytes")))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--world-size", type=int, help="rank count (defaults to the profile count, or two)")
    parser.add_argument("--tp-size", type=int, choices=(1, 2), default=2)
    parser.add_argument("--backend", choices=("numpy", "mlx"), default="mlx", help="target storage cost model")
    parser.add_argument("--model-engine", choices=("minimesh", "mlx_lm"), default="minimesh",
                        help="decoder implementation used for schema and memory admission")
    parser.add_argument("--context-tokens", type=int)
    parser.add_argument("--prefill-tokens", type=int)
    parser.add_argument("--microbatch-size", type=int, default=128)
    parser.add_argument("--block-size", type=int, default=32)
    parser.add_argument("--tree-nodes", type=int, default=6)
    parser.add_argument("--node-gib", type=float, default=16)
    parser.add_argument("--wired-limit-gib", type=float, default=0, help="0 uses the governor's Darwin default")
    parser.add_argument("--profiles-json", type=Path, help="JSON list of rank-ordered NodeProfile dictionaries")
    parser.add_argument("--json", action="store_true", help="write the complete machine-readable report to stdout")
    args = vars(parser.parse_args(argv))
    directory, flag = args.pop("directory"), args.pop("model_dir")
    if (directory is None) == (flag is None):
        parser.error("supply a directory or --model-dir")
    profiles, json_mode = args.pop("profiles_json"), args.pop("json")
    try:
        if profiles:
            args["profiles"] = json.loads(profiles.read_text())
        report = inspect_checkpoint(directory or flag, **args)
    except (OSError, ValueError, TypeError, KeyError) as error:
        if json_mode:
            print(json.dumps({"ready": False, "error": str(error)}))
        else:
            print(f"Preflight failed: {error}")
        return 2
    if json_mode:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        _text(report)
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
