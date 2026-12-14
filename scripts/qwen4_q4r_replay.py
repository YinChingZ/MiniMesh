"""Replay verified blocks through independently invoked stock layers, one stage in memory."""

import argparse
from contextlib import ExitStack
from collections import defaultdict
import gc
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from minimesh.core.backend import MLXBackend, Qwen4Stage
from scripts.qwen4_q2_rank import start_guard
from scripts.slice_qwen4_pipeline import plan_stages


def digest(mx, value):
    return sha256(memoryview(mx.contiguous(value.astype(mx.float32))).cast("B")).hexdigest()


def replay(source, cases, output):
    from mlx_vlm.models.qwen4_exp import language
    from mlx_vlm.models.qwen4_exp.ple_storage import build_quantized_ple_manifest
    from mlx_vlm.models.switch_layers import SwitchGLU
    from mlx_vlm.speculative.cache_state import start_speculative_cache

    output.mkdir()
    manager = MLXBackend()
    stop, monitor = start_guard(manager, output / "memory.jsonl", strict_swap=True)
    mx = manager._xp
    try:
        ranges, specs = plan_stages(source)
        manifest = output / "ple-store.json"
        build_quantized_ple_manifest(source, manifest)
        banks, results = defaultdict(dict), defaultdict(dict)
        routing, isolated = [], []
        stock_switch = SwitchGLU.__call__
        stock_qmm = mx.quantized_matmul

        def row_qmm(x, *args, **kwargs):
            if x.ndim < 2 or x.size == x.shape[-1]:
                return stock_qmm(x, *args, **kwargs)
            rows = x.reshape(-1, x.shape[-1])
            products = [stock_qmm(rows[i:i+1], *args, **kwargs) for i in range(rows.shape[0])]
            return mx.concatenate(products, axis=0).reshape(*x.shape[:-1], -1)

        def row_experts(module, x, indices):
            return mx.concatenate([stock_switch(module, x[:, i:i+1], indices[:, i:i+1])
                                   for i in range(x.shape[1])], axis=1)

        for rank, spec in enumerate(specs):
            stage = Qwen4Stage(source, rank, ranges,
                               weight_map={r["name"]: r["filename"] for r in spec["active"]},
                               ple_manifest=manifest if "ple" in spec else None)
            for case in cases:
                caches, offset = stage.fresh_state(), 0
                for j, step in enumerate(case["steps"]):
                    ids = step["ids"]
                    length = len(ids)
                    tx = start_speculative_cache(caches, length) if "keep" in step else None
                    inputs = mx.array([ids], dtype=mx.int32)
                    positions = mx.arange(offset, offset+length)[None]
                    hidden = (mx.tile(stage.core.embed_tokens(inputs), (1, 1, stage.stream_count))
                              if rank == 0 else banks[case["name"]].pop(j))
                    for local, (layer, cache) in enumerate(zip(stage.layers, caches, strict=True)):
                        mask = (language._create_qwen3_5_ssm_mask if layer.is_linear
                                else language._create_qwen4_exp_attention_mask)
                        if case.get("routes") and step.get("observe"):
                            def switch(module, value, selected):
                                rows = selected.tolist()[0]
                                routing.append(dict(case=case["name"], step=j,
                                                    layer=ranges[rank][0]+local+1, L=length,
                                                    count=len({e for row in rows for e in row}),
                                                    experts=layer.mlp.num_experts, ids=rows))
                                return stock_switch(module, value, selected)
                            with patch.object(SwitchGLU, "__call__", switch):
                                hidden = layer(hidden, inputs, mask(hidden, cache), cache, positions)
                        elif case.get("rows") and tx is not None:
                            rows = []
                            for i in range(length):
                                x = hidden[:, i:i+1]
                                rows.append(layer(x, inputs[:, i:i+1], mask(x, cache),
                                                  cache, positions[:, i:i+1]))
                            hidden = mx.concatenate(rows, axis=1)
                        else:
                            with ExitStack() as context:
                                if case.get("force_row_quant") and tx is not None:
                                    context.enter_context(patch.object(mx, "quantized_matmul", row_qmm))
                                    context.enter_context(patch.object(SwitchGLU, "__call__", row_experts))
                                hidden = layer(hidden, inputs, mask(hidden, cache), cache, positions)
                    mx.eval(hidden)
                    if not stage.last:
                        banks[case["name"]][j] = hidden
                    elif step.get("project"):
                        if case.get("rows") and tx is not None:
                            logits = mx.concatenate([
                                stage.text.lm_head(stage.core.hyper_connection_mixer(hidden[:, i:i+1]))
                                for i in range(length)], axis=1)
                        else:
                            mixed = stage.core.hyper_connection_mixer(hidden)
                            logits = stage.project_logits(mixed, stage.text.lm_head, 0 if tx else 1)
                            if probe := step.get("probe"):
                                rows = mx.concatenate([stage.text.lm_head(mixed[:, i:i+1])
                                                       for i in range(length)], axis=1)
                                isolated.append(dict(case=case["name"], step=j, probe_ids=probe,
                                                     same_hidden_batch=logits[0, 0, probe].tolist(),
                                                     same_hidden_rows=rows[0, 0, probe].tolist(),
                                                     max_abs_diff=mx.max(mx.abs(
                                                         logits.astype(mx.float32)-rows.astype(mx.float32))).item()))
                        data = dict(sha256=digest(mx, logits), argmax=mx.argmax(logits, axis=-1).tolist()[0])
                        if probe := step.get("probe"):
                            data["probe_logits"] = logits[0, 0, probe].tolist()
                        results[case["name"]][j] = data
                    if tx is not None:
                        tx.commit(step["keep"])
                    offset += step.get("keep", length)
                mx.eval([cache.state for cache in caches])
            del stage, layer
            gc.collect()
            manager.release_allocator()
            print("completed stage",rank,flush=True)
        for name, value in (("logits.json", results), ("routing.json", routing), ("head_probe.json", isolated)):
            (output / name).write_text(json.dumps(value, indent=2)+"\n")
    finally:
        stop.set()
        monitor.join(timeout=3)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("config", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    replay(args.source, json.loads(args.config.read_text()), args.output)
