"""Evaluate the stock text decoder with one native weight stage resident."""

import gc
import json
from pathlib import Path
from sys import argv

from mlx_vlm.models.base import project_logits
from mlx_vlm.models.qwen4_exp import language
from mlx_vlm.models.qwen4_exp.ple_storage import build_quantized_ple_manifest

from minimesh.core.backend import MLXBackend, Qwen4Stage
from scripts.qwen4_q2_rank import start_guard
from scripts.slice_qwen4_pipeline import plan_stages


def main(source, tape_path, output):
    output.mkdir()
    tape = json.loads(tape_path.read_text())
    backend = MLXBackend()
    mx = backend._xp
    ranges, specs = plan_stages(source)
    manifest = output / 'ple-store.json'
    build_quantized_ple_manifest(source, manifest)
    stop, monitor = start_guard(backend, output / 'memory.jsonl', strict_swap=True)
    try:
        states = {}
        exact = language._QWEN4_BATCH_INVARIANT_FORWARD
        for rank, spec in enumerate(specs):
            stage = Qwen4Stage(source, rank, ranges,
                               weight_map={row['name']: row['filename'] for row in spec['active']},
                               ple_manifest=manifest if 'ple' in spec else None)
            for case in tape:
                states.setdefault(case['name'], {})
                bank = states[case['name']]
                caches = stage.fresh_state()
                position = 0
                for step, rows in enumerate(case['inputs']):
                    ids = mx.array(rows, dtype=mx.int32)
                    batch, length = ids.shape
                    positions = mx.broadcast_to(mx.arange(position, position+length)[None, :],
                                                (batch, length))
                    if rank == 0:
                        hidden = mx.tile(stage.core.embed_tokens(ids), (1, 1, stage.stream_count))
                    else:
                        hidden = bank.pop(step)
                    attention = next((c for layer, c in zip(stage.layers, caches) if not layer.is_linear), None)
                    recurrent = next((c for layer, c in zip(stage.layers, caches) if layer.is_linear), None)
                    invariant = length == 1 and stage.invariant_decode
                    make_attention = (language._create_qwen3_5_attention_mask if invariant
                                      else language._create_qwen4_exp_attention_mask)
                    attention_mask = make_attention(hidden, attention)
                    ssm_mask = language._create_qwen3_5_ssm_mask(hidden, recurrent)
                    for layer, cache in zip(stage.layers, caches, strict=True):
                        mask = ssm_mask if layer.is_linear else attention_mask
                        if invariant:
                            hidden = exact._layer(layer, hidden, ids, mask, cache, positions)
                        else:
                            hidden = layer(hidden, ids, mask=mask, cache=cache, position_ids=positions)
                    mx.eval(hidden)
                    if stage.last:
                        if invariant:
                            logits = exact._linear(stage.text.lm_head,
                                                   exact._hyper_connection(stage.core.hyper_connection_mixer, hidden))
                        else:
                            logits = project_logits(stage.core.hyper_connection_mixer(hidden), stage.text.lm_head, 1)
                        bank[step] = logits.astype(mx.float32)
                        mx.eval(bank[step])
                    else:
                        bank[step] = hidden
                    position += length
                del cache, layer, caches, attention, recurrent
            del stage
            gc.collect()
            backend.release_allocator()
            print('completed stock stage', rank, flush=True)
        for label, values in states.items():
            mx.save_safetensors(str(output / (label + '.safetensors')),
                                {'all': mx.concatenate(list(values.values()), axis=1)})
    finally:
        stop.set()
        monitor.join(timeout=3)


if __name__ == '__main__':
    main(*map(Path, argv[1:]))
