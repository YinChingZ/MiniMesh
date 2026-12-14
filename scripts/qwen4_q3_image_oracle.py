"""Single-node image parity oracle using the stock MLX-VLM stage forwards."""

import argparse
import gc
import json
from pathlib import Path
from threading import Event, Thread
from time import perf_counter, time_ns
from types import SimpleNamespace

from minimesh.core.backend import MLXBackend, Qwen4Stage
from minimesh.studio.qwen4_prompt import Qwen4Prompt
from minimesh.studio.qwen4_rank import WiredGuard, vm_sample
from scripts.slice_qwen4_pipeline import plan_stages
from scripts.smoke_studio_qwen4 import IMAGE_PROMPT, save


def stock_forward(stage, ids, hidden, cache, positions):
    """Tile the ingress embeddings once, then feed the untouched HC state."""
    from mlx_vlm.models.base import project_logits

    mx, native = stage.mx, stage.native
    layer_count = len(stage.layers)
    cache = [*cache, None]
    owner = SimpleNamespace(
        args=SimpleNamespace(hc_count=stage.stream_count if stage.rank == 0 else 1),
        embed_tokens=getattr(stage.core, "embed_tokens", None), layers=stage.layers,
        fa_idx=next((i for i, layer in enumerate(stage.layers) if not layer.is_linear), layer_count),
        ssm_idx=next((i for i, layer in enumerate(stage.layers) if layer.is_linear), layer_count),
        hyper_connection_mixer=stage.core.hyper_connection_mixer if stage.last else lambda x: x,
    )
    inputs = mx.array([ids], dtype=mx.int32)
    position_ids = mx.array(positions, dtype=mx.int32)
    if len(ids) == 1 and stage.invariant_decode:
        stock = native._QWEN4_BATCH_INVARIANT_FORWARD
        value = stock._model(owner, inputs, cache, hidden, position_ids)
        if stage.last:
            value = stock._linear(stage.text.lm_head, stock._hyper_connection(owner.hyper_connection_mixer, value))
    else:
        value = native.Qwen4ExpModel.__call__(owner, inputs, inputs_embeds=hidden,
                                            cache=cache, position_ids=position_ids)
        if stage.last:
            value = project_logits(value, stage.text.lm_head, 1)
    mx.eval(value)
    return value


def run(source, image_path, output):
    from PIL import Image
    from mlx_vlm.models.qwen4_exp.ple_storage import build_quantized_ple_manifest

    output.mkdir(parents=True, exist_ok=False)
    backend = MLXBackend()
    guard = WiredGuard()
    stop = Event()

    def sample():
        with (output / "memory.jsonl").open("w", buffering=1) as stream:
            while not stop.is_set():
                stream.write(json.dumps(dict(epoch_ns=time_ns(), **vm_sample())) + "\n")
                stop.wait(.2)

    sampler = Thread(target=sample, daemon=True)
    sampler.start()
    try:
        prompt = Qwen4Prompt(source)
        messages = [dict(role="user", content=[dict(type="text", text=IMAGE_PROMPT), dict(type="image")])]
        rendered = prompt.tokenizer.apply_chat_template(messages, tokenize=False,
                                                        add_generation_prompt=True, reasoning_effort="off")
        with Image.open(image_path) as image:
            data = prompt.processor(text=rendered, images=[image.convert("RGB")])
        ids = data["input_ids"].tolist()[0]
        ranges, specs = plan_stages(source)
        weights = [{row["name"]: row["filename"] for row in spec["active"]} for spec in specs]
        vision = {row["name"]: row["filename"] for row in specs[0]["vision"]}
        manifest = output / "ple-store.json"
        build_quantized_ple_manifest(source, manifest)
        caches = [None] * len(specs)
        all_logits, tokens = [], []
        offset = 0

        with (output / "stage_events.jsonl").open("w", buffering=1) as stream:
            for index in range(32):
                step_ids = ids if index == 0 else tokens[-1:]
                hidden = None
                if index:
                    positions = [[[offset + delta]]] * 3
                for rank, spec in enumerate(specs):
                    started = perf_counter()
                    stage = Qwen4Stage(source, rank, ranges, weight_map=weights[rank],
                                       ple_manifest=manifest if "ple" in spec else None)
                    if caches[rank] is None:
                        caches[rank] = stage.fresh_state()
                    if rank == 0 and index == 0:
                        start_vision = perf_counter()
                        hidden, positions, delta = stage.vision_inputs([ids], data["pixel_values"],
                                                                       data["image_grid_thw"], weight_map=vision)
                        vision_ms = (perf_counter() - start_vision) * 1000
                    hidden = stock_forward(stage, step_ids, hidden, caches[rank], positions)
                    del stage
                    gc.collect()
                    backend.release_allocator()
                    stream.write(json.dumps(dict(token_index=index, rank=rank, offset=offset,
                                                 elapsed_ms=(perf_counter()-started)*1000, **guard.sample())) + "\n")
                offset += len(step_ids)
                all_logits.append(hidden)
                tokens.append(backend.greedy_token(hidden))
        backend.save_decode_logits(output / "logits.safetensors", all_logits[0], all_logits[-1], all_logits)
        save(output / "result.json", dict(tokens=tokens, prompt_ids=ids, rope_delta=delta, vision_ms=vision_ms,
                                         text=prompt.tokenizer.decode(tokens), memory=guard.sample()))
    finally:
        stop.set()
        sampler.join(timeout=3)
        guard.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.source, args.image, args.output)
