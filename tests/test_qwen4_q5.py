"""Test split PLE against the stock mmap layer using mixed n-gram history."""

import json
import os
import shutil

import pytest

from minimesh.core.backend import MLXBackend, Qwen4Stage
from minimesh.core.protocol import MsgType, QuantMode, decode_tensor, encode_tensor
from scripts.slice_qwen4_pipeline import plan_stages, slice_rank
from tests.test_qwen4_pipeline import full_checkpoint


def test_pipe2_matches_stock_across_eos_and_chunks(full_checkpoint, tmp_path):
    mx, root, frozen, _ = full_checkpoint
    baseline = Qwen4Stage(frozen[0])
    ranges, stages = plan_stages(root / "source", (1, 3, 8, 8, 7, 8, 5))
    manifest = json.loads((frozen[0] / "ple-store.json").read_text())
    boundary = manifest["shards"][1]["row_start"]
    hash_model = baseline.layers[1].ple.ple_embedding
    left_heads = sum(offset < boundary for offset in hash_model.ngram_heads_offsets.tolist())
    split = []
    for rank in range(2):
        path = tmp_path / f"rank_{rank}"
        slice_rank(root / "source", path, rank, ranges, {"active": stages[rank]["active"]})
        os.link(frozen[0] / "ple.safetensors", path / "ple.safetensors")
        shutil.copyfile(frozen[0] / "ple-store.json", path / "ple-store.json")
        descriptor = path / "pp_stage.json"
        config = json.loads(descriptor.read_text())
        config["pipe2"] = {"left_heads": left_heads, "shards": [rank, rank + 1]}
        descriptor.write_text(json.dumps(config))
        split.append(Qwen4Stage(path))
    ingress, receiver = split
    baseline_state = baseline.fresh_state()
    left_state = ingress.fresh_state()
    right_state = receiver.fresh_state()
    history = ingress.array_cache(size=4)
    offset = 0
    for ids in ([[4, 0, 13], [12, 15, 8]], [[11, 6], [0, 9]], [[10], [21]]):
        left = ingress.forward(ids, None, left_state, offset)
        partial = ingress.pipe2_prepare(ids, history)
        frame = ingress.pipe2_pack(left, ids, partial)
        activation, receiver.pipe2_tables.incoming = receiver.pipe2_unpack(frame, ids)
        actual = receiver.forward(ids, activation, right_state, offset)
        expected = baseline.forward(ids, None, baseline_state, offset)
        assert mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)).item()
        offset += len(ids[0])


@pytest.mark.parametrize("batch", [2, 4])
def test_pipe2_batch_logits_match_unsplit_stock(full_checkpoint, tmp_path, batch):
    mx, root, frozen, reference = full_checkpoint
    ranges, parts = plan_stages(root / "source", (1, 3, 8, 8, 7, 8, 5))
    manifest = json.loads((frozen[0] / "ple-store.json").read_text())
    embedding = reference.model.layers[1].ple.ple_embedding
    boundary = manifest["shards"][1]["row_start"]
    heads = sum(offset < boundary for offset in embedding.ngram_heads_offsets.tolist())
    stages = []
    for rank, stage_parts in enumerate(parts):
        path = tmp_path / f"rank_{rank}"
        slice_rank(root / "source", path, rank, ranges, {"active": stage_parts["active"]})
        descriptor = path / "pp_stage.json"
        config = json.loads(descriptor.read_text())
        config["pipe2"] = {"left_heads": heads}
        if rank < 2:
            os.link(frozen[0] / "ple.safetensors", path / "ple.safetensors")
            shutil.copyfile(frozen[0] / "ple-store.json", path / "ple-store.json")
            config["pipe2"]["shards"] = [rank, rank + 1]
        descriptor.write_text(json.dumps(config))
        stages.append(Qwen4Stage(path))

    backend = MLXBackend()
    for distinct_rows in (False, True):
        stock = reference.make_cache()
        caches = [stage.fresh_state() for stage in stages]
        history = stages[0].array_cache(size=4)
        ids = [[4 + (lane if distinct_rows else 0), 0, *range(5, 22)] for lane in range(batch)]
        offset = 0
        for step in range(5):
            hidden = None
            for rank, (stage, cache) in enumerate(zip(stages, caches, strict=True)):
                if rank == 1:
                    hidden, stage.pipe2_tables.incoming = stage.pipe2_unpack(hidden, ids)
                hidden = stage.forward(ids, hidden, cache, offset)
                if rank == 1:
                    stage.pipe2_tables.incoming = None
                if rank == 0:
                    hidden = stage.pipe2_pack(hidden, ids, stage.pipe2_prepare(ids, history))
                if not stage.last:
                    frame = encode_tensor(hidden, rank_src=rank, step_id=step, mode=QuantMode.BF16,
                                          msg_type=MsgType.PP_ACTIVATION, backend=backend)
                    hidden = decode_tensor(frame, backend=backend)
            expected = reference(mx.array(ids), cache=stock, logits_to_keep=1).logits
            assert hidden.shape == expected.shape
            assert hidden.dtype == expected.dtype
            assert mx.array_equal(hidden, expected).item()
            offset += len(ids[0])
            ids = mx.argmax(expected, axis=-1).tolist()


def build_q6_gate(root):
    start_speculative_cache = pytest.importorskip("mlx_vlm.speculative.cache_state").start_speculative_cache
    from scripts.qwen4_q4_synthetic import digest
    from tests.test_qwen4_pipeline import build_checkpoint

    mx, _, paths, stock = build_checkpoint(root, (1, 3, 8, 8, 7, 8, 5), hidden_size=2048)
    receiver = paths[1]
    manifest = json.loads((receiver / "ple-store.json").read_text())
    embedding = stock.model.layers[1].ple.ple_embedding
    heads = sum(offset < manifest["shards"][1]["row_start"]
                for offset in embedding.ngram_heads_offsets.tolist())
    ingress = paths[0]
    os.link(receiver / "ple.safetensors", ingress / "ple.safetensors")
    shutil.copyfile(receiver / "ple-store.json", ingress / "ple-store.json")
    for rank, path in enumerate(paths):
        descriptor = path / "pp_stage.json"
        config = json.loads(descriptor.read_text())
        config["pipe2"] = {"left_heads": heads}
        if rank < 2:
            config["pipe2"]["shards"] = [rank, rank + 1]
            config["files"].pop("ple", None)
        descriptor.write_text(json.dumps(config))

    prompt = [*range(1, 30), 0]
    caches = stock.make_cache()
    draft = Qwen4Stage(paths[-1]).load_mtp()

    def forward(ids):
        return stock(mx.array([ids]), cache=caches, logits_to_keep=0, return_hidden=True)

    prefill = forward(prompt)
    reward = mx.argmax(prefill.logits[0, -1]).item()
    draft.prefill(prompt, prefill.hidden_states[0], reward)

    def probe(ids):
        indexes = [(c, c.index_block_keys, c.index_block_ratio)
                   for c in caches if hasattr(c, "index_block_keys")]
        tx = start_speculative_cache(caches, 3)
        try:
            return mx.argmax(forward(ids).logits, axis=-1).tolist()[0]
        finally:
            tx.abort()
            for cache, keys, ratio in indexes:
                cache.index_block_keys, cache.index_block_ratio = keys, ratio

    decisions = []
    offset = len(prompt)
    # Cover a rejected suffix crossing a block boundary, then keep every draft.
    for retained in (1, 2, 3):
        first = probe([reward, 0, 0])[0]
        second = probe([reward, first, 0])[1]
        ids = [reward, first, second]
        if retained < 3:
            ids[retained] = (ids[retained] + 1) % 128
        tx = start_speculative_cache(caches, 3)
        output = forward(ids)
        targets = mx.argmax(output.logits, axis=-1).tolist()[0]
        assert ids[1:retained] == targets[:retained-1]
        if retained < 3:
            assert ids[retained] != targets[retained-1]
        reward = targets[retained-1]
        indexes = [(c, c.index_block_keys, c.index_block_ratio)
                   for c in caches if hasattr(c, "index_block_keys")]
        tx.commit(retained)
        offset += retained
        if retained < 3:
            for cache, keys, ratio in indexes:
                cache.index_block_keys = keys[:, :, :offset // ratio]
                cache.index_block_ratio = ratio
        for i, token in enumerate(ids[1:retained] + [reward]):
            draft.offset += 1
            draft._seed(token, output.hidden_states[0][:, i:i+1])
        model = draft.model
        assert caches[1][2].shape == (1, 9, 8192)
        assert caches[1][3].shape == (1, 2)
        decisions.append(dict(ids=ids, retained=retained, reward=reward, offset=offset,
                              target=[digest(mx, c.state) for c in caches],
                              history=digest(mx, [caches[1][3]]),
                              conv_shape=list(caches[1][2].shape),
                              draft=digest(mx, (*model._cache[0].state, model._next_position, draft.seed_hidden))))
    plan = dict(trials=[dict(ids=prompt)], decisions=decisions, ranges=config["layer_ranges"])
    (root / "q6_synthetic.json").write_text(json.dumps(plan))
    return paths, plan


def test_pipe2_native_batch_piggyback_rollback(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack
    import socket

    from minimesh.engine.qwen4_pipeline import Qwen4Pipeline, ring_transport
    from scripts.qwen4_q6_synthetic import audit_plan, run_plan

    paths, plan = build_q6_gate(tmp_path)
    topology = {"nodes": [{"ssh_host": "127.0.0.1"} for _ in paths]}
    events = []
    with ExitStack() as stack:
        listeners = [stack.enter_context(socket.create_server(("127.0.0.1", 0))) for _ in paths]
        ports = [listener.getsockname()[1] for listener in listeners]

        def serve(rank, stage):
            with ring_transport(rank, topology, 0, stage.backend, "gige", ports=ports,
                                listener=listeners[rank]) as net:
                pipeline = Qwen4Pipeline(stage, net, events.append, mtp_k=2, timeout=10)
                if rank:
                    pipeline.serve()
                else:
                    run_plan(pipeline, plan, tmp_path)

        stages = [Qwen4Stage(path) for path in paths]
        with audit_plan(plan), ThreadPoolExecutor(max_workers=7) as pool:
            futures = [pool.submit(serve, rank, stage) for rank, stage in enumerate(stages)]
            for future in futures:
                future.result(timeout=30)
    audits = [row for row in events if row["task"] == "q6_state_audit"]
    assert {(row["rank"], row["retained"]) for row in audits} == {
        (rank, keep) for rank in range(7) for keep in (1, 2, 3)
    }
    assert len(audits) == 21
    assert not any(row["task"] == "mtp_commit" for row in events)
