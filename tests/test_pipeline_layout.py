"""Check pipeline ownership and rollback at the normal forward entry point."""

import numpy as np
import pytest

from minimesh.engine.hybrid_pipeline import HybridPipeline, PipelineLayout
from minimesh.transport.base import TransportBackend
from tests.safetensors_fixture import build_fixture


def test_pipeline_layout_covers_each_layer_and_every_target():
    layers = 23
    for size in range(2, 8):
        for draft in (False, True):
            targets = tuple(range(int(draft), size))
            for tp in (1, 2):
                if len(targets) % tp:
                    with pytest.raises(ValueError, match="divisible"):
                        PipelineLayout(size, tp, draft)
                    continue
                layout = PipelineLayout(size, tp, draft)
                if draft:
                    with pytest.raises(ValueError, match="outside"):
                        layout.shard_plan(0, layers)
                for lane in range(tp):
                    assigned = []
                    for rank in targets[lane::tp]:
                        stage, local_lane = layout.coordinates(rank)
                        assert layout.tp_group(rank) == targets[stage * tp:(stage + 1) * tp]
                        plan = layout.shard_plan(rank, layers)
                        assert plan.tp_rank == local_lane == lane and plan.tp_size == tp
                        assigned.extend(range(plan.layer_start, plan.layer_stop))
                    assert assigned == list(range(layers))


class _SingleTarget(TransportBackend):
    """With one draft and one target, the target needs no network calls."""

    def _send_many(self, *args):
        raise AssertionError("a single target has no pipeline peers")

    def recv(self, *args, **kwargs):
        raise AssertionError("a single target has no pipeline peers")

    def close(self):
        pass


def test_mid_prefill_failure_restores_published_prefix_and_page_pool(tmp_path, monkeypatch):
    build_fixture(tmp_path)
    pipe = HybridPipeline.from_checkpoint(_SingleTarget(1, 2), PipelineLayout(2, draft=True), tmp_path,
                                          num_blocks=8, block_size=2, max_bytes=1 << 20)
    pipe.forward([3], step_id=0)
    before = pipe.cache.read_layer(0)
    tables = pipe.cache.block_tables
    free = pipe.cache.free_blocks
    original = pipe.stage.forward

    def fail_second(*args, **kwargs):
        if pipe.cache.seq_len > 1:
            raise RuntimeError("injected middle chunk failure")
        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(pipe.stage, "forward", fail_second)
        with pytest.raises(RuntimeError, match="middle chunk"):
            pipe.forward([1, 2, 3, 4], step_id=1, microbatch_size=2)
    assert pipe.cache.seq_len == 1 and pipe.cache.free_blocks == free
    assert pipe.cache.block_tables == tables and not pipe.cache.has_staged
    for actual, expected in zip(pipe.cache.read_layer(0), before, strict=True):
        np.testing.assert_array_equal(actual, expected)
    actual = pipe.forward([1, 2, 3, 4], step_id=2, microbatch_size=2)
    assert actual.shape == (4, 32) and pipe.cache.seq_len == 5


def test_empty_speculative_tree_can_commit_a_bonus_only_round(tmp_path):
    build_fixture(tmp_path)
    pipe = HybridPipeline.from_checkpoint(_SingleTarget(1, 2), PipelineLayout(2, draft=True), tmp_path,
                                          num_blocks=2, block_size=2, max_bytes=1 << 20)
    pipe.forward([7], step_id=0)
    empty = pipe.forward((), (), np.empty((0, 1), dtype=bool), speculative=True, step_id=1)
    assert empty.shape == (0, 32) and pipe.backend.dtype(empty) == "float32"
    assert pipe.cache.has_staged and pipe.cache.staged_len == 0
    pipe.cache.commit_accepted_path((), 1)
    pipe.forward([4], step_id=2)
    assert pipe.cache.seq_len == 2 and not pipe.cache.has_staged
