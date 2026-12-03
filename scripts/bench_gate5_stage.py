"""Time the Gate 4 q4 stage from an identical 512-token cache for every sample."""
import argparse
import json
from time import perf_counter_ns

from mlx_lm.utils import load_tokenizer
from minimesh.core.memory_governor import GovernorModel, MemoryGovernor, checkpoint_stage_workspace
from minimesh.engine.mlxlm_bridge import MLXLMShardAdapter
from minimesh.engine.safetensors_shard import LazyShardLoader, ShardPlan
from scripts.run_gate3_cluster import MODELS, CASEBOOK, TASK


def measure(repeats):
    loader = LazyShardLoader(MODELS / "q4", model_engine="mlx_lm")
    m = GovernorModel.from_checkpoint(loader, block_size=32, required_tokens=544,
                                      max_forward_tokens=64, microbatch_size=64, chain_window=5)
    budget = m.native_cache_bytes(0, 18, 17)
    needed = sum(m.layer_bytes[:18]) + m.embedding_bytes + m.shared_weight_bytes + budget + sum(
        checkpoint_stage_workspace(m, 0, 18))
    node = MemoryGovernor().probe()
    if needed > node.safe_bytes or node.pressure == "critical":
        raise MemoryError(f"q4 stage needs {needed} bytes, profile {node.as_dict()}")
    stage = MLXLMShardAdapter.from_checkpoint(loader, ShardPlan(0, 18), num_blocks=17, block_size=32,
            max_bytes=budget, max_tree_nodes=0, hidden_dtype="native", append_only=True, chain_window=5)
    cache = stage.cache
    ids = (load_tokenizer(MODELS / "q4").encode(CASEBOOK + "\n\n" + TASK) * 2)[:512]

    def forward(inputs, capture):
        out = stage.committed_hidden(stage.embed(inputs), range(cache.seq_len, cache.seq_len + len(inputs)),
                                     None, capture=capture)
        stage.backend.eval(out, *cache.evaluation_state(), cache.history)

    for start in range(0, 512, 64):
        forward(ids[start:start+64], False)
    base = [(c[0], c[1]) if linear else c.offset for _, c, linear in cache.blocks]
    samples = []
    for trial in range(repeats + 1):
        for rows in ((1, 5) if trial % 2 == 0 else (5, 1)):
            for (_, c, linear), snapshot in zip(cache.blocks, base, strict=True):
                if linear:
                    c[0], c[1] = snapshot
                else:
                    c.trim(c.offset - snapshot)
            cache.seq_len = 512
            t = perf_counter_ns()
            forward([417] * rows, rows > 1)
            scored = perf_counter_ns()
            keep = trial % 5 + 1 if rows > 1 else 0
            if keep:
                cache.commit_chain(keep)
            done = perf_counter_ns()
            samples.append(dict(trial=trial, rows=rows, keep=keep, forward_ms=(scored-t)/1e6,
                                commit_ms=(done-scored)/1e6))
    return dict(admitted_bytes=needed, safe_bytes=node.safe_bytes, samples=samples)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repeats", type=int, default=15)
    print(json.dumps(measure(p.parse_args().repeats)))
