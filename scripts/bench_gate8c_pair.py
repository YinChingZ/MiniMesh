"""Gate 8C physical pair worker. Run single on mini02, then lanes 0 and 1 on Cable #2."""
import os
import argparse
import gzip
import json
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter, perf_counter_ns, sleep, time

from minimesh.core.backend import get_backend
from minimesh.core.memory_governor import GovernorModel, MemoryGovernor, checkpoint_stage_workspace
from minimesh.engine.mlxlm_bridge import NativePPCache
from minimesh.engine.mlxlm_native import NativeLayerRuntime, _bind, require_native_runtime
from minimesh.engine.qwen35_tp import PairSum, tp_block
from minimesh.engine.safetensors_shard import LazyShardLoader, ShardPlan
from minimesh.profiler.tracer import Tracer
from minimesh.transport.tcp_async import TCPTransport
from minimesh.transport.pair_socket import PairSocket


class Blocks(LazyShardLoader):
    def _owned(self, name, plan):
        return name.startswith("model.layers.") and super()._owned(name, plan)


class Embedding(LazyShardLoader):
    def _owned(self, name, plan):
        return name.startswith("model.embed_tokens.")


def admit(required):
    profile = MemoryGovernor().probe()
    if required > profile.safe_bytes or profile.pressure == "critical":
        raise MemoryError(f"requires {required} bytes, profile {profile.as_dict()}")
    return dict(required=required, profile=profile.as_dict())


def embed_inputs(directory, tokens):
    loader = Embedding(directory, model_engine="mlx_lm")
    plan = ShardPlan(0, 1)
    footprints = list(loader.tensor_footprints(plan))
    admit(sum(f[1] for f in footprints) + max(f[2] for f in footprints) + 64 * 1024**2)
    nn = require_native_runtime(loader.backend, loader.raw_config).nn
    c = loader.config
    emb = _bind(nn.Embedding(c.vocab_size, c.hidden_size), loader.load(plan), "model.embed_tokens")
    values = emb(loader.backend.array(tokens, "int32"))[None]
    loader.backend.eval(values)
    return values


def run(args, net, tracer, link=None):
    be = get_backend("mlx")
    size, rank = (2, net.rank) if net else (1, 0)
    directory = Path(os.environ.get("MINIMESH_MODELS_DIR", Path.home() / "models")) / args.model
    prompt = json.loads(args.prompt.read_text())
    reduce = PairSum(net, 1 - rank, link=link) if net else None
    small = args.model == "small"
    if small and not net:
        from mlx_lm import load
        from mlx_lm.models.cache import make_prompt_cache
        admit(2 * 1024**3)
        model, _ = load(str(directory))
        cache = make_prompt_cache(model)
        tokens = []
        def native(ids):
            return model(be.array([ids], "int32"), cache=cache)
        for start in range(0, len(prompt), 32):
            logits = native(prompt[start:start + 32])
            be.eval(logits)
        for i in range(16):
            tokens.append(be.greedy_tokens(logits[0, -1:])[0])
            if i < 15:
                logits = native(tokens[-1:])
        return dict(generated=tokens)
    loader = (LazyShardLoader if small else Blocks)(directory, model_engine="mlx_lm")
    stop = loader.config.num_hidden_layers if small else args.stop
    plan = ShardPlan(args.start, stop, rank, size)
    if not small:
        if args.input:
            inputs = {name: be.from_bytes((args.input / f"{name}.bf16").read_bytes(),
                      (1, rows, loader.config.hidden_size), "bfloat16")
                      for name, rows in (("prefill", 512), ("t1", 1), ("t5", 5))}
        else:
            pre = (prompt * 2)[:512]
            vectors = embed_inputs(directory, pre + [417] * 5)
            inputs = dict(prefill=vectors[:, :512], t1=vectors[:, 512:513], t5=vectors[:, 512:])
    governor = GovernorModel.from_checkpoint(loader, tp_size=size, block_size=32, required_tokens=544,
                        chain_window=5, max_forward_tokens=32, microbatch_size=32)
    compute, imported = checkpoint_stage_workspace(governor, args.start, stop)
    kv = governor.native_cache_bytes(args.start, stop, 17)
    weights = sum(loader.resident_tensor_bytes(plan).values())
    admission = admit(weights + compute + imported + kv + 64 * 1024**2)
    runtime = NativeLayerRuntime(loader.load(plan), blocks_only=not small)
    cache = NativePPCache(runtime, runtime.args, 544, 5)

    def forward(x, capture=False):
        rows = x.shape[1]
        history = [[] for _ in range(rows)] if capture else []
        for layer, state, linear in cache.blocks:
            snapshots = ()
            if reduce:
                x, snapshots = tp_block(be, layer, x, state, reduce, capture=capture)
            elif capture:
                x, snapshots = be.qwen35_chain_block(layer, x, state)
            else:
                x = layer(x, mask=None if linear or rows == 1 else "causal", cache=state)
            if capture and linear:
                for journal, entry in zip(history, snapshots, strict=True):
                    journal.append(entry)
        cache.seq_len += rows
        cache.history.extend(history)
        be.eval(x, *cache.evaluation_state(), cache.history)
        return x

    if small:
        for start in range(0, len(prompt), 32):
            out = forward(runtime.embed(prompt[start:start + 32])[None])
        tokens = []
        for i in range(16):
            logits = runtime.logits(out[0, -1:])
            tokens.append(be.greedy_tokens(logits)[0])
            if i < 15:
                out = forward(runtime.embed(tokens[-1:])[None])
        return dict(generated=tokens, admission=admission)
    prefill = []
    for start in range(0, 512, 32):
        prefill.append(forward(inputs["prefill"][:, start:start + 32]))
    if args.save_hidden and not rank:
        (args.output / "prefill.bf16").write_bytes(be.to_bytes(be.concatenate_tokens(prefill, axis=1), "bfloat16"))
    base = [(c[0], c[1]) if linear else c.offset for _, c, linear in cache.blocks]
    def restore():
        for (_, c, linear), entry in zip(cache.blocks, base, strict=True):
            if linear:
                c[0], c[1] = entry
            else:
                c.trim(c.offset - entry)
        cache.seq_len = 512
        cache.history.clear()
    if args.dvfs_sweep:
        if not reduce or small:
            raise ValueError("DVFS sweep needs a q8 TP pair")
        matrix = be.zeros((768, 768), "float16")
        be.eval(matrix)
        samples = []
        for index, gap in enumerate(args.idle_ms):
            for active in ((False, True) if index % 2 == 0 else (True, False)):
                for rows in (1, 5):
                    for trial in range(-3, args.repeats):
                        restore()
                        begin = time()
                        idle_start = perf_counter_ns()
                        until = perf_counter() + gap / 1000
                        if active and gap:
                            sleep(max(0., gap / 1000 - .5))
                            while perf_counter() < until:
                                be.eval(be.matmul(matrix, matrix))
                        elif gap:
                            sleep(gap / 1000)
                        before = reduce.elapsed_ns
                        forward_start_utc = time()
                        start = perf_counter_ns()
                        forward(inputs[f"t{rows}"], capture=rows > 1)
                        elapsed = perf_counter_ns() - start
                        comm = reduce.elapsed_ns - before
                        samples.append(dict(trial=trial, rows=rows, gap_ms=gap, active=active,
                                            start_utc=begin, forward_start_utc=forward_start_utc,
                                            end_utc=time(), actual_idle_ms=(start-idle_start)/1e6,
                                            total_ms=elapsed/1e6,
                                            compute_ms=(elapsed-comm)/1e6, allreduce_ms=comm/1e6))
                    if args.checkpoint:
                        tmp = args.output / "checkpoint.tmp"
                        tmp.write_text(json.dumps(dict(samples=samples, admission=admission)))
                        tmp.replace(args.output / "checkpoint.json")
        return dict(samples=samples, admission=admission)
    samples = []
    for trial in range(args.repeats + 1):
        for rows in ((1, 5) if trial % 2 == 0 else (5, 1)):
            restore()
            before = reduce.elapsed_ns if reduce else 0
            calls = reduce.calls if reduce else 0
            with tracer.span("compute", op="probe_forward", trial=trial, rows=rows):
                t = perf_counter_ns()
                y = forward(inputs[f"t{rows}"], capture=rows > 1)
                elapsed = perf_counter_ns() - t
            n = reduce.calls - calls if reduce else 0
            if n != (2 * (stop - args.start) if reduce else 0):
                raise RuntimeError("wrong number of tensor-parallel reductions")
            comm = reduce.elapsed_ns - before if reduce else 0
            samples.append(dict(trial=trial, rows=rows, elapsed_ns=elapsed, reduction_ns=comm,
                                compute_ns=elapsed - comm, calls=n))
            if trial == 0:
                (args.output / f"t{rows}.bf16").write_bytes(be.to_bytes(y, "bfloat16"))
            if rows > 1:
                cache.commit_chain(trial % rows + 1)
    restore()
    sequential = [forward(inputs["t5"][:, i:i+1]) for i in range(5)]
    (args.output / "sequential5.bf16").write_bytes(
        be.to_bytes(be.concatenate_tokens(sequential, axis=1), "bfloat16"))
    rollback = {}
    if net:
        for keep in range(1, 6):
            restore()
            for i in range(keep):
                forward(inputs["t5"][:, i:i+1])
            expected = forward(inputs["t1"])
            restore()
            forward(inputs["t5"], capture=True)
            cache.commit_chain(keep)
            actual = forward(inputs["t1"])
            rollback[keep] = be.to_bytes(expected, "bfloat16") == be.to_bytes(actual, "bfloat16")
    return dict(samples=samples, admission=admission, weights=weights, layer_range=[args.start, stop],
                rollback_matches_lane_decode=rollback)



def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rank", type=int, choices=(0, 1))
    p.add_argument("--model", choices=("small", "q8"), default="q8")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=22)
    p.add_argument("--input", type=Path)
    p.add_argument("--idle-ms", nargs="+", type=int, default=[0, 25, 50, 100, 150, 200, 300, 500, 850])
    p.add_argument("--dvfs-sweep", action="store_true")
    p.add_argument("--save-hidden", action="store_true")
    p.add_argument("--checkpoint", action="store_true", help="checkpoint each completed DVFS condition")
    p.add_argument("--prompt", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--repeats", type=int, default=8)
    p.add_argument("--port", type=int, default=39282)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    tracer = Tracer(args.rank or 0)
    ctx = nullcontext(None)
    if args.rank is not None:
        fleet = json.loads((Path(__file__).resolve().parents[1] / "configs/cluster_tb7.json").read_text())
        pair = next(edge for edge in fleet["links"] if {v["node"] for v in edge} == {"mini02", "mini03"})
        hosts = [v["address"].split("/")[0] for v in sorted(pair, key=lambda v: v["node"])]
        endpoints = [(host, args.port) for host in hosts]
        routes = [None, None]
        routes[1 - args.rank] = (hosts[args.rank], hosts[1 - args.rank])
        ctx = TCPTransport(args.rank, endpoints, backend=get_backend("mlx"), tracer=tracer,
                           source_host=hosts[args.rank], peer_routes=routes)
    with ctx as net:
        if net:
            tracer.calibrate(net, samples=5)
        link = (PairSocket(net, 1 - args.rank, *routes[1 - args.rank], 64 * 5120 * 2, 120)
                if net else None)
        try:
            result = run(args, net, tracer, link)
        finally:
            if link:
                link.close()
        if net:
            result["validated_route"] = routes[1 - args.rank]
    (args.output / "result.json").write_text(json.dumps(result))
    with gzip.open(args.output / "snapshot.json.gz", "wt") as out:
        json.dump(tracer.snapshot(), out)

if __name__ == "__main__":
    main()
