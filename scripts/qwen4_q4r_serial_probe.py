"""Profile frozen serial commits with diagnostic-only materialization."""
from contextlib import ExitStack
import sys
from time import perf_counter
from unittest.mock import patch
from scripts import qwen4_q2_rank
from minimesh.engine.qwen4_pipeline import Qwen4Pipeline
from mlx_vlm.models.cache import ArraysCache
from mlx_vlm.speculative import cache_state


def apply(self, step, command, hidden, embeddings=None):
    if command["op"] != "mtp_commit":
        return original(self, step, command, hidden, embeddings)
    mx = self.stage.mx
    stats = dict(delta_ms=0.0, qsa_ms=0.0, ple_ms=0.0, mtp_ms=0.0)
    trim = cache_state._trim_append_caches
    commit = ArraysCache.commit_speculation

    def timed_trim(caches, *args, **kwargs):
        start = perf_counter()
        trim(caches, *args, **kwargs)
        mx.eval([c.state for c in caches if isinstance(c, self.stage.native.QSAKVCache)])
        stats["qsa_ms"] += (perf_counter()-start)*1000

    def timed_arrays(cache, *args, **kwargs):
        start = perf_counter()
        commit(cache, *args, **kwargs)
        mx.eval(cache.state[:2])
        stats["delta_ms"] += (perf_counter()-start)*1000
        if len(cache.state)>2:
            start = perf_counter()
            mx.eval(cache.state[2:])
            stats["ple_ms"] += (perf_counter()-start)*1000

    with ExitStack() as stack:
        stack.enter_context(patch.object(cache_state, "_trim_append_caches", timed_trim))
        stack.enter_context(patch.object(ArraysCache, "commit_speculation", timed_arrays))
        if self.mtp:
            settle = type(self.mtp).settle
            def timed_settle(mtp, *args, **kwargs):
                start = perf_counter()
                settle(mtp, *args, **kwargs)
                stats["mtp_ms"] += (perf_counter()-start)*1000
            stack.enter_context(patch.object(type(self.mtp), "settle", timed_settle))
        start = perf_counter()
        result = original(self, step, command, hidden, embeddings)
        stats["local_residual_ms"] = (perf_counter()-start)*1000-sum(stats.values())
    self.record(dict(task="serial_commit_profile", step=step, rank=self.net.rank, **stats))
    return result


original = Qwen4Pipeline._apply
if __name__ == "__main__":
    sys.argv.extend(("--mtp-verify-mode", "serial"))
    with patch.object(Qwen4Pipeline, "_apply", apply):
        qwen4_q2_rank.main()
