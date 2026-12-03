"""Exercise a negative prepare vote and a non-degenerate stochastic wire round."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager

import numpy as np
import pytest

from minimesh.engine.distributed import RoundAborted, run_tree_round
from minimesh.engine.paged_kv import PagedKVCache
from minimesh.engine.speculative_tree import TokenTree, VerificationResult
from minimesh.transport.local_sim import LocalSimTransport, local_listeners


@contextmanager
def _cluster(size):
    with local_listeners(size) as sockets, ThreadPoolExecutor(size) as workers, ExitStack() as stack:
        endpoints = [sock.getsockname() for sock in sockets]
        opens = [workers.submit(LocalSimTransport, i, endpoints, listener=sock)
                 for i, sock in enumerate(sockets)]
        yield workers, [stack.enter_context(job.result(15)) for job in opens]


class _Uniforms:
    def __init__(self, *values):
        self.values = iter(values)

    def random(self):
        return next(self.values)


def test_wire_stochastic_sibling_residual_and_optional_draft_cache():
    cache = PagedKVCache(1, 4, 2, 1, 2, max_bytes=1024)
    tree = TokenTree((-1, -1), (0, 1))
    draft = np.array([[.8, .2, 0], [0, .75, .25]], dtype=np.float32)
    target = np.array([[.2, .3, .5], [0, 1, 0], [.1, .2, .7]], dtype=np.float32)

    def forward(proposal, mask):
        np.testing.assert_array_equal(mask, np.eye(2, dtype=bool))
        rows = np.array([[[[10, 11]], [[20, 21]]]], dtype=np.float16)
        cache.append_speculative(rows, rows)
        return target

    with _cluster(2) as (workers, (a, b)):
        def run(step, uniforms):
            sender = workers.submit(run_tree_round, a, step, None, prune_mode="strict_2pc", tree=tree, draft_probs=draft)
            target_result = run_tree_round(b, step, cache, prune_mode="strict_2pc", target_forward=forward, rng=uniforms)
            assert sender.result(15) == target_result
            return target_result

        # Reject token 0 (acceptance 1/4). Residual is [0,1/6,5/6].
        # Reject token 1 (acceptance 2/9). The final residual is a point mass on 2.
        assert run(1, _Uniforms(.9, .7, .01)) == VerificationResult((), 2)
        assert cache.seq_len == cache.used_blocks == 0
        # This time accept the second sibling, then sample from its own target row.
        assert run(2, _Uniforms(.9, .1, .15)) == VerificationResult((1,), 1)
        np.testing.assert_array_equal(cache.read_layer(0)[0], [[[20, 21]]])


def test_prepare_veto_rolls_back_all_ranks_and_next_round_reuses_pages():
    with _cluster(3) as (workers, nets):
        caches = [PagedKVCache(1, 3, 2, 1, 2, max_bytes=1000, sink_tokens=1, quantize=True)
                  for _ in nets]
        prefix = np.array([[[[1, -1]]]], dtype=np.float16)
        for cache in caches:
            cache.append(prefix, prefix)
        tree = TokenTree((-1, -1, 1), (10, 11, 12), prefix_len=1)

        def run(rank, step):
            cache = caches[rank]

            def forward(_tree, _mask):
                rows = np.full((1, 3, 1, 2), rank + 1, dtype=np.float16)
                if rank == 2 and step == 1:
                    rows[0, 1] = np.nan  # FP16 stages successfully; INT8 prepare must veto.
                cache.append_speculative(rows, rows)

            return run_tree_round(nets[rank], step, cache, prune_mode="strict_2pc", tree=tree if rank == 0 else None,
                                  draft_forward=forward, target_forward=forward,
                                  verify=lambda *_: VerificationResult((1, 2), 13), timeout=10)

        failed = [workers.submit(run, rank, 1) for rank in range(len(nets))]
        for future, cache in zip(failed, caches):
            with pytest.raises(RoundAborted):
                future.result(15)
            np.testing.assert_array_equal(cache.read_layer(0)[0], prefix[0])
            assert (cache.seq_len, cache.has_staged, cache.used_blocks, cache.free_blocks) == (1, False, 1, 2)
        retried = [workers.submit(run, rank, 2) for rank in range(len(nets))]
        for rank, (future, cache) in enumerate(zip(retried, caches)):
            assert future.result(15) == VerificationResult((1, 2), 13)
            expected = np.array([[1, -1], [rank + 1] * 2, [rank + 1] * 2], np.float16)
            np.testing.assert_array_equal(cache.read_layer(0)[0][:, 0], expected)
            assert (cache.has_staged, cache.used_blocks, cache.free_blocks) == (False, 2, 1)


def test_undersized_shard_aborts_before_any_forward():
    with _cluster(3) as (workers, nets):
        caches = [PagedKVCache(1, n, 1, 1, 2, max_bytes=1024) for n in (3, 3, 1)]
        calls = []

        def forward(*args):
            calls.append(args)

        tree = TokenTree((-1, 0), (3, 2))
        futures = [workers.submit(run_tree_round, net, 1, cache, prune_mode="strict_2pc", tree=tree if i == 0 else None,
                                  draft_forward=forward, target_forward=forward)
                   for i, (net, cache) in enumerate(zip(nets, caches))]
        for future in futures:
            with pytest.raises(RoundAborted, match="admission"):
                future.result(10)
        assert isinstance(futures[0].exception().__cause__, MemoryError)
        assert not calls and all(cache.used_blocks == 0 for cache in caches)
