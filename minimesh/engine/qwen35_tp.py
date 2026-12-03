"""Two-lane Qwen3.5 transformer blocks over the MiniMesh BF16 wire."""
from time import perf_counter_ns

from minimesh.core.protocol import MsgType, QuantMode


class PairSum:
    def __init__(self, net, peer, timeout=120, link=None):
        self.net, self.peer, self.timeout = net, peer, timeout
        self.calls = self.elapsed_ns = 0
        self.link = link

    def __call__(self, partial):
        net, be = self.net, self.net.backend
        be.eval(partial)
        with net._span("compute", op="tp_reduce", step=self.calls):
            return self._evaluated_sum(partial)

    def _evaluated_sum(self, partial):
        net, be = self.net, self.net.backend
        start = perf_counter_ns()
        step = self.calls
        kind = MsgType.TP_REDUCE
        if self.link:
            other = self.link.exchange(partial, step)
        else:
            received = net.recv(self.peer, step, msg_type=kind)
            sent = net.send(partial, self.peer, step, QuantMode.BF16, msg_type=kind)
            other = received.result(self.timeout)
            sent.result(self.timeout)
        if other.shape != partial.shape or be.dtype(other) != "bfloat16":
            raise ValueError("incompatible TP contribution")
        a, b = (partial, other) if net.rank < self.peer else (other, partial)
        total = be.sum_bf16_pair(a, b)
        self.calls += 1
        self.elapsed_ns += perf_counter_ns() - start
        return total


def tp_block(backend, block, x, state, reduce, *, capture=False):
    if capture and x.shape[1] > 1:
        return backend.qwen35_chain_block(block, x, state, reduce=reduce)
    normalized = block.input_layernorm(x)
    if block.is_linear:
        partial = block.linear_attn(normalized, None, state)
    else:
        mask = "causal" if x.shape[1] > 1 else None
        partial = block.self_attn(normalized, mask, state)
    residual = x + reduce(partial)
    hidden = residual + reduce(block.mlp(block.post_attention_layernorm(residual)))
    return hidden, [(state[0], state[1])] if capture and block.is_linear else ()
