"""One native greedy draft with committed and disposable continuation state."""

from minimesh.engine.speculative_tree import TokenTree


class NeuralDraft:
    def __init__(self, stage, *, depth, final_length, microbatch_size):
        self.stage = stage
        self.cache = stage.cache
        self.backend = stage.backend
        self.depth = depth
        self.final_length = final_length
        self.microbatch_size = microbatch_size
        self.prefix = ()
        self.next_token = None
        self.rollback_checks = 0

    def _advance(self, tokens):
        chunk = self.stage.forward(self.stage.embed(tokens),
                                   range(self.cache.seq_len, self.cache.seq_len + len(tokens)))
        self.cache.append(chunk.keys, chunk.values, count=len(tokens))
        row = self.stage.logits(chunk.hidden[-1:])
        return self.backend.greedy_tokens(row)[0]

    def synchronize(self, prefix):
        """Commit the authoritative suffix only after a completed target decision."""
        if prefix[:len(self.prefix)] != self.prefix or self.cache.seq_len != len(self.prefix):
            raise RuntimeError("draft cache differs from the authoritative prefix")
        if prefix == self.prefix:
            return
        next_token = None
        with self.cache.prefill_transaction():
            for start in range(len(self.prefix), len(prefix), self.microbatch_size):
                next_token = self._advance(prefix[start:start + self.microbatch_size])
        self.prefix, self.next_token = prefix, next_token

    def _chain(self, prefix, token):
        count = min(self.depth, self.final_length - len(prefix) - 1)
        chain = []
        for i in range(count):
            chain.append(token)
            if i + 1 < count:
                token = self._advance((token,))
        return TokenTree(tuple(range(-1, len(chain) - 1)), tuple(chain), len(prefix)), None

    def _check_rollback(self):
        if self.cache.seq_len != len(self.prefix) or self.cache.has_staged:
            raise RuntimeError("tentative neural draft did not restore the committed cache")
        self.rollback_checks += 1

    def propose(self, prefix, **_):
        self.synchronize(prefix)
        with self.cache.prefill_transaction(rollback=True):
            proposal = self._chain(prefix, self.next_token)
        self._check_rollback()
        return proposal

    def predict(self, prefix, tree):
        """Prefetch a greedy continuation in a rollback transaction on one worker."""
        if prefix != self.prefix or not tree.token_ids:
            raise ValueError("neural lookahead requires the current prefix and a nonempty chain")
        with self.cache.prefill_transaction(rollback=True):
            bonus = self.next_token
            for token in tree.token_ids:
                bonus = self._advance((token,))
            predicted = prefix + tree.token_ids + (bonus,)
            next_token = self._advance((bonus,))
            proposal = self._chain(predicted, next_token)
        self._check_rollback()
        return predicted, proposal
