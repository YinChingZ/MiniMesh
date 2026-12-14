"""Neural greedy draft with an evaluated, bounded prefix history."""


class JointDraft:
    def __init__(self, stage, policy=None):
        self.stage = stage
        self.policy = policy
        self.inputs, self.predictions, self.confidences = [], [], []

    def forward(self, ids, *, capture):
        stage, cache = self.stage, self.stage.cache
        start = cache.seq_len
        with cache.prefill_transaction():
            out = stage.committed_hidden(stage.embed(ids), range(start, start + len(ids)), None,
                                         capture=capture)
            if capture:
                logits = stage.logits(out)
                out = stage.backend.greedy_token_bytes(logits)
                probability = stage.backend.top1_probability(logits) if self.policy else None
            extra = [probability] if capture and self.policy else []
            stage.backend.eval(out, *extra, *cache.evaluation_state())
        if capture:
            token = int.from_bytes(stage.backend.to_bytes(out, "uint8"), "little")
            return token, probability.item() if self.policy else None

    def prefill(self, prompt, width):
        for start in range(0, len(prompt), width):
            self.forward(prompt[start:start+width], capture=False)

    def extend(self, root, count, stop=None):
        """Continue the unique greedy path from retained predictions."""
        if self.inputs and root != self.inputs[0]:
            raise ValueError("draft lookahead belongs to another prefix")
        while len(self.inputs) < count:
            if stop is not None and stop.is_set():
                break
            token = self.predictions[-1] if self.predictions else root
            prediction, confidence = self.forward([token], capture=True)
            self.inputs.append(token)
            self.predictions.append(prediction)
            self.confidences.append(confidence)
        return self.predictions[:count]

    def propose(self, root, count, *, offset=0, stop=None):
        """Apply the same stopping rule to fresh rows and retained prefetch rows."""
        if self.policy is None:
            return self.extend(root, offset + count, stop)[offset:]
        end = offset
        for k in range(1, min(count, self.policy.max_k) + 1):
            if stop is not None and stop.is_set():
                break
            end = offset + k
            self.extend(root, end)
            if k >= self.policy.min_k and self.confidences[end - 1] < self.policy.threshold:
                break
        return self.predictions[offset:end]

    def commit(self, count, correction, *, allow_lookahead=True):
        hit = allow_lookahead and count < len(self.inputs) and self.inputs[count] == correction
        self.stage.cache.commit_chain(count, keep_lookahead=hit)
        self.inputs = self.inputs[count:] if hit else []
        self.predictions = self.predictions[count:] if hit else []
        self.confidences = self.confidences[count:] if hit else []
        return hit
