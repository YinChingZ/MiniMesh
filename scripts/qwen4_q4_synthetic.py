"""Audit synthetic Q4 rank state against stock after forced accept/reject rounds."""

import argparse
from hashlib import sha256
import json
import sys
from pathlib import Path
from unittest.mock import patch

from minimesh.core.backend import Qwen4Stage, Qwen4TailMTP
from minimesh.engine.qwen4_pipeline import Qwen4Pipeline
from scripts import qwen4_q2_rank


def digest(mx, state):
    result = sha256()
    for value in state:
        if isinstance(value, mx.array):
            result.update(str((value.shape, value.dtype)).encode())
            if value.dtype == mx.bfloat16:
                value = value.view(mx.uint16)
            result.update(memoryview(value).cast("B"))
        else:
            result.update(repr(value).encode())
    return result.hexdigest()


def stock_plan(source, tail_directory, trial_config):
    import mlx.core as mx
    from mlx_vlm.models import qwen4_moe as family
    from mlx_vlm.utils import load_model_weights

    config = json.loads((source / "config.json").read_text())
    model_config = family.ModelConfig.from_dict(config)
    stock = family.LanguageModel(model_config.text_config, model_config)
    prefix = "language_model."
    weights = {key.removeprefix(prefix): value
               for key, value in mx.load(str(source / "model.safetensors")).items()
               if key.startswith(prefix) and not key.endswith("ngram_embedding.weight_scale")}
    load_model_weights(stock, config, weights, source)
    trial = trial_config["trials"][0]
    caches = stock.make_cache()
    draft = Qwen4Stage(tail_directory).load_mtp()
    prompt = trial["ids"]
    output = stock(mx.array([prompt]), cache=caches, logits_to_keep=1, return_hidden=True)
    token = mx.argmax(output.logits, axis=-1).item()
    tokens = [token]
    draft.prefill(prompt, output.hidden_states[0], token)
    states = {}
    for i in range(1, trial["generate"] + 1):
        output = stock(mx.array([[token]]), cache=caches, logits_to_keep=1, return_hidden=True)
        token = mx.argmax(output.logits, axis=-1).item()
        draft.offset += 1
        draft._seed(token, output.hidden_states[0])
        tokens.append(token)
        states[str(draft.offset)] = {
            "target": [digest(mx, c.state) for c in caches],
            "draft": digest(mx, (*draft.model._cache[0].state, draft.model._next_position, draft.seed_hidden)),
        }
    stages = json.loads((tail_directory / "pp_stage.json").read_text())["layer_ranges"]
    boundaries = [stages[0][0], *(end for _, end in stages)]
    return dict(prompt_length=len(prompt), vocab_size=model_config.text_config.vocab_size,
                expected=tokens, cache_states=states, boundaries=boundaries)


def serve_synthetic():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--stage", type=Path, required=True)
    args, _ = parser.parse_known_args()
    plan = json.loads((args.stage.parent / "forced_plan.json").read_text())
    native_propose = Qwen4TailMTP.propose
    native_apply = Qwen4Pipeline._apply
    completed = 0

    def propose(self, bonus, k):
        nonlocal completed
        drafted = native_propose(self, bonus, k)
        at = self.offset - plan["prompt_length"]
        matches = (0, max(1, k-1), k)[completed % 3]
        forced = plan["expected"][at:at+matches+1]
        if matches < k:
            wrong = (plan["expected"][at+matches+1] + 1) % plan["vocab_size"]
            forced += [wrong, *drafted[matches+2:]]
        if len(forced) != len(drafted) or forced[0] != bonus:
            raise RuntimeError("forced plan token or cursor drift")
        completed += 1
        return forced

    def apply(self, step, command, hidden, embeddings=None):
        result = native_apply(self, step, command, hidden, embeddings)
        if command["op"] == "mtp_commit":
            expected = plan["cache_states"][str(self.offset)]
            first, last = plan["boundaries"][self.net.rank:self.net.rank+2]
            mx = self.stage.mx
            actual = [digest(mx, c.state) for c in self.caches]
            if actual != expected["target"][first:last]:
                raise AssertionError(f"synthetic rank {self.net.rank} state differs at {self.offset}")
            tail_state = None
            if self.mtp is not None:
                model = self.mtp.model
                tail_state = digest(mx, (*model._cache[0].state, model._next_position, self.mtp.seed_hidden))
                if tail_state != expected["draft"]:
                    raise AssertionError(f"synthetic MTP state differs at {self.offset}")
            self.record(dict(step=step, rank=self.net.rank, task="ssr_state_audit", offset=self.offset,
                             target_digests=actual, draft_digest=tail_state))
        return result

    with patch.object(Qwen4TailMTP, "propose", propose), patch.object(Qwen4Pipeline, "_apply", apply):
        sys.argv.extend(("--mtp-verify-mode", "serial"))
        qwen4_q2_rank.main()


if __name__ == "__main__":
    serve_synthetic()
