"""Check every synthetic rank's native state after each pipelined decision."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

from minimesh.core.backend import Qwen4TailMTP
from minimesh.engine.qwen4_pipeline import Qwen4Pipeline
from scripts import qwen4_q2_rank
from scripts.qwen4_q4_synthetic import digest


def run_plan(pipeline, config, directory):
    prompt = config["trials"][0]["ids"]
    decisions = config["decisions"]
    bonus = pipeline.execute(0, {"op": "forward", "ids": [prompt], "project": True})
    proposal = pipeline.propose(1, bonus, 2)
    remaining = sum(row["retained"] for row in decisions)
    for step, row in enumerate(decisions, 2):
        assert proposal == row["ids"]
        retained, proposal = pipeline.verify_fast(step, proposal, remaining)
        assert (retained, proposal[0]) == (row["retained"], row["reward"])
        remaining -= retained
    pipeline.execute(step + 1, {"op": "stop"})


@contextmanager
def audit_plan(config):
    native_propose = Qwen4TailMTP.propose
    native_settle = Qwen4Pipeline._settle
    rounds = iter(config["decisions"])
    indexed = {row["offset"]: row for row in config["decisions"]}

    def propose(self, bonus, k):
        draft = native_propose(self, bonus, k)
        ids = next(rounds)["ids"]
        assert ids[0] == bonus and len(ids) == len(draft)
        return ids

    def settle(self, retained):
        native_settle(self, retained)
        row = indexed[self.offset]
        mx = self.stage.mx
        first, last = config["ranges"][self.net.rank]
        target = [digest(mx, cache.state) for cache in self.caches]
        assert target == row["target"][first:last], (self.net.rank, self.offset)
        history = None
        history_shape = conv_shape = None
        if self.pipe2_state is not None:
            history = digest(mx, [self.pipe2_state[3]])
            assert history == row["history"], (self.net.rank, self.offset)
            history_shape = list(self.pipe2_state[3].shape)
        if self.net.rank == 1:
            conv_shape = list(self.caches[0][2].shape)
            assert conv_shape == row["conv_shape"], (self.net.rank, self.offset)
        draft = None
        if self.mtp is not None:
            model = self.mtp.model
            draft = digest(mx, (*model._cache[0].state, model._next_position, self.mtp.seed_hidden))
            assert draft == row["draft"], (self.net.rank, self.offset)
        self.record(dict(task="q6_state_audit", rank=self.net.rank, offset=self.offset,
                         retained=retained, target=target, history=history, draft=draft,
                         history_shape=history_shape, conv_shape=conv_shape))

    with patch.object(Qwen4TailMTP, "propose", propose), patch.object(Qwen4Pipeline, "_settle", settle):
        yield


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--stage", type=Path, required=True)
    args, _ = parser.parse_known_args()
    config = json.loads((args.stage.parent / "q6_synthetic.json").read_text())
    with audit_plan(config), patch.object(qwen4_q2_rank, "run_trials", run_plan):
        qwen4_q2_rank.main()
