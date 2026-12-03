"""Cross-check the measured demand, output, and timing of the repeatable EP sweep."""

from collections import Counter
import gzip
from hashlib import sha256
import json

import pytest

from minimesh.bench.ep_comparison import compare
from tests.pack5_reference import _moe_reference


@pytest.mark.parametrize("routing", ["dynamic", "agreed"])
def test_paired_ep_metrics_match_framed_traffic_and_full_outputs(tmp_path, routing):
    width, rows, world, seed = 24, 5, 2, 21
    opts = {"moe_tokens_per_rank": rows, "ep_pairs": 2, "ep_warmups": 1, "seed": seed, "ep_routing": routing}
    report = compare(widths=[width], world_size=world, mode="sim", output=tmp_path,
                     options=opts, fleet_config=None)
    trace, = (tmp_path / "traces").glob("*.json.gz")
    assert trace.name in report.read_text()
    with gzip.open(trace) as f:
        data = json.load(f)
    measured = data["otherData"]["measurements"]
    assert measured["measured_pairs"] == 2
    assert measured["warmup_pairs"] == 1
    assert measured["output_digests_by_rank"] == [
        sha256(_moe_reference(rank, rows, seed, width).tobytes()).hexdigest() for rank in range(world)]
    for case, trials in measured["trials"].items():
        assert [t["trial"] for t in trials] == [0, 1]
        for t in trials:
            frames = Counter()
            for event in data["traceEvents"]:
                args = event.get("args", {})
                if event["name"] == "net_send" and args.get("step") == t["step"]:
                    frames[args["msg_type"]] += args["bytes"]
            assert frames == t["bytes_by_type"]
            assert t["framed_bytes"] == sum(frames.values())
            assert (frames["MOE_ROUTES"] > 0) == (routing == "dynamic")
            assert frames["MOE_STATUS"] > 0
            assert sum(t["expert_rows_by_rank"]) == rows * world * 4
            assert 0 <= t["rank0_codec_pct"] <= 100
            assert t["input_tps"] > 0
        assert measured["summary"][case]["effective_cap"] >= max(t["expert_rows_by_rank"])
