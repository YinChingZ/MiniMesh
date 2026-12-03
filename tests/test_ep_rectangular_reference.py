"""Validate measured rectangular FFNs and the previous square control."""

import gzip
from hashlib import sha256
import json

import pytest

from minimesh.bench.ep_comparison import compare
from tests.pack5_reference import _moe_reference


@pytest.mark.parametrize(("width", "middle"), [(17, 5), (7, 12)])
def test_rectangular_ep_rank_digests(tmp_path, width, middle):
    rows, world, seed = 4, 2, 21
    options = {"moe_tokens_per_rank": rows, "ep_pairs": 2, "ep_warmups": 1,
               "seed": seed, "ep_routing": "dynamic", "expert_intermediate_size": middle}
    compare(widths=[width], world_size=world, mode="sim", output=tmp_path,
            options=options, fleet_config=None)
    trace, = (tmp_path / "traces").glob("*.json.gz")
    with gzip.open(trace) as f:
        measured = json.load(f)["otherData"]["measurements"]
    assert measured["options"]["expert_intermediate_size"] == middle
    expected = [_moe_reference(rank, rows, seed, width, middle) for rank in range(world)]
    assert measured["output_digests_by_rank"] == [sha256(tensor.tobytes()).hexdigest() for tensor in expected]
    assert all((tensor != _moe_reference(rank, rows, seed, width)).any()
               for rank, tensor in enumerate(expected))


def test_square_control_preserves_original_benchmark_output():
    # Rank 1, five rows, seed 21 from the original H=I=32 Pack 5 workload.
    digest = "334b247749e6fb4bb65f55554e56c428e7007e3a932b111e6267cbad84f31330"
    for middle in (None, 32):
        assert sha256(_moe_reference(1, 5, 21, 32, middle).tobytes()).hexdigest() == digest
