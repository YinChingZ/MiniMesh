"""Single-process numerical checks for the benchmark matrix's actual workers."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from tests.safetensors_fixture import read_full_checkpoint
from tests.test_pack4_hybrid_and_loader import SequentialGQA


def _pp_codec(config, targets, microbatch_size, prompt_length, adaptive):
    """Reproduce concrete per-token codec decisions at PP boundaries."""
    plans = [r["admission"]["shard_plan"] for r in targets]
    ranges = [(p["layer_start"], p["layer_stop"]) for p in plans]
    assert ranges[0][0] == 0 and ranges[-1][1] == config["num_hidden_layers"]
    assert all(lo < hi for lo, hi in ranges)
    assert all(left[1] == right[0] for left, right in zip(ranges, ranges[1:]))
    boundaries = {end - 1 for _, end in ranges[:-1]}
    width = config["hidden_size"]

    def apply(layer, position, hidden):
        rows = min(microbatch_size, prompt_length - position // microbatch_size * microbatch_size)
        if not adaptive or layer not in boundaries or rows * width * 2 < 128 * 1024:
            return hidden
        peak = np.max(np.abs(hidden))
        scale = peak / np.float32(127) if peak else np.float32(1)
        restored = np.rint(hidden / scale).clip(-127, 127) * scale
        return restored.astype(np.float16).astype(np.float32)

    return apply


def _check_rounds(result, gold):
    cursor = 1  # The prompt emits the first token before speculative verification.
    accepted = drafted = 0
    for info in result["rounds"]:
        parents, tokens = info["parent_indices"], info["proposed_token_ids"]
        assert len(parents) == len(tokens) and all(-1 <= p < n for n, p in enumerate(parents))
        parent = -1
        path = []
        for i, (p, candidate) in enumerate(zip(parents, tokens, strict=True)):
            if p == parent and candidate == gold[cursor]:
                path.append(i)
                parent = i
                cursor += 1
        assert path == info["accepted_indices"]
        assert info["bonus"] == gold[cursor]
        cursor += 1
        accepted += len(path)
        drafted += len(tokens)
    assert cursor == len(gold)
    assert result["accepted_tokens"] == accepted and result["drafted_tokens"] == drafted
    assert result["verification_rounds"] == len(result["rounds"])


def _dense_reference(case, ranks, model, prompt, options):
    speculative = case == "speculative"
    targets = ranks[1:] if speculative else ranks
    boundary = _pp_codec(model.c, targets, options["microbatch_size"], len(prompt), case != "pp_blocking")
    logits, cache = model.sequence(prompt, boundary)
    prefill = ranks[1 if speculative else 0]
    assert prefill["prefill_logits_dtype"] == "float32"
    assert prefill["prefill_logits_shape"] == [model.c["vocab_size"]]
    sample_size = min(64, model.c["vocab_size"])
    actual = np.asarray(prefill["prefill_last_logits"], dtype=np.float32)
    assert actual.shape == (sample_size,)
    np.testing.assert_allclose(actual, logits[-1, :sample_size], rtol=0, atol=1e-4)
    gold = [int(logits[-1].argmax())]
    for _ in range(options["decode_tokens"] - 1):
        row, cache = model.step(gold[-1], cache)
        gold.append(int(row.argmax()))
    lead = ranks[0]
    assert lead["generated_tokens"] == len(gold) and lead["generated_token_ids"] == gold
    assert lead["prompt_token_ids"] == prompt
    if speculative:
        _check_rounds(lead, gold)


def _moe_reference(rank, rows, seed, width=32, expert_intermediate_size=None):
    """Compute each sparse FFN by source/destination index, independent of batched matmuls."""
    middle_width = width if expert_intermediate_size is None else expert_intermediate_size
    channels = np.arange(width)
    middle_indices = channels % middle_width
    gain = (1 + channels % 4).astype(np.float32) / 4
    result = np.zeros((rows, width), dtype=np.float32)
    for t in range(rows):
        hidden = ((((rank + 1) * 17 + 13 * t + 5 * channels + seed) % 67 - 33) / 16).astype(np.float32)
        h = (t + rank + seed) % 4
        experts = (h, (h + 1) % 4, (h + 2) % 4, 4 + (rank * rows + t + seed) % 60)
        for e, gate in zip(experts, (0.5, 0.25, 0.125, 0.125), strict=True):
            # Fold all input contributions into their intermediate channel.
            # Repeated channels must accumulate when hidden > intermediate.
            projection = np.zeros(middle_width, dtype=np.float32)
            np.add.at(projection, middle_indices, hidden * gain)
            np.add.at(projection, (channels + e + 1) % middle_width,
                      hidden * np.float32((e % 3 - 1) / 8))
            positive = np.maximum(projection, 0)
            primary = (channels - e) % width
            secondary = (channels - e - 5) % width
            output = positive[primary % middle_width] * (((primary + e) % 5 - 2).astype(np.float32) / 4)
            output += positive[secondary % middle_width] * np.float32(0.125)
            result[t] += output.astype(np.float16).astype(np.float32) * np.float32(gate)
    return result.astype("<f2")


def assert_matrix_reference(case_results, model_dir, options):
    """Check all reported rank tensors, decoded tokens, and tree decisions against local execution."""
    cases = {"pp_blocking", "pp_adaptive", "speculative", "ep_uniform", "ep_shadow"}
    assert set(case_results) == cases
    assert len({len(ranks) for ranks in case_results.values()}) == 1
    ckpt = Path(model_dir)
    config = json.loads((ckpt / "config.json").read_text())
    raw, _ = read_full_checkpoint(ckpt)
    model = SequentialGQA(config, {k: arr.astype(np.float32) for k, arr in raw.items()})
    prompt = [(options["seed"] + i + (3 if i % 11 == 0 else 0)) % config["vocab_size"]
              for i in range(options["prompt_length"])]
    for case, ranks in case_results.items():
        assert [r["rank"] for r in ranks] == list(range(len(ranks)))
        assert all(r["case"] == case for r in ranks)
        if case.startswith("ep_"):
            rows = options["moe_tokens_per_rank"]
            for i, r in enumerate(ranks):
                expected = _moe_reference(i, rows, options["seed"], options.get("moe_hidden_width", 32),
                                          options.get("expert_intermediate_size"))
                assert r["workload_kind"] == "moe_layer"
                assert r["routed_tokens"] == rows and r["route_assignments"] == rows * 4
                assert r["output_shape"] == list(expected.shape) and r["output_dtype"] == "float16"
                assert r["output_digest"] == sha256(expected.tobytes()).hexdigest()
                np.testing.assert_array_equal(r["output_sample"], expected.flatten()[:16])
        else:
            assert all(r["workload_kind"] == "dense_decode" for r in ranks)
            _dense_reference(case, ranks, model, prompt, options)
