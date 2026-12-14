"""Qwen4 tests require the isolated Apple Silicon environment."""

import json

import pytest

from minimesh.core.backend import Qwen4Stage
from scripts.slice_qwen4_pipeline import plan_stages, slice_rank


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    return build_checkpoint(tmp_path_factory.mktemp("qwen4"), [1] * 7)


@pytest.fixture(scope="module")
def full_checkpoint(tmp_path_factory):
    return build_checkpoint(tmp_path_factory.mktemp("qwen4-full"), [4, 6, 7, 7, 7, 5, 4])


def build_checkpoint(root, depths, *, hidden_size=128):
    mx = pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")
    family = pytest.importorskip("mlx_vlm.models.qwen4_moe")
    from mlx.utils import tree_flatten

    if not mx.metal.is_available():
        pytest.skip("Qwen4 requires Metal")
    source = root / "source"
    source.mkdir()
    config = {
        "model_type": "qwen4_moe",
        "text_config": {
            "hidden_size": hidden_size, "vocab_size": 128, "num_hidden_layers": sum(depths),
            "head_dim": 64, "num_attention_heads": 2, "num_key_value_heads": 1,
            "linear_num_key_heads": 2, "linear_num_value_heads": 2,
            "linear_key_head_dim": 32, "linear_value_head_dim": 32,
            "num_experts": 4, "num_experts_per_tok": 2,
            "shared_expert_intermediate_size": 64, "moe_intermediate_size": 64,
            "hc_lowrank": 32, "ple_embed_dim": 512, "ple_layer_ids": [2],
            "split_ngram_parts": 2, "heads_per_ngram": 8,
            "ngram_vocab_size_base": 17, "make_ngram_vocab_size_divisible_by": 32,
            "eos_token_id": 0, "indexer_head_dim": 32, "indexer_n_heads": 2,
            "indexer_budget": 8, "indexer_compress_ratio": 4,
            "rope_parameters": {"type": "default", "partial_rotary_factor": 0.5,
                                "mrope_section": [6, 5, 5], "rope_theta": 10000},
        },
        "quantization": {"bits": 4, "group_size": 32, "mode": "affine"},
    }
    mx.random.seed(9)
    model_config = family.ModelConfig.from_dict(config)
    language = family.LanguageModel(model_config.text_config, model_config)
    language.set_dtype(mx.bfloat16)
    language.eval()
    nn.quantize(language, group_size=32, bits=4,
                class_predicate=lambda name, _layer: ".ngram_embedding.shards." in name)
    mx.eval(language.parameters())
    weights = dict(("language_model." + k, v) for k, v in tree_flatten(language.parameters()))
    weights["language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"] = mx.ones(
        (), dtype=mx.bfloat16
    )
    weights["vision_tower.probe"] = mx.zeros((1,), dtype=mx.bfloat16)
    from mlx_vlm.speculative.drafters.qwen4_exp_mtp.config import Qwen4ExpMTPConfig
    from mlx_vlm.speculative.drafters.qwen4_exp_mtp.qwen4_exp_mtp import Qwen4ExpMTPDraftModel

    drafter = Qwen4ExpMTPDraftModel(Qwen4ExpMTPConfig(text_config=model_config.text_config))
    drafter.set_dtype(mx.bfloat16)
    weights.update(("mtp." + k, v) for k, v in tree_flatten(drafter.parameters()))
    mx.save_safetensors(str(source / "model.safetensors"), weights)
    (source / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": dict.fromkeys(weights, "model.safetensors")}
    ))
    (source / "config.json").write_text(json.dumps(config))
    ranges, parts = plan_stages(source, depths)
    directories = [root / f"rank_{rank}" for rank in range(7)]
    for rank, directory in enumerate(directories):
        slice_rank(source, directory, rank, ranges, parts[rank])
    return mx, root, directories, language


def test_slice_covers_weights_and_is_relocatable(checkpoint):
    mx, root, directories, _ = checkpoint
    source = mx.load(str(root / "source/model.safetensors"))
    copied = {}
    for rank, directory in enumerate(directories):
        expected = set(json.loads((directory / "SHA256.json").read_text()))
        assert expected == {p.name for p in directory.iterdir()} - {"SHA256.json"}
        descriptor = json.loads((directory / "pp_stage.json").read_text())
        assert descriptor["rank"] == rank
        for name in descriptor["files"].values():
            for key, value in mx.load(str(directory / name)).items():
                copied[key] = copied.get(key, 0) + 1
                assert mx.array_equal(value, source[key]).item()
    assert copied == {key: 2 if key.startswith("language_model.model.embed_tokens.") else 1
                      for key in source}
    manifest = json.loads((directories[1] / "ple-store.json").read_text())
    assert manifest["source_root"] == "."
    assert len(manifest["shards"]) == 2
    assert directories[-1].joinpath("mtp.safetensors").stat().st_mode & 0o222 == 0


def test_rank_logits_and_prefix_snapshot_match_stock(checkpoint):
    mx, _, directories, reference = checkpoint
    stages = [Qwen4Stage(directory) for directory in directories]
    caches = [stage.fresh_state() for stage in stages]
    stock = reference.make_cache()
    offset = 0

    def staged(ids, replay_state):
        hidden = None
        for stage, cache in zip(stages, replay_state, strict=True):
            hidden = stage.forward([ids], hidden, cache, offset)
        return hidden

    def compare(ids):
        nonlocal offset
        expected = reference(mx.array([ids]), cache=stock, logits_to_keep=1).logits
        actual = staged(ids, caches)
        diff = mx.max(mx.abs(expected.astype(mx.float32) - actual.astype(mx.float32))).item()
        assert diff == 0
        token = mx.argmax(actual, axis=-1).item()
        assert token == mx.argmax(expected, axis=-1).item()
        offset += len(ids)
        return token

    token = compare(list(range(1, 18)))
    snapshots = [stage.snapshot(cache) for stage, cache in zip(stages, caches)]
    frozen = offset
    for _ in range(15):
        token = compare([token])
    suffix = [7, 8, 9, 10]
    offset = frozen
    results = []
    for _ in range(3):
        restored = [stage.snapshot(cache) for stage, cache in zip(stages, snapshots)]
        results.append(staged(suffix, restored))
    assert all(mx.array_equal(results[0], result).item() for result in results)
    offset = 0
    cold = staged(list(range(1, 18)) + suffix, [stage.fresh_state() for stage in stages])
    assert mx.argmax(cold, axis=-1).item() == mx.argmax(results[0], axis=-1).item()
    assert snapshots[1][0][2].shape == (1, 9, 512)
    assert snapshots[1][0][3].shape == (1, 2)
    assert snapshots[3][0].index_keys.shape[1] == frozen
    assert snapshots[3][0].index_block_keys is not None


def test_four_stream_native_wire(checkpoint):
    mx, _, _, _ = checkpoint
    from minimesh.core.backend import MLXBackend
    from minimesh.core.protocol import Frame, MsgType, QuantMode, decode_tensor, encode_tensor

    backend = MLXBackend()
    data = mx.arange(2 * 3 * 8192, dtype=mx.uint16).reshape(2, 3, 8192).view(mx.bfloat16)
    frame = encode_tensor(data, rank_src=0, step_id=1, mode=QuantMode.BF16,
                          msg_type=MsgType.PP_ACTIVATION, backend=backend)
    wire = Frame.from_bytes(frame.to_bytes())
    result = decode_tensor(wire, backend=backend)
    assert wire.header.payload_size == 2 * 3 * 16384
    assert result.shape == data.shape
    assert result.dtype == mx.bfloat16
    assert mx.array_equal(result.view(mx.uint16), data.view(mx.uint16)).item()


@pytest.mark.parametrize("k", range(1, 6))
@pytest.mark.parametrize("scenario", ["reject", "partial", "accept"])
def test_mtp_and_ssr_match_single_step(full_checkpoint, k, scenario):
    mx, _, directories, stock = full_checkpoint
    stages = [Qwen4Stage(directory) for directory in directories]
    draft = stages[-1].load_mtp()
    continuous = stages[-1].load_mtp()
    caches = [stage.fresh_state() for stage in stages]
    baseline = stock.make_cache()
    prompt = list(range(1, 33))
    kept = {"reject": 1, "partial": max(1, k), "accept": k + 1}[scenario]

    def staged(ids, offset, *, verify=False):
        hidden = None
        for stage, cache in zip(stages, caches, strict=True):
            hidden = stage.forward([ids], hidden, cache, offset,
                                   verification=verify, capture_hidden=stage.last)
        return hidden

    def reference(ids):
        return stock(mx.array([ids]), cache=baseline, logits_to_keep=1, return_hidden=True)

    def equal_state(actual, expected):
        for left, right in zip(actual.state, expected.state, strict=True):
            if isinstance(left, mx.array) and isinstance(right, mx.array):
                assert left.shape == right.shape
                assert left.dtype == right.dtype
                assert mx.array_equal(left, right).item()
            else:
                assert left is right or left == right

    logits, hidden = staged(prompt, 0)
    original = reference(prompt)
    bonus = int(mx.argmax(original.logits, axis=-1).item())
    assert mx.argmax(logits, axis=-1).item() == bonus
    draft.prefill(prompt, hidden, bonus)
    continuous.prefill(prompt, original.hidden_states[0], bonus)
    assert len(draft.propose(bonus, k)) == k + 1
    proposal = [bonus]
    targets = []
    for i in range(kept):
        result = reference([proposal[i]])
        targets.append(int(mx.argmax(result.logits, axis=-1).item()))
        continuous.offset += 1
        continuous._seed(targets[-1], result.hidden_states[0])
        if i < kept - 1:
            proposal.append(targets[-1])
    if kept <= k:
        proposal.extend([(targets[-1] + 1) % logits.shape[-1]] * (k + 1 - kept))
    transactions = [stage.begin_verification(cache, k + 1)
                    for stage, cache in zip(stages, caches, strict=True)]
    logits, hidden = staged(proposal, len(prompt), verify=True)
    predicted = mx.argmax(logits, axis=-1).tolist()[0]
    assert predicted[:kept] == targets
    for stage, cache, trans in zip(stages, caches, transactions, strict=True):
        stage.commit_verification(cache, trans, kept)
    draft.settle(proposal, kept, targets[-1], hidden)
    assert sum(not layer.is_linear for stage in stages for layer in stage.layers) == 10
    for actual, expected in zip((c for rank in caches for c in rank), baseline, strict=True):
        equal_state(actual, expected)
    equal_state(draft.model._cache[0], continuous.model._cache[0])
    assert draft.model._next_position == continuous.model._next_position
    assert mx.array_equal(draft.seed_hidden, continuous.seed_hidden).item()


@pytest.mark.parametrize("k", range(1, 6))
def test_mtp_cable_proposal_payload(k):
    from minimesh.engine.qwen4_pipeline import mtp_proposal_bytes, mtp_proposal_ids

    tokens = [100000 + index for index in range(k + 1)]
    wire = mtp_proposal_bytes(tokens)
    assert len(wire) == 4 * (k + 1)
    assert mtp_proposal_ids(wire, k) == tokens
    with pytest.raises(ValueError, match="payload length"):
        mtp_proposal_ids(wire + b"\x00", k)


def test_mtp_prefill_and_commit_control_payload():
    from minimesh.engine.qwen4_pipeline import Qwen4Pipeline

    pipeline = object.__new__(Qwen4Pipeline)
    pipeline.mtp_k = 5
    pipeline.fast_mtp = False
    pipeline._raw = bytes
    ids = [list(range(200, 232))]
    command = dict(op="forward", ids=ids, project=True)
    wire = pipeline._encode_control(command)
    assert len(wire) == 1 + 4 * len(ids[0])
    assert pipeline._decode_control(wire) == command
    commit = dict(op="mtp_commit", retained=6)
    assert pipeline._encode_control(commit) == b"\x06"
    assert pipeline._decode_control(b"\x06") == commit
