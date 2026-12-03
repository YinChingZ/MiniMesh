"""Audit raw and effective tokenizer identities and rank-zero draft reservation."""

import hashlib
import json

from mlx_lm.utils import load_tokenizer

from minimesh.core.backend import get_backend
from minimesh.core.memory_governor import (
    GovernorModel,
    MemoryGovernor,
    full_native_stage_reservation,
)
from minimesh.engine.safetensors_shard import LazyShardLoader
from scripts.run_gate3_cluster import MODELS


def digest(value):
    return hashlib.sha256(value).hexdigest()


def audit():
    profiles = MemoryGovernor().probe()
    source = {}
    active = {}
    for name in ("q8", "xmid"):
        directory = MODELS / name
        source[name] = {
            filename: digest((directory / filename).read_bytes())
            for filename in (
                "tokenizer.json",
                "tokenizer_config.json",
                "vocab.json",
                "chat_template.jinja",
            )
        }
        tokenizer = load_tokenizer(directory)
        active[name] = {
            "class": type(tokenizer._tokenizer).__name__,
            "backend_sha256": digest(tokenizer.backend_tokenizer.to_str().encode()),
            "vocab_sha256": digest(
                json.dumps(tokenizer.get_vocab(), sort_keys=True).encode()
            ),
            "special_tokens_map": tokenizer.special_tokens_map,
            "chat_template_sha256": digest(tokenizer.chat_template.encode()),
        }
    loader = LazyShardLoader(
        MODELS / "xmid", model_engine="mlx_lm", backend=get_backend("mlx")
    )
    loader.audit_schema().require_supported()
    plans = []
    for depth in (3, 4):
        model = GovernorModel.from_checkpoint(
            loader,
            required_tokens=509 + 64 + depth,
            block_size=32,
            max_forward_tokens=64,
            microbatch_size=64,
            chain_window=2 * depth + 1,
        )
        weights, scratch, kv, blocks = full_native_stage_reservation(model)
        total = weights + scratch + kv
        plans.append(
            {
                "k": depth,
                "weight_bytes": weights,
                "scratch_bytes": scratch,
                "kv_bytes": kv,
                "blocks": blocks,
                "total_bytes": total,
                "safe_bytes": profiles.safe_bytes,
                "admitted": total <= profiles.safe_bytes
                and profiles.pressure != "critical",
            }
        )
    persisted = source["xmid"] == source["q8"]
    effective = all(
        active["q8"][k] == active["xmid"][k]
        for k in ("class", "backend_sha256", "vocab_sha256", "special_tokens_map")
    )
    return {
        "files": source,
        "effective": active,
        "profile": profiles.as_dict(),
        "plans": plans,
        "exact_tokenizer_files": persisted,
        "raw_completion_backend_identical": effective,
        "vocab_file_identical": source["q8"]["vocab.json"]
        == source["xmid"]["vocab.json"],
        "chat_template_identical": active["q8"]["chat_template_sha256"]
        == active["xmid"]["chat_template_sha256"],
    }
