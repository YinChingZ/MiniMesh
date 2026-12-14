"""Resident variants of the Gate 11 physical layouts."""
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(os.environ.get("MINIMESH_ROOT", Path(__file__).resolve().parents[2])).expanduser()
CONTEXT = 16384
FLEET = Path(os.environ.get("MINIMESH_FLEET_CONFIG", ROOT / "configs/cluster_tb7.json")).expanduser()
MODELS = Path(os.environ.get("MINIMESH_MODELS_DIR", Path.home() / "models")).expanduser()
V1_PYTHON = os.environ.get("MINIMESH_PYTHON", sys.executable)
QWEN4_PYTHON = os.environ.get("MINIMESH_QWEN4_PYTHON", str(ROOT / ".venv-qwen4/bin/python"))
MAX_OUTPUT = 4096
MIN_HEADROOM = 64
QWEN4_TOKENIZER_EXTRA = Path(os.environ.get("MINIMESH_QWEN4_TOKENIZER_EXTRA", MODELS / "tokenizer-extra")).expanduser()


@dataclass(frozen=True)
class Preset:
    label: str
    directory: str
    case: str
    spec_k: int | str
    keepwarm_phase: str = "off"

    python_bin: str = V1_PYTHON
    engine_family: str = "qwen35"
    reasoning_effort: str | None = None

    max_context_tokens: int = CONTEXT
    layout: str | None = None

    def roles(self, size):
        if self.case in ("pp_overlap_bf16", "qwen4_pp"):
            return [f"PP{i}" for i in range(size)]
        if self.case == "speculative":
            return ["Draft", *(f"PP{i}" for i in range(size - 1))]
        return ["Draft", *(f"S{i//2+1}-{'LR'[i%2]}" for i in range(size - 1))]

    def config(self, fleet):
        paired = self.case == "qwen35_tp_ring"
        spec = self.case != "pp_overlap_bf16"
        model = MODELS / self.directory
        cfg = dict(model_dir=str(model), model_engine="mlx_lm", prompt_token_ids=[0],
                   decode_tokens=self.max_context_tokens + 6, prefill_last_only=True, one_hop_ring=True,
                   microbatch_size=32 if self.directory.startswith("moe") else 64, timeout=120)
        if spec:
            cfg.update(joint_verify=True, ring_joint=True, draft_model_dir=str(MODELS / "small"),
                       draft_depth=5, min_draft_k=1, max_draft_k=5, draft_conf_threshold=.60)
        if paired:
            names = [n["alias"] for n in fleet["nodes"]]
            addresses = [None] * len(names)
            for edge in fleet["links"]:
                a, b = sorted(names.index(e["node"]) for e in edge)
                if a % 2 and b == a + 1:
                    for e in edge:
                        addresses[names.index(e["node"])] = e["address"].split("/")[0]
            cfg.update(layer_ranges=[[0, 21], [21, 42], [42, 64]], gpu_keepwarm_phase="decode_only",
                       tp_addresses=addresses)
        elif spec:
            cfg["layer_ranges"] = json.loads((model / "pp_stage.json").read_bytes())["layer_ranges"]
        else:
            # Q8 PP7 from the Gate 6 layout, independent of captured measurement files.
            cfg["layer_ranges"] = [[0, 1], [1, 14], [14, 28], [28, 41], [41, 53], [53, 63], [63, 64]]
        return cfg


DEFAULT = "moe-35b-adaptive"
PRESETS = {
    DEFAULT: Preset("35B-A3B · Adaptive K", "moe_q4_pp6", "speculative", "adaptive"),
    "moe-35b-k3": Preset("35B-A3B · Fixed K3", "moe_q4_pp6", "speculative", 3),
    "dense-27b-q8-tp-spec": Preset("27B Q8 · TP2 × PP3", "q8", "qwen35_tp_ring", 4, "decode_only"),
    "dense-27b-q8-pp7": Preset("27B Q8 · PP7 BF16", "q8", "pp_overlap_bf16", 0),
    "qwen4-35b-a3b": Preset("Qwen4-35B-A3B", "q6_v2_1", "qwen4_pp", 2,
                            max_context_tokens=32768, layout="S1-Pipe2",
                            python_bin=QWEN4_PYTHON, engine_family="qwen4", reasoning_effort="high"),
    "qwen4-35b-a3b-s2": Preset("Qwen4-35B-A3B · S2", "qwen4-35b-s2-b2ba2a33", "qwen4_pp", 0,
                            layout="S2 mmap",
                            python_bin=QWEN4_PYTHON, engine_family="qwen4", reasoning_effort="high"),
}
