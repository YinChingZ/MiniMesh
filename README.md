# MiniMesh

**Breaking Interconnect, DVFS, and Routing Walls for Distributed LLM Inference on Commodity Apple Silicon Clusters**

[![arXiv](https://img.shields.io/badge/arXiv-2612.03838-b31b1b.svg)](https://arxiv.org/abs/2612.03838)
[![HF Paper](https://img.shields.io/badge/%F0%9F%A4%97%20HF%20Paper-2612.03838-ffd21e.svg)](https://huggingface.co/papers/2612.03838)
[![HF Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20HF%20Dataset-MiniMesh%20Artifacts-ffd21e.svg)](https://huggingface.co/datasets/GRANDPRINCESS/minimesh-experimental-artifacts)
[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24770264.svg)](https://doi.org/10.5281/zenodo.24770264)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

MiniMesh is a distributed MLX inference runtime and benchmark suite co-designed for commodity unified-memory Apple Silicon clusters (7 × 16 GiB Apple M4 Mac minis). It pairs a 100% 1-hop dual-fabric **1 Draft + (TP=2 × PP=3)** ring topology with **Single-Pass Snapshot Rollback (SSR)** for hybrid linear/full-attention speculative verification, **decode-only GPU keep-warm**, and live OS-aware UMA admission control (`MemoryGovernor`).

---

## Key Findings

- **Three Quantified Hardware/Software Walls on Commodity Apple Silicon Clusters:**
  1. *Dual-Speed Thunderbolt 4 (TB4) Cliff:* macOS L3 IP forwarding collapses **11.01 Gbps** 1-hop TB4 links **25.9×–59.1×** to **424 Mbps** (2-hop) and **186 Mbps** (3-hop)—slower than switched Gigabit Ethernet (**915 Mbps**).
  2. *M4 Two-Stage GPU DVFS Collapse:* Inter-stage pipeline idleness of just **6–7 ms** drops M4 GPU frequency from **1,577 MHz → 799 MHz** (100 ms `macmon` telemetry; 2.26×–2.67× Stage-1 latency inflation), escalating to **5.39×** at **850 ms** (Stage-2) and causing naive $\text{TP}=2\times\text{PP}=3$ to regress to **2.029 tok/s**—slower than pure PP=7 (**3.137 tok/s**).
  3. *MoE Prefill-to-Decode Routing Phase Shift:* On 40×256 `Qwen3.6-35B-A3B`, prefill Top-16 experts capture only **28.6% ± 4.5%** of decode dispatches per prompt (**12.5%** pooled across 40 public prompts), while single-stream EP=7 inflates decode wire traffic **91.8×** over PP=7.
- **End-to-End Speedups with 100% Within-Topology Exact Parity:**
  - *Dense 27B 8-bit (`q8`, 27.48 GiB, 7 nodes):* Reaches **9.352 ± 0.111 tok/s** across 10 trials on `orig-64` (**2.98×** over MiniMesh PP=7; **2.64×** end-to-end over 5-trial stock `mlx.distributed` TB4 at **3.548 ± 0.003 tok/s**), cuts run-to-run SD **5.85×**, compresses matched $K=4$ steady-state rounds **5.08×** (**1,430.4 ms → 281.5 ms**), and averages **11.61 ± 3.41 tok/s** (**3.38×** vs. PP=7) across 40 public prompts (`Pub40-128`).
  - *Sparse 35B-A3B 4-bit MoE (19.03 GiB, 7 nodes):* Reaches **23.632 ± 0.243 tok/s** on `orig-64` (**1.55×** over unprofiled PP=7 at **15.268 tok/s**; **13.96×** over EP=7 at **1.69 tok/s**) and **22.31 ± 5.66 tok/s** across `Pub40-128` (peaking at **27.30 tok/s**, **1.71×** on HumanEval) where stock `mlx_lm` fails disk admission.
- **Pareto-Superior Speculative Energy & Zero-Weight-Read Hybrid Rollback:**
  - Single-Pass Snapshot Rollback (SSR) commits accepted prefixes in **0.15–0.64 ms/round** with zero extra weight reads across hybrid Gated DeltaNet / full-attention layers, achieving **100% bitwise within-topology parity** (20,480/20,480 speculative token positions on `Pub40-128`) and identical **7/10** HumanEval pass rates across PP=7 and TP×PP. Under `decode_only` keep-warm, speculative $K=4$ reduces GPU-reported decode energy by **41.6%** vs. non-speculative TP (**5.561 vs. 9.525 J/tok**).

---

## Repository Structure

```text
minimesh-public/
├── pyproject.toml                 # Package metadata, CLI entrypoints, optional extras
├── minimesh/
│   ├── core/                      # Backend abstraction (NumPy/MLX), MemoryGovernor, binary wire protocol
│   ├── engine/                    # Hybrid PP/TP, SSR rollback (hybrid_cache), MoE EP, safetensors sharding
│   ├── transport/                 # Persistent TCP async transport, dedicated 1-hop PairSocket, simulator
│   ├── runtime/                   # Cluster launcher, worker daemon, verified release sync & EP transfer
│   ├── bench/                     # TP ring runner, EP comparison, workloads, reporting
│   └── profiler/                  # Clock-aligned Perfetto trace recorder
├── configs/                       # Sanitized 5/7-node cluster templates & benchmark prompt suites (Pub40-128)
├── scripts/
│   ├── tb_net/                    # macOS C7 Thunderbolt 4 ring setup, MTU 9000 & mesh verification
│   ├── gate11/                    # 10-trial orig-64, Pub40-128, 100 ms DVFS sweep, stock MLX + relay audit
│   ├── paper/                     # Standalone SHA-256 verifier, LaTeX macro exporter & 6-figure generator
│   └── ...                        # Per-gate cluster runners, MoE offline slicers, numerical oracles
├── bench/                         # Research matrix entrypoint
└── tests/                         # 296-test regression suite (CPU localhost + Apple Silicon MLX)
```

> **Frozen Experimental Artifacts (Zenodo & Hugging Face Mirror):** The 285 SHA-256-verified raw JSON measurements, `macmon` telemetry logs, and Perfetto traces (`v1.0-paper-freeze` through `v1.2-paper-freeze`, commit `812c646`) are permanently archived on Zenodo at canonical DOI [`10.5281/zenodo.24770264`](https://doi.org/10.5281/zenodo.24770264) (`minimesh_artifacts_zenodo.tar.gz`) and mirrored with an interactive manifest viewer on Hugging Face Datasets at [`GRANDPRINCESS/minimesh-experimental-artifacts`](https://huggingface.co/datasets/GRANDPRINCESS/minimesh-experimental-artifacts). To reproduce the exact `arXiv:2612.03838` paper baseline regardless of future development, check out tag `v1.2-paper-freeze`.

---

## Prerequisites

### Local Development / Unit Testing (CPU or Single Apple Silicon Mac)
- Python `>=3.10` (paper evaluated on **Python `3.12.16`**)
- `numpy>=1.24`, `pytest>=8`
- For figure regeneration: `matplotlib>=3.8`

### Physical Cluster Execution (Apple Silicon)
- **Hardware:** 2–7 Apple Silicon Macs (paper cluster: **7 × 16 GiB Apple M4 Mac mini**, wired GPU limit `sysctl iogpu.wired_limit_mb=12800`)
- **OS & MLX Stack:** macOS **`15.3.1`** (or newer), **MLX `0.32.2`**, **`mlx-lm` `0.32.0`**
- **Networking:**
  - Switched Gigabit Ethernet (`en0`) for control/SSH and dual-fabric fallback
  - Closed point-to-point Thunderbolt 4 ring ($C_7$, MTU 9000, Thunderbolt Bridge disabled) for 1-hop data plane
- **Optional Telemetry:** [`macmon`](https://github.com/vladkens/macmon) installed on each node for 100 ms GPU frequency/power sweeps
- **Checkpoints:** Local safetensors directories for target/draft Qwen3.5/3.6 checkpoints (`small`, `q4`, `q8`, `moe_q4`)

---

## Step-by-Step Reproduction

### 1. Install and Run the Regression Suite (No Cluster Needed)

```bash
python3 -m venv .venv
source .venv/bin/activate

# CPU-only simulation & protocol suite (runs on localhost in ~30s)
pip install -e ".[test]"
pytest -v

# On Apple Silicon with MLX installed (matches the paper's 296/296 MLX run)
pip install -e ".[test,metal]"
MINIMESH_BACKEND=mlx pytest -v
```

### 2. Verify the 285 Frozen Artifacts & Regenerate Paper Metrics / Figures

Download and extract `minimesh_artifacts_zenodo.tar.gz` from Zenodo ([https://doi.org/10.5281/zenodo.24770264](https://doi.org/10.5281/zenodo.24770264)) into `./artifacts` — **or** pull the byte-identical Hugging Face mirror directly:

```python
from datasets import load_dataset
from huggingface_hub import snapshot_download

# Inspect the 285-file manifest index table
manifest = load_dataset("GRANDPRINCESS/minimesh-experimental-artifacts", split="train")

# Download all 285 frozen files for full verification and figure regeneration
snapshot_download("GRANDPRINCESS/minimesh-experimental-artifacts", repo_type="dataset", local_dir="./artifacts")
```

Then run:

```bash
pip install -e ".[paper]"

# 1) Verify all 285/285 frozen SHA-256 hashes (v1.0–v1.2)
python3 scripts/paper/verify_sha256.py --root ./artifacts

# 2) Regenerate generated_metrics.tex & generated_metrics.json programmatically
python3 scripts/paper/export_macros.py --bundle-root ./artifacts --out-dir ./reproduced_metrics

# 3) Regenerate all 6 publication figures (PDF + 300-DPI PNG)
python3 scripts/paper/make_figures.py --bundle-root ./artifacts --out-dir ./reproduced_figures
```

### 3. Configure Environment Variables for a Physical Cluster

All cluster and benchmark scripts avoid hardcoded machine paths and read the following environment variables:

| Environment Variable | Purpose | Default |
|---|---|---|
| `MINIMESH_ROOT` | Path to this repository checkout on cluster nodes | Auto-detected from script path |
| `MINIMESH_MODELS_DIR` | Directory containing local model checkpoints (`small/`, `q4/`, `q8/`, `moe_q4/`) | `$HOME/models` |
| `MINIMESH_PYTHON` | Python 3.12 interpreter path on remote nodes | Current `sys.executable` / `python3` |
| `MINIMESH_SSH_USER` | SSH username for cluster nodes | Current `$USER` |
| `MINIMESH_CTRL_SUBNET_PREFIX` | Switched GigE control IPv4 prefix (node `n` = `<prefix><n>`) | `192.0.2.10` (RFC 5737 template) |
| `MINIMESH_CTRL_SOURCE_IP` | Coordinator (`mini01`) control IPv4 address | `${MINIMESH_CTRL_SUBNET_PREFIX}1` |
| `MINIMESH_DISK_CHECK_HOST` | SSH alias/IP checked for disk safety floor | `mini06` |
| `MINIMESH_DISK_CHECK_PATH` | Filesystem path checked for free disk headroom | `$HOME` |
| `MINIMESH_MACMON_BIN` | Explicit path to `macmon` binary on cluster nodes | Auto-detected via `PATH` / Homebrew |
| `MINIMESH_RELAY_IP` | Optional override for stock MLX single-edge relay IP | `172.30.3.1` (TB4) / `${PREFIX}3` (GigE) |

Update `configs/cluster_ready7.json`, `configs/cluster_tb7.json`, and `configs/cluster_hybrid7.json` (or run `python3 scripts/fleet_recon.py`) with your cluster's actual control IPs, Python paths, and model directories.

### 4. Bring Up the $C_7$ Thunderbolt 4 Ring & Run Cluster Benchmarks

```bash
export MINIMESH_BACKEND=mlx
export MINIMESH_MODELS_DIR=/path/to/models
export MINIMESH_CTRL_SUBNET_PREFIX=10.0.0.10   # example: nodes .101 .. .107
export MINIMESH_SSH_USER=your_cluster_user

# (A) Inspect cluster hardware & checkpoint admission
python3 scripts/fleet_recon.py
python3 scripts/inspect_checkpoint.py "$MINIMESH_MODELS_DIR/q8" --world-size 7 --tp-size 2 --model-engine mlx_lm

# (B) Configure C7 Thunderbolt 4 ring (MTU 9000) and verify 1/2/3-hop links
./scripts/tb_net/step1_prep_nodes.sh --audit
./scripts/tb_net/step2_apply_tb_ring.sh --preflight --mtu 9000
python3 scripts/tb_net/verify_tb_mesh.py
python3 scripts/bench_gate8a_links.py configs/cluster_tb7.json

# (C) Run flagship 10-trial orig-64, Pub40-128, 100 ms DVFS sweep & stock MLX comparisons
PYTHONPATH=. python3 scripts/gate11/gate11_preflight.py
PYTHONPATH=. python3 scripts/gate11/gate11_run.py --help
PYTHONPATH=. python3 scripts/gate11/gate11_public40.py --help
PYTHONPATH=. python3 scripts/gate11/gate11_dvfs.py --help
PYTHONPATH=. python3 scripts/gate11/gate11_stock.py --help

# (D) Verify single-node numerical parity & row-parallel BF16 oracle
python3 scripts/verify_real_qwen35_local.py --model-dir "$MINIMESH_MODELS_DIR/small" --output-dir ./out_oracle
python3 scripts/audit_gate8c_shards.py ./out_shard_audit.jsonl --model-dir "$MINIMESH_MODELS_DIR/q8"
```

---

## License

This project is licensed under the **Apache License 2.0** — see [LICENSE](LICENSE) for full terms.

---

## Citation

If you use MiniMesh or its experimental findings in your research, please cite our paper:

```bibtex
@misc{zhao2026minimesh,
  title         = {MiniMesh: Breaking Interconnect, DVFS, and Routing Walls for Distributed LLM Inference on Commodity Apple Silicon Clusters},
  author        = {YinChing Zhao and YangKuang Ou and Kenny Gao and Yuanjie Wu},
  year          = {2026},
  eprint        = {2612.03838},
  archivePrefix = {arXiv},
  primaryClass  = {cs.DC},
  url           = {https://arxiv.org/abs/2612.03838}
}
```
