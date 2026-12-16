# MiniMesh

**Breaking Interconnect, Memory, DVFS, and Routing Walls for Distributed LLM Inference on Commodity Apple Silicon Clusters**

[![Blog](https://img.shields.io/badge/Engineering%20Blog-MiniMesh%20v2.1-1d4ed8.svg)](https://yinchingz.github.io/MiniMesh/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.03838-b31b1b.svg)](https://arxiv.org/abs/2612.03838)
[![HF Paper](https://img.shields.io/badge/%F0%9F%A4%97%20HF%20Paper-2612.03838-ffd21e.svg)](https://huggingface.co/papers/2612.03838)
[![HF Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20HF%20Dataset-MiniMesh%20Artifacts-ffd21e.svg)](https://huggingface.co/datasets/GRANDPRINCESS/minimesh-experimental-artifacts)
[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24770264.svg)](https://doi.org/10.5281/zenodo.24770264)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

MiniMesh is a distributed MLX inference runtime and benchmark suite built by pooling **7 existing idle 16 GiB base-model Apple M4 Mac minis** (`112 GiB` total UMA, zero new compute CapEx) wired into a closed 1-hop Thunderbolt 4 ring ($C_7$, MTU 9000, **11.01 Gbps**) plus switched Gigabit Ethernet (**915 Mbps**).

> **Why a 7 × 16 GiB Cluster Matters for *Every* Multi-Node Apple Silicon Setup (Scale-Model Wind Tunnel):** Running a 35.2 GB model across 16 GiB nodes (`~2.8×` single-node wired cap) hits the **exact same system scaling ratio** as serving DeepSeek-671B (`~380 GB`) across **4 × 128 GB Mac Studios** or a 1T+ engram/MoE model across **Mac Studio Ultras**. Every frontier model eventually outgrows a single box—and every wall MiniMesh isolates here (macOS L3 TB4 forwarding collapse, UMA OS `mmap` page-cache squeeze, 4-stream residual bandwidth cliffs, and the 256-expert active-union `K=2` law) is **scale-invariant**. *(For a single-box 35B–70B purchase today, a 128 GB Mac Studio M4 Max is of course simpler; we pooled 7 existing idle 16 GiB lab Macs at `$0` new compute CapEx as a low-cost wind tunnel to solve the exact walls facing `$40k+` multi-Studio clusters.)*

- **New in MiniMesh v2.1 (`Qwen4-35B-A3B`, `v2.1-paper-ready`):** Unites **Zero-RTT `S1-Pipe2` PLE Splitting** with **Tail-Native MTP (`K=2`) + Cross-Rank 4-State SSR** on `Qwen4-35B-A3B-oQ4e-mtp` (`35.22 GB`, `0 B` swap across all `55` formal trials, `0.0` logits diff): **`14.24 ± 0.07 tok/s` (`1.51×`)** on `orig-64` (`n=5`, **`2.86 ms` SSR**, **`-55.1%` cold TTFT**, **`-18.4%` round `p99`**), **`13.54 ± 1.44 tok/s` (`1.625×`)** across `Pub16-128` (**`14.31 tok/s` / `1.685×` on HumanEval**, `2,048/2,048` exact), **`1.21×–1.23×` paired 4-stream TB4 prefill** (`0 B` swap at 32K), **`27.42 ± 0.10 tok/s` (`2.95×`) at `-27.0%` GPU energy (`B=4`)**, and **MiniMesh Studio** with 3D MRoPE vision, 4-level reasoning effort, and `3.89 s` dual-venv hot-switching. 👉 [**Read the full MiniMesh v2.1 Engineering Deep-Dive**](https://yinchingz.github.io/MiniMesh/)
- **MiniMesh v1 Paper Baseline (`arXiv:2612.03838`):** Characterizes **three hardware/OS walls** on 7 × 16 GiB M4 Macs and reaches **`2.64×` over official `mlx.distributed` TB4 (`9.35 ± 0.11` vs. `3.55 tok/s`) with `-41.6%` lower decode GPU energy/tok** on 27B 8-bit dense (`23.63 ± 0.24 tok/s`, **`1.55×` over `PP=7`** on `Qwen3.6-35B-A3B` 4-bit across 7 × 16 GiB M4 nodes, `100%` within-topology bitwise parity). Frozen at tag `v1.2-paper-freeze` (commit `812c646`) with 285 SHA-256-verified raw artifacts on Zenodo & Hugging Face.

---

<p align="center">
  <a href="https://yinchingz.github.io/MiniMesh/#demo">
    <img src="docs/assets/minimesh-v2-demo.gif" alt="Live 1.0x capture of MiniMesh Studio v2.1 streaming Python code at 16.1 tok/s via Unified S1-Pipe2 + Tail-MTP (K=2) across 7 x 16 GiB M4 Mac minis with 7/7 ring telemetry and 0 B swap" width="100%">
  </a>
  <br>
  <sub><strong>Live 1.0× Cluster Capture:</strong> <code>Qwen4-35B-A3B-oQ4e-mtp</code> streaming at <strong>16.1 tok/s</strong> (<code>S1-Pipe2 + Tail-MTP K=2</code>, <code>32K</code> context, <code>7/7</code> live ring telemetry, <code>ΔSWAP 0 B</code>). <a href="https://yinchingz.github.io/MiniMesh/#demo"><strong>Watch the full 59-second 1080p60 live demo (vision + MTP + 5.0 s dual-venv hot-switch) ↗</strong></a></sub>
</p>

<p align="center">
  <img src="docs/assets/fig-v2-1-s1pipe2-architecture.png" alt="MiniMesh v2.1 Unified S1-Pipe2 Zero-RTT PLE Split and Tail-Native MTP Ring Architecture across 7 Apple M4 Mac minis" width="100%">
</p>

---

## What's New in MiniMesh v2.1 (`Qwen4-35B-A3B`)

All v2.1 measurements are sealed in `v2.1-paper-ready` (`10,538/10,538` verified SHA-256 records, commit `ee6f58b`; `55/55` formal Q6.2 trials with **`0 B` swap-out**; `508/508` v1 tests + `60/60` Qwen4 tests passing; `7/7` v1 `.venv` nodes untouched; exact bitwise `0.0` logits parity against identical-shape single-node stock MLX).

| System Axis | Stock / Baseline on 7 × 16 GiB M4 | MiniMesh v2.1 Unified Solution | Verified Result (`0 B` Swap, `0.0` Logits Diff) |
|---|---|---|---|
| **Layer-2 PLE (`11.92 GiB`) Cold Touch & 32K Wall** | `S2` SSD `mmap`: `4.69 s` cold TTFT (`49,012` page-ins, `778.4 MiB` read), **aborts at 32K** (`+101.8 MiB` swap at only `7.23 GiB` wired) | **`S1-Pipe2`**: `64/64` RAM PLE split (`mini01`/`mini02`, `6.10 GiB` each) + `2,304 B/tok` zero-RTT piggyback on Cable #1 | **`2.104 s` cold TTFT (`-55.1%`)**, `-97.7%` to `-99.6%` page-ins, **`-16.8%` (`K=0`) / `-18.4%` (`K=2`) round `p99`**, **`0 B` swap at 32K** |
| **Unified Flagship (`S1-Pipe2 + Tail-MTP K=2`)** | Serial MTP (`38.4–70.6 ms` SSR): **regresses** to `6.59 tok/s` (`0.79×`); same-session `K=0` (`n=5`): `9.44–9.54 tok/s` | **Unified `S1-Pipe2 + Tail-MTP (K=2)`**: native `L=3` batch verify + cross-rank 4-state SSR (**`2.86 ms`**) + `8–24 B` Cable #7 return | **`14.24 ± 0.07 tok/s`** (`orig-64` `n=5`, **`1.51×`**, SD `2.4×` tighter than `S2+K=2`); **`13.54 ± 1.44 tok/s` (`1.625×`) `Pub16-128`** (**`14.31 tok/s` / `1.685×` HumanEval**, `2,048/2,048` exact) |
| **Paired 4-Stream Prefill (`16 KiB/tok`, 4× v1)** | GigE (`915 Mbps`) wire share climbs `22.1% → 34.3%` at `4K → 32K` (`72.49 s` at 32K) | **1-hop $C_7$ TB4 ring** (`11.01 Gbps`, zero macOS L3 forwarding; `3.9%–7.0%` wire share, paired Fieller 95% CI) | **`1.232×` (4K, `n=5`) / `1.219×` (16K, `n=5`) / `1.212×` (32K, `n=3`)** real speedup (`72.49 → 59.80 s`, saving **`12.69 s`** at 32K) |
| **2D Micro-Batch Pareto & L1 Prefix Cache** | Single-stream `S1-Pipe2 (B=1)`: `9.30 ± 0.05 tok/s`, `0.111 J/tok` | **`S1-Pipe2` Micro-Batching (`B=2, 4`, `n=3`)** + **32-tok aligned L1 cache + `K=2`** | **`27.42 ± 0.10 tok/s` (`2.95×`)** at `B=4`, **`0.081 ± 0.003 J/tok` (`-27.0%`)** (`1,025 MHz`); L1 + `K=2` TTFT **`7.49×–9.58×`** faster (`64/64` exact) |
| **Interactive Multimodal Serving** | Single-venv CLI; no vision or effort controls | **MiniMesh Studio v2**: 3D MRoPE vision (`mini07` tower, auto `K=0` image / `K=2` text), 4-level Reasoning Effort, `.venv ↔ .venv-qwen4` hot-switch | **`16.1 tok/s` live Studio code**, **`3.89–5.50 s`** 7-node hot-switch (`0/7` orphans), **`32/32` image & `96/96` text `0.0` parity** |

### Four Systems Insights Behind the Numbers

1. **The 16 GiB UMA Hidden Page-Cache Wall (`S1-Pipe2`):** All `11.92 GiB` (128 shards) of `Qwen4-35B-A3B`'s N-gram PLE table sit inside **Layer 2** alone (`12,838 MiB` single-node residency > `12,800 MiB` macOS wired cap). Falling back to stock SSD `mmap` (`S2`) causes a `2.62 s` cold lookup cliff (`49,012` page-ins) and triggers a **`+101.81 MiB` swap burst at 32K** even while `mini01`'s GPU wired memory is only **`7,407.7 MiB` (`7.23 GiB`)**—proving that random `mmap` page cache squeezes unified memory from the OS side. Splitting PLE `64/64` in RAM across `mini01`/`mini02` (`[1,3,8,8,7,8,5]`) and piggybacking `2,304 B/tok + 4 B ID` inside the existing Cable #1 activation frame eliminates the swap wall (`0 B` swap across all paired 32K runs) with **zero extra RTT**, cuts flagship cold TTFT **`-55.1%`** (`4.686 → 2.104 s`), and reduces `K=2` round `p99` tail latency **`-18.4%`** (`412.9 → 337.1 ms`).
2. **Unified Tail-Native MTP & the 256-Expert Active-Union Law:** Unlike v1 (which dedicated `mini01` to a separate `0.8B` draft model), v2.1 keeps **all 7 nodes on the target backbone** and attaches the native `0.48 GiB` MTP head + `515.3 MiB` `embed_tokens` copy on tail node `mini07`, sending only `8–24 B` of draft IDs over Cable #7. Naive serial MTP *regressed* to `6.59 tok/s` (`0.79×`); uniting native `L=K+1` verification with `S1-Pipe2` and a cross-rank **4-state SSR** (`DeltaNet + QSA + split PLE conv/ID history + MTP QSAKVCache`, **`2.859 ± 0.065 ms`**) lifts `orig-64` (`n=5`) to **`14.238 ± 0.070 tok/s` (`1.508×` vs. `S1-Pipe2 K=0`; `41/41` blocks `0.0` diff)** and **`Pub16-128`** to **`13.54 ± 1.44 tok/s` (`1.625×`, peaking at `14.31 tok/s` / `1.685×` on HumanEval; `2,048/2,048` exact)**. Measuring the per-layer active expert union explains why `K=2` is the universal inflection point: confirmed tokens plateau at **`2.370`** by `K=2`, while unique active experts across 256 routed experts (top-8) keep growing linearly from **`8.00` (`L=1`) → `16.55` (`L=3`, `2.07×`) → `26.62` (`L=6`, `3.33×`)**.
3. **4-Stream Residual Rewrites the PP Prefill Bandwidth Law:** In v1 (`Qwen3.6-35B-A3B`, single-stream `4 KiB/tok`), pure `PP=7` prefill was compute-bound (`GigE ≈ TB4`). `Qwen4-35B-A3B`'s 4-stream gated residual (`[B, L, 8192] = 16 KiB/tok`) quadruples inter-stage traffic: in interleaved paired trials (`0 B` swap), GigE wire overhead climbs to **`34.30%`** at 32K vs. **`7.03%`** on 1-hop TB4, yielding a paired Fieller 95%-CI speedup of **`1.212× [1.209, 1.215]`** (`72.49 → 59.80 s`, saving **`12.69 s`** at 32K).
4. **Opposite Scaling Laws (Latency-First MTP vs. Efficiency-First Batching):** On fine-grained 256-expert MoE, unified `S1-Pipe2 + K=2` minimizes single-stream latency (`14.24 tok/s` at `0.161 J/tok`), whereas `S1-Pipe2` micro-batching (`B = 1 → 2 → 4`, `n=3`) amortizes shared weight reads to **`27.42 ± 0.10 tok/s` (`2.949×`)** while cutting pure decode GPU energy **`-27.0%`** (`0.111 → 0.081 J/tok`, `1,025 MHz`).

<p align="center">
  <img src="docs/assets/fig-v2-3-mtp-rescue-expert-union.png" alt="Tail-Native MTP Diagnose to Rescue, 256-Expert Active Union Law, and Cross-Domain Speedups" width="100%">
</p>

<details>
<summary><strong>Click to expand additional v2.1 charts (Fig. 2 &amp; Fig. 4) &amp; physical lab hardware close-up</strong></summary>

<p align="center">
  <img src="docs/assets/fig-v2-2-pagecache-wall-s1pipe2.png" alt="Breaking the 16 GiB UMA Hidden Page-Cache Wall: Cold TTFT, Warm p99, and 32K Swap Elimination" width="100%">
</p>
<p align="center">
  <img src="docs/assets/fig-v2-4-multistream-and-pareto.png" alt="4-Stream Residual Prefill Bandwidth Cliff and Latency-First MTP vs Efficiency-First Batching Pareto" width="100%">
</p>
<p align="center">
  <img src="docs/assets/cluster-closeup.jpg" alt="Close-up of repurposed school-lab 16 GiB Apple M4 Mac minis wired with braided Thunderbolt 4 1-hop ring cables and purple Cat6 Gigabit Ethernet" width="76%">
  <br>
  <sub>Repurposed idle 16 GiB M4 Mac minis wired with dual-fabric links: braided 1-hop Thunderbolt 4 (<code>⚡</code>, MTU 9000, <code>11.01 Gbps</code>) + switched Cat6 Gigabit Ethernet (<code>915 Mbps</code>).</sub>
</p>

</details>

> **Honest Physical Boundaries:** (1) We evaluate the 4-bit full-component `oQ4e-mtp` checkpoint (`35.22 GB`; native BF16 requires ~112 GB weights alone). (2) In unified `S1-Pipe2 + Tail-MTP (K=2)`, one-time startup PLE materialization takes `5.17 s` (`mini01`) / `6.99 s` (`mini02`) (`1.18–1.24 s` on `mini03`–`mini07`) to eliminate the `2.62 s` per-cold-request lookup stall and the 32K swap wall. (3) At **64K** (`65,536` tokens), both planes abort cleanly due to genuine downstream KV/state swap on `mini05` (`+730.2 MiB` at `7,134.7 MiB` wired)—`32K` is the verified zero-swap ceiling across 7 × 16 GiB nodes (`11,607.8 MiB < 12,800 MiB` cluster peak wired across all 55 formal Q6.2 trials). (4) Because native MLX `L=3` batched verification accumulates reductions in a different order than `L=1` single-row decode (`44.4%` greedy token overlap vs. `K=0` across 128-token chains), we verify **`2,048/2,048` exact token and `0.0` logit parity** against identical-shape single-node stock MLX plus `4/4` matched HumanEval sandbox execution.

---

## MiniMesh v1 Paper Baseline (`arXiv:2612.03838`, Frozen at `v1.2-paper-freeze`)

MiniMesh v1 pairs a 100% 1-hop dual-fabric **1 Draft + (TP=2 × PP=3)** ring topology with **Single-Pass Snapshot Rollback (SSR)** for hybrid linear/full-attention speculative verification, **decode-only GPU keep-warm**, and live OS-aware UMA admission control (`MemoryGovernor`).

### Key Findings (v1)

- **Three Quantified Hardware/Software Walls on Commodity Apple Silicon Clusters:**
  1. *Dual-Speed Thunderbolt 4 (TB4) Cliff:* macOS L3 IP forwarding collapses **11.01 Gbps** 1-hop TB4 links **25.9×–59.1×** to **424 Mbps** (2-hop) and **186 Mbps** (3-hop)—slower than switched Gigabit Ethernet (**915 Mbps**).
  2. *M4 Two-Stage GPU DVFS Collapse:* Inter-stage pipeline idleness of just **6–7 ms** drops M4 GPU frequency from **1,577 MHz → 799 MHz** (100 ms `macmon` telemetry; 2.26×–2.67× Stage-1 latency inflation), escalating to **5.39×** at **850 ms** (Stage-2) and causing naive $\text{TP}=2\times\text{PP}=3$ to regress to **2.029 tok/s**—slower than pure PP=7 (**3.137 tok/s**).
  3. *MoE Prefill-to-Decode Routing Phase Shift:* On 40×256 `Qwen3.6-35B-A3B`, prefill Top-16 experts capture only **28.6% ± 4.5%** of decode dispatches per prompt (**12.5%** pooled across 40 public prompts), while single-stream EP=7 inflates decode wire traffic **91.8×** over PP=7.
- **End-to-End Speedups with 100% Within-Topology Exact Parity:**
  - *Dense 27B 8-bit (`q8`, 27.48 GiB, 7 nodes):* Reaches **9.352 ± 0.111 tok/s** across 10 trials on `orig-64` (**2.98×** over MiniMesh PP=7; **2.64×** end-to-end over 5-trial stock `mlx.distributed` TB4 at **3.548 ± 0.003 tok/s**), cuts run-to-run SD **5.85×**, compresses matched $K=4$ steady-state rounds **5.08×** (**1,430.4 ms → 281.5 ms**), and averages **11.61 ± 3.41 tok/s** (**3.38×** vs. PP=7) across 40 public prompts (`Pub40-128`).
  - *Sparse 35B-A3B 4-bit MoE (`Qwen3.6-35B-A3B`, 19.03 GiB across 7 × 16 GiB M4 nodes):* Reaches **23.632 ± 0.243 tok/s** on `orig-64` (**1.55×** over unprofiled `PP=7` at **15.268 tok/s**; whereas naive single-stream `EP=7` collapses to **1.69 tok/s** due to `91.8×` wire amplification) and **22.31 ± 5.66 tok/s** across `Pub40-128` (peaking at **27.30 tok/s**, **1.71×** vs. `PP=7` on HumanEval), where single-node stock `mlx_lm` fails admission.
- **Pareto-Superior Speculative Energy & Zero-Weight-Read Hybrid Rollback:**
  - Single-Pass Snapshot Rollback (SSR) commits accepted prefixes in **0.15–0.64 ms/round** with zero extra weight reads across hybrid Gated DeltaNet / full-attention layers, achieving **100% bitwise within-topology parity** (20,480/20,480 speculative token positions on `Pub40-128`) and identical **7/10** HumanEval pass rates across PP=7 and TP×PP. Under `decode_only` keep-warm, speculative $K=4$ reduces GPU-reported decode energy by **41.6%** vs. non-speculative TP (**5.561 vs. 9.525 J/tok**).

---

## Repository Structure

```text
minimesh-public/
├── pyproject.toml                 # Package metadata, CLI entrypoints, optional extras
├── docs/                          # GitHub Pages engineering blog (MiniMesh v2 deep-dive + 300-DPI figures)
├── minimesh/
│   ├── core/                      # Backend abstraction (NumPy/MLX), MemoryGovernor, binary wire protocol
│   ├── engine/                    # Hybrid PP/TP, SSR rollback (hybrid_cache), MoE EP, safetensors sharding
│   ├── transport/                 # Persistent TCP async transport, dedicated 1-hop PairSocket, simulator
│   ├── runtime/                   # Cluster launcher, worker daemon, verified release sync & EP transfer
│   ├── studio/                    # MiniMesh Studio v2 (Swiss UI, 3D MRoPE, dual-venv switch, MCP, telemetry)
│   ├── bench/                     # TP ring runner, EP comparison, workloads, reporting
│   └── profiler/                  # Clock-aligned Perfetto trace recorder
├── configs/                       # Sanitized 5/7-node cluster templates & benchmark prompt suites (Pub40-128)
├── scripts/
│   ├── tb_net/                    # macOS C7 Thunderbolt 4 ring setup, MTU 9000 & mesh verification
│   ├── gate11/                    # 10-trial orig-64, Pub40-128, 100 ms DVFS sweep, stock MLX + relay audit
│   ├── paper/                     # Standalone SHA-256 verifier, LaTeX macro exporter & 6-figure generator
│   └── ...                        # Per-gate cluster runners, MoE offline slicers, numerical oracles
├── bench/                         # Research matrix entrypoint
└── tests/                         # Regression suite (CPU localhost + Apple Silicon MLX)
```

> **Frozen Experimental Artifacts (Zenodo & Hugging Face Mirror):** The 285 SHA-256-verified v1 raw JSON measurements, `macmon` telemetry logs, and Perfetto traces (`v1.0-paper-freeze` through `v1.2-paper-freeze`, commit `812c646`) are permanently archived on Zenodo at canonical DOI [`10.5281/zenodo.24770264`](https://doi.org/10.5281/zenodo.24770264) (`minimesh_artifacts_zenodo.tar.gz`) and mirrored with an interactive manifest viewer on Hugging Face Datasets at [`GRANDPRINCESS/minimesh-experimental-artifacts`](https://huggingface.co/datasets/GRANDPRINCESS/minimesh-experimental-artifacts). To reproduce the exact `arXiv:2612.03838` paper baseline regardless of future v2 development, check out tag `v1.2-paper-freeze`.

---

## Prerequisites

### Local Development / Unit Testing (CPU or Single Apple Silicon Mac)
- Python `>=3.10` (evaluated on **Python `3.12.16`**)
- `numpy>=1.24`, `pytest>=8`
- For figure regeneration: `matplotlib>=3.8`

### Physical Cluster Execution (Apple Silicon)
- **Hardware:** 2–7 Apple Silicon Macs (evaluated cluster: **7 × 16 GiB Apple M4 Mac mini**, wired GPU limit `sysctl iogpu.wired_limit_mb=12800`)
- **OS & MLX Stack:**
  - *v1 Frozen Baseline (`v1.2-paper-freeze`):* macOS **`15.3.1`** (or newer), **MLX `0.32.2`**, **`mlx-lm` `0.32.0`**
  - *v2 `Qwen4-35B-A3B` Isolated Env (`.venv-qwen4`):* **MLX `0.32.5`**, **`mlx-lm` PR #2141**, **`mlx-vlm` `0.8.4`**
- **Networking:**
  - Switched Gigabit Ethernet (`en0`) for control/SSH and dual-fabric fallback
  - Closed point-to-point Thunderbolt 4 ring ($C_7$, MTU 9000, Thunderbolt Bridge disabled) for 1-hop data plane
- **Optional Telemetry:** [`macmon`](https://github.com/vladkens/macmon) installed on each node for 100 ms GPU frequency/power sweeps
- **Checkpoints:** Local safetensors directories for target/draft checkpoints (`Qwen3.5/3.6` for v1; `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` for v2)

---

## Step-by-Step Reproduction

### 1. Low-Barrier Reproduction on 1–3 Macs (No 7-Node Cluster or Model Download Required)

Most of MiniMesh's core hardware/OS walls and exactness invariants can be reproduced on **1 laptop** or **2–3 Macs with Thunderbolt cables** (M1–M4, Mac mini / MacBook / Mac Studio). We track independent community measurements—including deviations on M4 Pro/Max/Ultra or Thunderbolt 5—in [**`REPLICATIONS.md`**](REPLICATIONS.md):

```bash
# (0) Fastest 60-second single-Mac probe (ZERO pip installs or model downloads!):
#     Tests macOS UMA mmap vs. F_NOCACHE page-cache growth + GPU DVFS (if mlx installed) + optional --peer TB4/TB5 link
python3 scripts/probe_mac_walls.py

python3 -m venv .venv
source .venv/bin/activate

# (a) Any Mac or Linux CPU: 296-test protocol, sharding & SSR simulation suite (~30s)
pip install -e ".[test]"
pytest -v

# (b) 1 Apple Silicon Mac: full MLX backend tests + real hybrid-attention SSR oracle check
pip install -e ".[test,metal]"
MINIMESH_BACKEND=mlx pytest -v
python3 scripts/verify_real_qwen35_local.py --model-dir "$MINIMESH_MODELS_DIR/small" --output-dir ./out_oracle

# (c) 1–2 Apple Silicon Macs (with macmon): reproduce the 6–7 ms GPU DVFS idle-bubble cliff
PYTHONPATH=. python3 scripts/gate11/gate11_dvfs.py --help

# (d) 2–3 Macs over Thunderbolt 4/5: 1-hop PairSum latency & 2-hop macOS L3 forwarding cliff
python3 scripts/bench_gate8c_pair.py --help
python3 scripts/bench_gate8a_links.py --help
```

👉 **Have 1–3 Macs?** Run any probe above and open an issue or PR to log your chip/OS/interconnect numbers in [`REPLICATIONS.md`](REPLICATIONS.md)!

### 2. Verify the 285 Frozen v1 Artifacts & Regenerate Paper Metrics / Figures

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
