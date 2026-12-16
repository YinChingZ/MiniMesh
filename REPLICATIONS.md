# Independent Community Replications

You do **not** need 7 Mac minis to test or falsify MiniMesh's core hardware and OS findings. Most mechanisms isolate cleanly on **1 Mac** (GPU DVFS idle-bubble sweep & hybrid-cache SSR exactness), **2 Macs + 1 Thunderbolt cable** (1-hop `PairSocket` latency & dual-node PLE/TP sharding), or **3 Macs + 2 Thunderbolt cables** (the 1-hop vs. 2-hop macOS IPv4 L3 forwarding cliff).

We explicitly welcome **both confirmations and deviations**—especially on hardware we did not test in our lab (M1/M2/M3, M4 Pro/Max/Ultra, Thunderbolt 5 / RDMA on newer macOS releases, or 24–128 GiB memory tiers).

---

## 60-Second Zero-Setup Probe (Works on ANY 1–3 Macs, Stdlib-Only!)

Want to test how **your** Mac (M1/M2/M3/M4, Pro/Max/Ultra, 16–512 GiB) handles macOS UMA `mmap` page-cache growth vs. `F_NOCACHE`, GPU idle-bubble DVFS downclocking, and 1-hop vs. 2-hop Thunderbolt links **without downloading any model weights**? Run one file:

```bash
# Single Mac (zero pip installs needed for UMA page-cache probe; auto-runs GPU DVFS if `mlx` is installed):
python3 scripts/probe_mac_walls.py

# Optional 2–3 Mac Thunderbolt 4/5 or LAN probe (run --serve on Node B, --peer <IP> on Node A):
python3 scripts/probe_mac_walls.py --serve
python3 scripts/probe_mac_walls.py --peer <node-b-ip>
```

It prints a ready-to-paste Markdown row for the table below!

---

## Quick Probes You Can Run in 5–10 Minutes

| Setup Needed | What It Tests | Command / Entrypoint | Reference on M4 16 GiB (`macOS 15.3.1`) |
|---|---|---|---|
| **1 Mac (any M1–M4)** | 296-test MLX runtime + Single-Pass Snapshot Rollback (SSR) bitwise parity | `MINIMESH_BACKEND=mlx pytest -v` | `296/296` pass; `0.0` max logit diff |
| **1–2 Macs + `macmon`** | Millisecond GPU DVFS downclock cliff under controlled `0–850 ms` idle bubbles | `PYTHONPATH=. python3 scripts/gate11/gate11_dvfs.py --help` | Stage-1 drop at `6–7 ms` (`1,577 → 799 MHz`, `2.26×–2.67×` latency inflation) |
| **2 Macs + 1 TB4/TB5 cable** | 1-hop MTU 9000 TCP throughput & group-64 Q8 `PairSum` AllReduce latency | `python3 scripts/bench_gate8c_pair.py --help` | `11.01 Gbps` (4 MiB); `178.6–218.0 µs` Q8 `PairSum` |
| **3 Macs chained `A ↔ B ↔ C`** | 1-hop physical TB4 vs. 2-hop macOS IPv4 L3 software forwarding cliff | `python3 scripts/bench_gate8a_links.py --help` | `11.01 Gbps` (1-hop) → `424 Mbps` (2-hop, `25.9×` drop) |

---

## Verified Replication Ledger

| Date | Contributor / Lab | Hardware & macOS | Probe Run | Key Measured Result / Deviation | Raw Log / Issue |
|---|---|---|---|---|---|
| `2026-12` | Authors (Baseline) | `7 × M4 Mac mini 16 GiB`, `macOS 15.3.1`, TB4 MTU 9000 | Full v1 (`v1.2-paper-freeze`) & v2.1 (`Qwen4-35B-A3B`, `v2.1-paper-ready`) | `11.01 Gbps` 1-hop vs `424/186 Mbps` 2/3-hop; `6–7 ms` DVFS cliff; v1 `9.35 tok/s` 27B q8 (`2.64×` vs `mlx.distributed`, `-41.6%` GPU J/tok); v2.1 `14.24 tok/s` `orig-64` (`1.51×`, `2.86 ms` SSR), `13.54 tok/s` `Pub16-128` (`1.63×`), `27.42 tok/s` `B=4` (`-27.0%` J/tok), `0 B` swap @ 32K (`55/55` trials) | [Zenodo `10.5281/zenodo.24770264`](https://doi.org/10.5281/zenodo.24770264) |
| `2026-12` | `@CoderofTheWest` *(External)* | `Apple M4 Pro 24.0 GiB`, `macOS 26.6.2`, `MLX 0.32.5` | `probe_mac_walls.py` *(2 back-to-back runs)* | **UMA wall confirmed:** mmap Δcache `+110.5 / +110.4 MiB` (`p50 128/127 µs`, `p99 256/245 µs`, `7,061/7,064` page-ins) vs `F_NOCACHE` `+0.11 / +0.21 MiB` (`p50 100/103 µs`, `p99 150/135 µs`). **DVFS deviation:** `7 ms` `1.23×/1.21×`, `15 ms` `1.34×/1.36×`, `50 ms` `2.14×/2.07×`, `200 ms` `4.29×/4.43×` (Stage-1 `>2×` cliff shifted from `6–7 ms` to `15–50 ms` on M4 Pro / macOS 26.6.2) | [mlx-lm#2151](https://github.com/ml-explore/mlx-lm/discussions/2151) |
| `2026-12` | `@CoderofTheWest` *(External)* | `Apple M4 Pro 24.0 GiB` (`273 GB/s`), `MLX 0.32.5` | `Qwen4-35B-A3B` (`B2-C6` Q2/Q3) 40-layer active-expert & `K=0..4` sweep | **Active-expert curve confirmed:** `8.00 → 12.57/12.91 → 16.16/16.92 → 19.33/20.15 → 21.87/23.25` (`L=1..5`, `21.4%–45.3%` duplicate slots) closely matches MiniMesh (`8.00 → 12.72 → 16.55 → 20.13 → 23.3`). **Regime split:** static `K=3` still regressed vs `K=1/2` on open prose & `temp=1.0` chat (`50.2` vs `59–61 tok/s` at ~3.1K), whereas higher bandwidth + smaller Q2/Q3 experts let low-entropy code scale through `K=3..4` (`102.8 tok/s`)—motivating confidence-gated adaptive `K` (`+20.7%` on 3.1K chat) | [mlx-lm#2151](https://github.com/ml-explore/mlx-lm/discussions/2151) · [HF Repo](https://huggingface.co/lazzyfair/Qwen4-35B-A3B-COTW-MLX-24GB) |

### Observed Cross-Hardware Deviations & Transparent Follow-Ups

- **DVFS Idle-Bubble Knee Shift (Base M4 `macOS 15.3.1` vs. M4 Pro `macOS 26.6.2`):** `@CoderofTheWest`'s back-to-back M4 Pro runs confirmed both the UMA `mmap` page-cache squeeze (`+110.5 MiB` vs. `+0.1 MiB`, with `F_NOCACHE` also faster on `p50`/`p99`) and the severe `200 ms` DVFS drop (`4.29×–4.43×`), but showed the Stage-1 `>2×` knee shifting right from `6–7 ms` (base M4, `macOS 15.3.1`) into `15–50 ms` on M4 Pro (`macOS 26.6.2`). **Action taken:** We added a `30 ms` probe point to `scripts/probe_mac_walls.py` (and included `50 ms` in its summary row) to localize the knee on M-Pro/Max/Ultra & newer macOS kernels, confirming that keep-warm pulse periods should be startup-calibrated per chip/OS rather than hardcoded to `5 ms`.
- **Bandwidth-Dependent `K` Regime on 256E MoE:** While the 40-layer unique-expert union curve is architecture-invariant across `oQ4e` and `B2-C6`, the optimal speculative depth `K` shifts with `memory_bandwidth / expert_weight_bytes` and prompt entropy (static `K=2` on `120 GB/s` base M4 `oQ4e` vs. adaptive `K ∈ [1..4]` on `273 GB/s` M4 Pro `B2-C6`).

---

## How to Submit a Replication (or Deviation Bug Report)

Open a GitHub Issue or Pull Request adding one row above with:
1. **Hardware & OS:** Chip model(s), unified RAM per node, macOS version (`sw_vers`), MLX version, and cable/MTU config (`ifconfig bridge0` disabled, `mtu 9000` or default `1500`).
2. **Command & Raw Output:** Attach or paste the generated JSON summary / terminal table without cherry-picking.
3. **Deviations Welcome:** If newer macOS kernels, M-Pro/Max/Ultra DVFS governors, or Thunderbolt 5 behave differently from base M4 + TB4, we want to document the exact boundary condition publicly!
