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

---

## How to Submit a Replication (or Deviation Bug Report)

Open a GitHub Issue or Pull Request adding one row above with:
1. **Hardware & OS:** Chip model(s), unified RAM per node, macOS version (`sw_vers`), MLX version, and cable/MTU config (`ifconfig bridge0` disabled, `mtu 9000` or default `1500`).
2. **Command & Raw Output:** Attach or paste the generated JSON summary / terminal table without cherry-picking.
3. **Deviations Welcome:** If newer macOS kernels, M-Pro/Max/Ultra DVFS governors, or Thunderbolt 5 behave differently from base M4 + TB4, we want to document the exact boundary condition publicly!
