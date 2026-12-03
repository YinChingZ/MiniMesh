#!/usr/bin/env python3
"""Generate all 6 publication-grade figures for the MiniMesh systems paper.

All plotted quantities are loaded programmatically from bundle_raw/data/ and
bundle_raw/traces_selected/ (SHA-256 verified by export_macros.py).
Zero internal milestone jargon; clean Okabe-Ito colorblind-safe palette;
outputs vector PDF + 300-DPI PNG previews into figures/.
"""
from __future__ import annotations

import gzip
import json
import math
import pathlib
import statistics
from typing import Any

import matplotlib as mpl
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np

import argparse
import os

ROOT = pathlib.Path(__file__).resolve().parents[2]
BUNDLE_ROOT = pathlib.Path(os.environ.get("MINIMESH_BUNDLE_ROOT", str(ROOT))).resolve()
BUNDLE = BUNDLE_ROOT / "bundle_raw"
BUNDLE_V11 = BUNDLE_ROOT / "bundle_v1_1"
BUNDLE_V12 = BUNDLE_ROOT / "bundle_v1_2"
DATA = BUNDLE / "data"
DATA_V11 = BUNDLE_V11 / "docs"
DATA_V12 = BUNDLE_V12 / "docs"
TRACES = BUNDLE / "traces_selected"
TRACES_V12 = BUNDLE_V12 / "traces_matched"
FIG_DIR = pathlib.Path(os.environ.get("MINIMESH_FIG_DIR", str(ROOT / "figures"))).resolve()

# Okabe-Ito colorblind-safe muted academic palette
C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_TEAL = "#009E73"
C_AMBER = "#E69F00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_SLATE = "#2B3440"
C_GRAY = "#6B7280"
C_LGRAY = "#E5E7EB"
C_BG = "#F8FAFC"


def set_pub_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 8.0,
            "axes.titlesize": 8.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 7.8,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.5,
            "axes.linewidth": 0.75,
            "axes.edgecolor": "#374151",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "grid.color": "#D1D5DB",
            "grid.linewidth": 0.5,
            "grid.alpha": 0.7,
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )


def load_json(path: pathlib.Path) -> Any:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(path.read_text(encoding="utf-8"))


def save_fig(fig: plt.Figure, stem: str) -> None:
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"  Saved {pdf_path} & {png_path}")


# ==============================================================================
# Figure 1: Dual-Fabric C7 TB4 Ring Topology & 100% 1-Hop Logical Relay Path
# ==============================================================================
def make_fig1(g8a: dict[str, Any], g3_links: list[dict[str, Any]]) -> None:
    pairs1 = [p for p in g8a["mtu_9000"]["native_direct"]["pairs"] if p["hops"] == 1]
    tb1_gbps = statistics.median(
        r["wire_mbps"] for p in pairs1 for r in p["rows"] if r["size_kib"] == 4096 and r["mode"] == "BF16"
    ) / 1000.0
    gige_mbps = statistics.median(
        r["wire_mbps"] for p in g3_links for r in p["rows"] if r["size_kib"] == 512 and r["mode"] == "BF16"
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.50), gridspec_kw={"width_ratios": [0.92, 1.35]})
    fig.subplots_adjust(wspace=0.10)

    # --- Panel (a): Physical Dual-Fabric C7 Ring ---
    ax1.set_xlim(-1.55, 1.55)
    ax1.set_ylim(-1.42, 1.48)
    ax1.set_aspect("equal")
    ax1.axis("off")
    ax1.set_title("(a) Physical C7 TB4 Ring & GigE Plane", pad=5, loc="left", fontsize=7.8)

    R = 1.02
    angles = [math.radians(90 - i * (360 / 7)) for i in range(7)]
    pos = {i + 1: (R * math.cos(a), R * math.sin(a)) for i, a in enumerate(angles)}

    sw = FancyBboxPatch(
        (-0.46, -0.27),
        0.92,
        0.54,
        boxstyle="round,pad=0.04,rounding_size=0.08",
        facecolor="#F3F4F6",
        edgecolor=C_GRAY,
        linewidth=1.0,
        linestyle="--",
        zorder=2,
    )
    ax1.add_patch(sw)
    ax1.text(0, 0.10, "en0 GigE Switch", ha="center", va="center", fontsize=5.4, fontweight="bold", color=C_SLATE, zorder=3)
    ax1.text(0, -0.11, f"~{gige_mbps:.0f} Mbps\n(ctrl / fallback)", ha="center", va="center", fontsize=5.2, color=C_GRAY, linespacing=1.05, zorder=3)

    for i in range(1, 8):
        x, y = pos[i]
        ax1.plot([x * 0.44, x * 0.78], [y * 0.27, y * 0.78], color="#CBD5E1", lw=0.75, ls=":", zorder=1)

    tp_edge_set = {(2, 3): C_TEAL, (4, 5): C_BLUE, (6, 7): C_PURPLE}
    for i in range(1, 8):
        j = (i % 7) + 1
        x1, y1 = pos[i]
        x2, y2 = pos[j]
        if (i, j) in tp_edge_set:
            ax1.plot([x1, x2], [y1, y2], color=tp_edge_set[(i, j)], lw=3.0, solid_capstyle="round", zorder=3)
        else:
            ax1.plot([x1, x2], [y1, y2], color=C_SLATE, lw=1.6, solid_capstyle="round", zorder=2)

    cable_labels = {
        (1, 2): "C1",
        (2, 3): "C2 (TP)",
        (3, 4): "C3",
        (4, 5): "C4 (TP)",
        (5, 6): "C5",
        (6, 7): "C6 (TP)",
        (7, 1): "C7 (ret)",
    }
    for (i, j), lbl in cable_labels.items():
        mx = (pos[i][0] + pos[j][0]) / 2.0
        my = (pos[i][1] + pos[j][1]) / 2.0
        scale = 1.26 if (i, j) in tp_edge_set else 1.20
        col = tp_edge_set.get((i, j), C_SLATE)
        ax1.text(mx * scale, my * scale, lbl, ha="center", va="center", fontsize=5.6, fontweight="bold" if (i, j) in tp_edge_set else "normal", color=col)

    node_roles = {
        1: ("mini01", "Draft", C_AMBER),
        2: ("mini02", "S1-L", C_TEAL),
        3: ("mini03", "S1-R", C_TEAL),
        4: ("mini04", "S2-L", C_BLUE),
        5: ("mini05", "S2-R", C_BLUE),
        6: ("mini06", "S3-L", C_PURPLE),
        7: ("mini07", "S3-R", C_PURPLE),
    }
    for i in range(1, 8):
        x, y = pos[i]
        name, role, col = node_roles[i]
        circ = mpatches.Circle((x, y), 0.23, facecolor="white", edgecolor=col, linewidth=1.6, zorder=4)
        ax1.add_patch(circ)
        ax1.text(x, y + 0.055, name, ha="center", va="center", fontsize=5.7, fontweight="bold", color=C_SLATE, zorder=5)
        ax1.text(x, y - 0.085, role, ha="center", va="center", fontsize=5.3, color=col, fontweight="bold", zorder=5)

    ax1.text(
        0,
        -1.36,
        f"7× 1-hop TB4 edges: {tb1_gbps:.2f} Gbps (MTU 9000) | 7× 16 GiB M4",
        ha="center",
        va="center",
        fontsize=5.8,
        color=C_SLATE,
        bbox=dict(boxstyle="round,pad=0.20", facecolor=C_BG, edgecolor="#CBD5E1", lw=0.6),
    )

    # --- Panel (b): Logical 100% 1-Hop Relay Path: 1 Draft + (TP=2 x PP=3) ---
    # Generous horizontal canvas (0..12.2) so every gap & pod has ample whitespace
    ax2.set_xlim(0.0, 12.2)
    ax2.set_ylim(0.0, 6.4)
    ax2.axis("off")
    ax2.set_title("(b) 100% 1-Hop Logical Relay: 1 Draft + (TP=2 × PP=3)", pad=5, loc="left", fontsize=7.8)

    draft_box = FancyBboxPatch(
        (0.10, 2.05),
        1.88,
        2.90,
        boxstyle="round,pad=0.06,rounding_size=0.14",
        facecolor="#FEF3C7",
        edgecolor=C_AMBER,
        linewidth=1.4,
    )
    ax2.add_patch(draft_box)
    ax2.text(1.04, 4.55, "mini01 (r0)", ha="center", va="center", fontsize=5.7, fontweight="bold", color=C_SLATE)
    ax2.text(1.04, 3.72, "Draft 0.8B\nPropose K\n+ Prefetch", ha="center", va="center", fontsize=5.3, color="#92400E", linespacing=1.15)
    ax2.text(1.04, 2.52, "SSR\nCommit", ha="center", va="center", fontsize=5.3, fontweight="bold", color=C_SLATE, linespacing=1.1)

    stages = [
        (2.90, "Stage 1: L0–20", "mini02 (L)\n+ embed", "mini03 (R)", "C2: Relay\n+ 42× AR", C_TEAL, "#ECFDF5"),
        (6.15, "Stage 2: L21–41", "mini04 (L)", "mini05 (R)", "C4: Relay\n+ 42× AR", C_BLUE, "#EFF6FF"),
        (9.40, "Stage 3: L42–63", "mini06 (L)", "mini07 (R)\n+ lm_head", "C6: Relay\n+ 44× AR", C_PURPLE, "#FDF2F8"),
    ]
    pod_w = 2.55
    for sx, title, top_lbl, bot_lbl, ar_lbl, col, bg in stages:
        pod = FancyBboxPatch(
            (sx, 1.50),
            pod_w,
            4.12,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=bg,
            edgecolor=col,
            linewidth=1.3,
        )
        ax2.add_patch(pod)
        ax2.text(sx + pod_w / 2, 5.34, title, ha="center", va="center", fontsize=5.2, fontweight="bold", color=col)
        b_top = FancyBboxPatch(
            (sx + 0.22, 4.02),
            pod_w - 0.44,
            0.94,
            boxstyle="round,pad=0.04,rounding_size=0.10",
            facecolor="white",
            edgecolor=col,
            linewidth=0.9,
        )
        ax2.add_patch(b_top)
        ax2.text(sx + pod_w / 2, 4.49, top_lbl, ha="center", va="center", fontsize=5.5, fontweight="bold", color=C_SLATE, linespacing=1.1)

        b_bot = FancyBboxPatch(
            (sx + 0.22, 1.74),
            pod_w - 0.44,
            0.94,
            boxstyle="round,pad=0.04,rounding_size=0.10",
            facecolor="white",
            edgecolor=col,
            linewidth=0.9,
        )
        ax2.add_patch(b_bot)
        ax2.text(sx + pod_w / 2, 2.21, bot_lbl, ha="center", va="center", fontsize=5.5, fontweight="bold", color=C_SLATE, linespacing=1.1)

        ar = FancyArrowPatch(
            (sx + pod_w / 2, 3.98),
            (sx + pod_w / 2, 2.72),
            arrowstyle="<->,head_length=3.4,head_width=2.4",
            color=col,
            linewidth=1.4,
        )
        ax2.add_patch(ar)
        ax2.text(
            sx + pod_w / 2,
            3.35,
            ar_lbl,
            ha="center",
            va="center",
            fontsize=4.8,
            fontweight="bold",
            color=col,
            linespacing=1.05,
            bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.94),
        )

    # C1 arrow: mini01 -> mini02 (clean gap 1.98..2.90)
    ax2.add_patch(
        FancyArrowPatch(
            (2.04, 4.49),
            (3.06, 4.49),
            arrowstyle="->,head_length=4,head_width=2.8",
            color=C_SLATE,
            linewidth=1.35,
        )
    )
    ax2.text(2.46, 4.92, "C1\ntokens", ha="center", va="center", fontsize=4.9, color=C_SLATE, linespacing=1.05)

    # C3 arrow: mini03 -> mini04 (clean gap 5.45..6.15)
    ax2.add_patch(
        FancyArrowPatch(
            (5.30, 2.21),
            (6.32, 4.49),
            arrowstyle="->,head_length=4,head_width=2.8",
            color=C_SLATE,
            linewidth=1.35,
            connectionstyle="arc3,rad=-0.08",
        )
    )
    ax2.text(
        5.80,
        3.35,
        "C3\nBF16",
        ha="center",
        va="center",
        fontsize=4.8,
        fontweight="bold",
        color=C_SLATE,
        linespacing=1.05,
        bbox=dict(boxstyle="round,pad=0.07", facecolor="white", edgecolor="#CBD5E1", lw=0.4, alpha=0.95),
    )

    # C5 arrow: mini05 -> mini06 (clean gap 8.70..9.40)
    ax2.add_patch(
        FancyArrowPatch(
            (8.55, 2.21),
            (9.57, 4.49),
            arrowstyle="->,head_length=4,head_width=2.8",
            color=C_SLATE,
            linewidth=1.35,
            connectionstyle="arc3,rad=-0.08",
        )
    )
    ax2.text(
        9.05,
        3.35,
        "C5\nBF16",
        ha="center",
        va="center",
        fontsize=4.8,
        fontweight="bold",
        color=C_SLATE,
        linespacing=1.05,
        bbox=dict(boxstyle="round,pad=0.07", facecolor="white", edgecolor="#CBD5E1", lw=0.4, alpha=0.95),
    )

    # Cable #7 return along bottom
    ax2.plot([10.675, 10.675, 1.04, 1.04], [1.72, 0.68, 0.68, 2.00], color=C_VERM, lw=1.45)
    ax2.add_patch(
        FancyArrowPatch(
            (1.04, 1.72),
            (1.04, 2.04),
            arrowstyle="->,head_length=4.2,head_width=2.8",
            color=C_VERM,
            linewidth=1.45,
        )
    )
    ax2.text(
        6.10,
        0.68,
        "Cable #7 (1-hop return): compact 4(K+1) B uint32 argmax IDs → mini01",
        ha="center",
        va="center",
        fontsize=5.4,
        fontweight="bold",
        color=C_VERM,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFF7ED", edgecolor=C_VERM, lw=0.7),
    )

    ax2.text(
        6.10,
        6.02,
        "Zero multi-hop TB4 traffic: every activation, intra-stage relay, AllReduce & feedback is 1-hop",
        ha="center",
        va="center",
        fontsize=5.5,
        color=C_SLATE,
        style="italic",
    )

    save_fig(fig, "fig1_topology")


# ==============================================================================
# Figure 2: Three Hardware Walls (3-Panel Flagship Double-Column Figure)
# ==============================================================================
def make_fig2(
    g8a: dict[str, Any],
    g3_links: list[dict[str, Any]],
    g9_dvfs: dict[str, Any],
    g9_moe: dict[str, Any],
    g11_moe40: dict[str, Any],
    g11_dvfs: dict[str, Any],
) -> None:
    fig = plt.figure(figsize=(7.0, 2.42))
    ax1 = fig.add_axes([0.072, 0.18, 0.200, 0.71])
    ax2 = fig.add_axes([0.348, 0.18, 0.270, 0.71])
    ax3 = fig.add_axes([0.735, 0.18, 0.256, 0.71])

    # --- Panel (a): Dual-Speed TB4 Cliff ---
    def tb_med(group: str, hops: int, sz: int = 4096) -> tuple[float, float]:
        pairs = [p for p in g8a["mtu_9000"][group]["pairs"] if p["hops"] == hops]
        bw = statistics.median(r["wire_mbps"] for p in pairs for r in p["rows"] if r["size_kib"] == sz and r["mode"] == "BF16")
        rtt64 = statistics.median(pr["median_ms"] for p in pairs for pr in p["payload_rtt"] if pr["size_kib"] == 64 and pr["mode"] == "BF16")
        return bw, rtt64

    bw1, _ = tb_med("native_direct", 1)
    bw2, rtt2 = tb_med("one_mss_routed", 2)
    bw3, rtt3 = tb_med("one_mss_routed", 3)
    gige_bw = statistics.median(r["wire_mbps"] for p in g3_links for r in p["rows"] if r["size_kib"] == 512 and r["mode"] == "BF16")

    labels_a = ["TB4\n1-hop", "GigE\nSwitch", "TB4\n2-hop", "TB4\n3-hop"]
    vals_a = [bw1, gige_bw, bw2, bw3]
    cols_a = [C_TEAL, C_BLUE, C_AMBER, C_VERM]
    x_a = np.arange(len(labels_a))

    bars = ax1.bar(x_a, vals_a, width=0.58, color=cols_a, edgecolor=C_SLATE, linewidth=0.6, zorder=3)
    ax1.set_yscale("log")
    ax1.set_ylim(60, 48000)
    ax1.set_xticks(x_a)
    ax1.set_xticklabels(labels_a, fontsize=6.4)
    ax1.set_ylabel("BF16 Wire BW (Mbps, log)", fontsize=7.3)
    ax1.set_title("(a) Dual-Speed TB4 Cliff", pad=5, loc="left", fontsize=7.8)
    ax1.grid(axis="y", linestyle="--", zorder=0)

    annots_a = [
        f"{bw1/1000:.2f}G",
        f"{gige_bw:.0f}M",
        f"{bw2:.0f}M\n({rtt2:.2f}ms)",
        f"{bw3:.0f}M\n({rtt3:.2f}ms)",
    ]
    for bar, txt in zip(bars, annots_a):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h * 1.18, txt, ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=C_SLATE, linespacing=0.95)

    ratio_3 = bw1 / bw3
    ax1.annotate(
        f"{ratio_3:.0f}× cliff",
        xy=(3.0, bw3 * 2.8),
        xytext=(1.65, 9200),
        ha="center",
        fontsize=6.0,
        fontweight="bold",
        color=C_VERM,
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=1.0, connectionstyle="arc3,rad=-0.18"),
    )

    # --- Panel (b): M4 Two-Stage DVFS Collapse + 100 ms macmon GPU Frequency ---
    def extract_series(rows: int, active: bool) -> tuple[list[int], list[float]]:
        pts: dict[int, float] = {}
        for c in g9_dvfs["conditions"]:
            if c["node"] == "mini02" and c["rows"] == rows and c["active"] == active:
                g = c["gap_ms"]
                if g not in pts or c["sweep"] == "grid":
                    pts[g] = c["total_ms"]["median"]
        xs = sorted(pts.keys())
        return xs, [pts[x] for x in xs]

    x_t5_off, y_t5_off = extract_series(5, False)
    x_t1_off, y_t1_off = extract_series(1, False)
    x_t5_on, y_t5_on = extract_series(5, True)
    x_t1_on, y_t1_on = extract_series(1, True)

    ax2.plot(x_t5_off, y_t5_off, "-o", color=C_VERM, lw=1.40, ms=2.3, label="T=5 Off", zorder=4)
    ax2.plot(x_t1_off, y_t1_off, "-s", color=C_AMBER, lw=1.20, ms=2.1, label="T=1 Off", zorder=3)
    ax2.plot(x_t5_on, y_t5_on, "--^", color=C_BLUE, lw=1.20, ms=2.3, label="T=5 Warm", zorder=4)
    ax2.plot(x_t1_on, y_t1_on, "--v", color=C_TEAL, lw=1.05, ms=2.1, label="T=1 Warm", zorder=3)

    ax2.set_xscale("symlog", linthresh=15)
    ax2.set_xlim(-0.5, 1180)
    ax2.set_xticks([0, 6, 15, 50, 200, 850])
    ax2.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax2.set_ylim(30, 470)
    ax2.set_xlabel("Inter-Call Idle Gap (ms, symlog)", fontsize=7.2)
    ax2.set_ylabel("22-Layer TP=2 Latency (ms)", fontsize=7.2)
    ax2.set_title("(b) M4 Two-Stage DVFS & 100 ms Clock", pad=5, loc="left", fontsize=7.5)
    ax2.grid(True, linestyle="--", zorder=0)

    ax2.axvspan(6, 7.5, color=C_VERM, alpha=0.14, zorder=1)
    ax2.annotate(
        "Stage 1: 6–7 ms (2.3–2.7×)",
        xy=(7, 186),
        xytext=(20, 226),
        fontsize=5.0,
        fontweight="bold",
        color=C_VERM,
        ha="left",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88),
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.85),
    )

    s2_ratio = y_t5_off[-1] / y_t5_off[0]
    ax2.annotate(
        f"Stage 2\n850 ms\n({s2_ratio:.2f}×)",
        xy=(850, y_t5_off[-1]),
        xytext=(220, 412),
        fontsize=5.25,
        fontweight="bold",
        color="#991B1B",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.85),
        arrowprops=dict(arrowstyle="->", color="#991B1B", lw=0.85),
    )

    # Secondary right axis: 100 ms macmon Active GPU Frequency (MHz) from v1.2 sweep
    dv_t1_off = sorted(
        [(c["gap_ms"], c["cycle_metrics"]["active_mhz"]) for c in g11_dvfs["conditions"] if c["node"] == "mini02" and c["rows"] == 1 and not c["active"]],
        key=lambda t: t[0],
    )
    dv_t5_on = sorted(
        [(c["gap_ms"], c["cycle_metrics"]["active_mhz"]) for c in g11_dvfs["conditions"] if c["node"] == "mini02" and c["rows"] == 5 and c["active"]],
        key=lambda t: t[0],
    )
    r_t1_m2 = next(
        c["pearson"] for c in g11_dvfs["correlations"]
        if c["scope"] == "forward_window_metrics" and c["node"] == "mini02" and c["rows"] == 1 and not c["active"]
    )
    ax2r = ax2.twinx()
    ax2r.spines["top"].set_visible(False)
    ax2r.spines["right"].set_visible(True)
    ax2r.spines["right"].set_color(C_PURPLE)
    ax2r.tick_params(axis="y", colors=C_PURPLE, labelsize=6.0, length=2.4)
    ax2r.plot([x for x, _ in dv_t5_on], [y for _, y in dv_t5_on], "-.", color=C_PURPLE, lw=1.0, alpha=0.88, zorder=2)
    ax2r.plot([x for x, _ in dv_t1_off], [y for _, y in dv_t1_off], ":", color="#9D174D", lw=1.25, alpha=0.95, zorder=2)
    ax2r.set_ylabel("GPU Clock (MHz, 100 ms)", fontsize=6.6, color=C_PURPLE, labelpad=2)
    ax2r.set_ylim(200, 1900)
    ax2r.set_yticks([400, 800, 1200, 1600])

    # Clear inline labels for the two clock curves in wide-open whitespace
    ax2r.text(
        8.5,
        1625,
        "MHz: Warm (~1,575)",
        fontsize=4.65,
        fontweight="bold",
        color=C_PURPLE,
        ha="left",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.85),
    )
    ax2r.annotate(
        f"MHz: T=1 Off\n1,577→799 @7ms (r={r_t1_m2:.3f})",
        xy=(7.0, 815.0),
        xytext=(15.0, 1280.0),
        fontsize=4.55,
        fontweight="bold",
        color="#9D174D",
        ha="left",
        va="center",
        linespacing=1.05,
        bbox=dict(boxstyle="round,pad=0.11", facecolor="white", edgecolor="#FBCFE8", lw=0.45, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color="#9D174D", lw=0.75, connectionstyle="arc3,rad=0.14"),
    )

    handles1, lbls1 = ax2.get_legend_handles_labels()
    ax2.legend(
        handles1,
        lbls1,
        loc="lower right",
        bbox_to_anchor=(0.99, 0.01),
        ncol=2,
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        edgecolor="#CBD5E1",
        fontsize=5.0,
        handlelength=1.2,
        columnspacing=0.45,
        handletextpad=0.25,
    )

    # --- Panel (c): MoE Phase-Shift Skew (40x256, 4 domains + Pub40 per-prompt & pooled) ---
    doms = ["orig", "code", "math", "prose"]
    dom_labels = ["Orig", "Code", "Math", "Prose", "Pub40\n(per)", "Pool40\n(static)"]
    pref_top16 = [g9_moe[d]["metrics"]["prefill_top16"] * 100.0 for d in doms]
    dec_top16 = [g9_moe[d]["metrics"]["decode_top16"] * 100.0 for d in doms]
    dec_on_pref = [g9_moe[d]["metrics"]["decode_mass_on_prefill_top16"] * 100.0 for d in doms]
    ginis = [g9_moe[d]["metrics"]["prefill_gini"] for d in doms]

    # Per-prompt mean±SD across 40 prompts
    pp_pref = [x["metrics"]["prefill_top16"] * 100.0 for x in g11_moe40["per_prompt"]]
    pp_dec = [x["metrics"]["decode_top16"] * 100.0 for x in g11_moe40["per_prompt"]]
    pp_dop = [x["metrics"]["decode_mass_on_prefill_top16"] * 100.0 for x in g11_moe40["per_prompt"]]
    pp_g = [x["metrics"]["prefill_gini"] for x in g11_moe40["per_prompt"]]
    pref_top16.append(statistics.mean(pp_pref))
    dec_top16.append(statistics.mean(pp_dec))
    dec_on_pref.append(statistics.mean(pp_dop))
    ginis.append(statistics.mean(pp_g))
    pp_dop_sd = statistics.stdev(pp_dop)

    # 40-prompt pooled (global static shadow table)
    mp = g11_moe40["pooled"]["metrics"]
    pref_top16.append(mp["prefill_top16"] * 100.0)
    dec_top16.append(mp["decode_top16"] * 100.0)
    dec_on_pref.append(mp["decode_mass_on_prefill_top16"] * 100.0)
    ginis.append(mp["prefill_gini"])

    x_c = np.arange(len(dom_labels))
    w = 0.24
    ax3.bar(x_c - w, pref_top16, width=w, color=C_BLUE, edgecolor=C_SLATE, lw=0.45, label="Prefill Top-16", zorder=3)
    ax3.bar(x_c, dec_top16, width=w, color=C_SKY, edgecolor=C_SLATE, lw=0.45, label="Decode Top-16", zorder=3)
    b3 = ax3.bar(x_c + w, dec_on_pref, width=w, color=C_VERM, edgecolor=C_SLATE, lw=0.45, label="Dec on Pref Top-16", zorder=3)

    ax3.errorbar(x_c[4] + w, dec_on_pref[4], yerr=pp_dop_sd, fmt="none", ecolor=C_SLATE, elinewidth=0.75, capsize=1.8, zorder=4)
    ax3.axvline(3.5, color="#9CA3AF", linestyle="--", linewidth=0.75, zorder=2)

    ax3.set_xlim(-0.55, 5.65)
    ax3.set_ylim(0, 79)
    ax3.set_xticks(x_c)
    ax3.set_xticklabels(dom_labels, fontsize=5.0)
    ax3.set_ylabel("Expert Dispatch Mass (%)", fontsize=7.1)
    ax3.set_title("(c) MoE Phase-Shift Skew (40×256)", pad=5, loc="left", fontsize=7.5)
    ax3.grid(axis="y", linestyle="--", zorder=0)

    for i, bar in enumerate(b3):
        h = bar.get_height()
        y_off = (pp_dop_sd + 1.5) if i == 4 else 1.4
        ax3.text(
            bar.get_x() + bar.get_width() * 0.65,
            h + y_off,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=4.15,
            fontweight="bold",
            color=C_VERM,
        )
    for i, g in enumerate(ginis):
        top_y = max(pref_top16[i], dec_top16[i]) + 1.5
        ax3.text(x_c[i] - 0.14, top_y, f"G={g:.2f}", ha="center", va="bottom", fontsize=4.15, color=C_GRAY)

    ax3.legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="#CBD5E1",
        fontsize=4.75,
        handlelength=0.95,
        handletextpad=0.28,
    )

    save_fig(fig, "fig2_hardware_walls")


# ==============================================================================
# Figure 3: Option-1 Zero-Weight-Read Speculative Verification & Rollback
# ==============================================================================
def make_fig3(g8b: dict[str, Any], g8c: dict[str, Any]) -> None:
    k3_runs = [r for r in g8b["runs"] if r["mode"] == "k3" and r["fabric"] == "tb7" and r["streams"] == 1]
    min_commit = sum(r["stats"]["commit_total"] for r in k3_runs) / sum(r["stats"]["rounds"] for r in k3_runs)
    max_commit = g8c["q8_summary"]["k4"]["commit"]

    fig, ax = plt.subplots(figsize=(7.0, 2.24))
    ax.set_xlim(0, 10.0)
    ax.set_ylim(0, 4.7)
    ax.axis("off")

    # ---- Top Row: Naive Replay + Bonus Forward ----
    top_bg = FancyBboxPatch(
        (0.08, 2.70),
        9.84,
        1.85,
        boxstyle="round,pad=0.04,rounding_size=0.12",
        facecolor="#FEF2F2",
        edgecolor="#FCA5A5",
        linewidth=1.0,
    )
    ax.add_patch(top_bg)
    ax.text(
        0.24,
        4.32,
        "Baseline: Naive Speculative Verification + Recurrent Replay + Separate Bonus Forward",
        ha="left",
        va="center",
        fontsize=7.1,
        fontweight="bold",
        color="#991B1B",
    )

    naive_steps = [
        (0.24, 2.05, "1. Target Verify\n(K sequential/batch\npasses over weights)", "#FEE2E2", "#DC2626"),
        (2.58, 1.95, "2. Rejection @ a < K\nRollback linear\nDeltaNet state?", "#FEE2E2", "#DC2626"),
        (4.82, 2.25, "3. Full Recurrent Replay\nRe-run accepted prefix a\n(O(a) extra weight reads)", "#FECACA", "#B91C1C"),
        (7.36, 2.38, "4. Separate Bonus Pass\n+1× full-pipeline\nweight read", "#FECACA", "#B91C1C"),
    ]
    for x, w, txt, fc, ec in naive_steps:
        b = FancyBboxPatch((x, 2.92), w, 1.12, boxstyle="round,pad=0.04,rounding_size=0.1", facecolor=fc, edgecolor=ec, linewidth=1.0)
        ax.add_patch(b)
        ax.text(x + w / 2, 3.48, txt, ha="center", va="center", fontsize=6.1, color=C_SLATE, linespacing=1.15)

    for x_arr in [2.32, 4.56, 7.10]:
        ax.add_patch(FancyArrowPatch((x_arr, 3.48), (x_arr + 0.24, 3.48), arrowstyle="->,head_length=4,head_width=2.8", color="#B91C1C", lw=1.3))

    # ---- Bottom Row: MiniMesh Single-Pass (K+1) + Option-1 Rollback ----
    bot_bg = FancyBboxPatch(
        (0.08, 0.12),
        9.84,
        2.38,
        boxstyle="round,pad=0.04,rounding_size=0.12",
        facecolor="#ECFDF5",
        edgecolor="#6EE7B7",
        linewidth=1.1,
    )
    ax.add_patch(bot_bg)
    ax.text(
        0.24,
        2.28,
        "MiniMesh: Single-Pass (K+1) Joint Verification + Snapshot Rollback (SSR)",
        ha="left",
        va="center",
        fontsize=7.1,
        fontweight="bold",
        color="#065F46",
    )

    b1 = FancyBboxPatch((0.20, 0.52), 1.54, 1.50, boxstyle="round,pad=0.04,rounding_size=0.1", facecolor="white", edgecolor=C_TEAL, lw=1.1)
    ax.add_patch(b1)
    ax.text(0.97, 1.74, "1. Pack (K+1)", ha="center", va="center", fontsize=5.6, fontweight="bold", color=C_TEAL)
    ax.text(0.97, 1.08, "$[t_{\\mathrm{last}}, d_1..d_K]$\nCausal mask\n1× weight read", ha="center", va="center", fontsize=5.4, color=C_SLATE, linespacing=1.15)

    b2 = FancyBboxPatch((2.04, 0.52), 3.48, 1.50, boxstyle="round,pad=0.04,rounding_size=0.1", facecolor="white", edgecolor=C_BLUE, lw=1.1)
    ax.add_patch(b2)
    ax.text(3.78, 1.80, "2. Single-Pass Joint Forward (0 Bonus)", ha="center", va="center", fontsize=5.5, fontweight="bold", color=C_BLUE)
    ax.text(3.78, 1.42, r"Shared-weight QMV + DeltaNet capture ($S_{-1}\!\to\!S_0..S_4$)", ha="center", va="center", fontsize=4.65, color=C_SLATE)

    # Entering committed state S_{-1} -> captured snapshots S_0..S_4
    sb_init = FancyBboxPatch((2.12, 0.64), 0.44, 0.48, boxstyle="round,pad=0.02,rounding_size=0.06", facecolor="#FEF3C7", edgecolor=C_AMBER, lw=0.9)
    ax.add_patch(sb_init)
    ax.text(2.34, 0.88, r"$S_{-1}$", ha="center", va="center", fontsize=5.7, fontweight="bold", color="#92400E")
    ax.add_patch(FancyArrowPatch((2.58, 0.88), (2.74, 0.88), arrowstyle="->,head_length=3,head_width=2.2", color=C_SLATE, lw=0.9))

    slot_labels = ["$S_0$", "$S_1$", "$S_2$", "$S_3$", "$S_4$"]
    for idx, sl in enumerate(slot_labels):
        sx = 2.76 + idx * 0.54
        is_acc = idx <= 2
        fc = "#D1FAE5" if is_acc else "#F3F4F6"
        ec = C_TEAL if is_acc else "#9CA3AF"
        sb = FancyBboxPatch((sx, 0.64), 0.44, 0.48, boxstyle="round,pad=0.02,rounding_size=0.06", facecolor=fc, edgecolor=ec, lw=0.9)
        ax.add_patch(sb)
        ax.text(sx + 0.22, 0.88, sl, ha="center", va="center", fontsize=5.8, fontweight="bold", color=C_SLATE if is_acc else C_GRAY)
    ax.text(3.78, 0.31, r"Entering $S_{-1}{=}S_{\mathrm{committed}}$; captured conv + FP32 snapshots $[S_0..S_K]$ (retain $S_a$, drop tail)", ha="center", va="center", fontsize=4.95, color="#065F46", fontweight="bold")

    b3 = FancyBboxPatch((5.82, 0.52), 1.68, 1.50, boxstyle="round,pad=0.04,rounding_size=0.1", facecolor="white", edgecolor=C_PURPLE, lw=1.1)
    ax.add_patch(b3)
    ax.text(6.66, 1.74, "3. Compact Return", ha="center", va="center", fontsize=5.4, fontweight="bold", color=C_PURPLE)
    ax.text(6.66, 1.06, "Tail argmax only\n4(K+1) B uint32\n(vs. ~2.5 MB BF16\nlogits, K=4)", ha="center", va="center", fontsize=5.0, color=C_SLATE, linespacing=1.12)

    b4 = FancyBboxPatch((7.80, 0.52), 1.98, 1.50, boxstyle="round,pad=0.04,rounding_size=0.1", facecolor="#D1FAE5", edgecolor=C_TEAL, lw=1.3)
    ax.add_patch(b4)
    ax.text(8.79, 1.74, "4. Piggybacked Commit", ha="center", va="center", fontsize=5.4, fontweight="bold", color="#065F46")
    ax.text(
        8.79,
        1.06,
        f"Select $S_a$ + trim KV ptr\n{min_commit:.2f}–{max_commit:.2f} ms / round\n0 weight reads · 0 ACK",
        ha="center",
        va="center",
        fontsize=5.3,
        fontweight="bold",
        color=C_SLATE,
        linespacing=1.15,
    )

    for x_arr in [1.76, 5.54, 7.52]:
        ax.add_patch(FancyArrowPatch((x_arr, 1.27), (x_arr + 0.26, 1.27), arrowstyle="->,head_length=4,head_width=2.8", color=C_TEAL, lw=1.4))

    save_fig(fig, "fig3_option1_rollback")


# ==============================================================================
# Figure 4: End-to-End Ablation Waterfall & External Baseline Comparison (v1.2)
# ==============================================================================
def make_fig4(
    g6: dict[str, Any],
    g7b: dict[str, Any],
    g9_ext: dict[str, Any],
    g11_h10: dict[str, Any],
    g11_stock: dict[str, Any],
    g11_pub40: dict[str, Any],
) -> None:
    h10 = {(c["model"], c["mode"], c["keepwarm"]): c["metrics"]["decode_tps"] for c in g11_h10["configurations"]}
    st5 = {(c["model"], c["fabric"]): c["timed_stats"]["decode_tps"] for c in g11_stock["configurations"]}
    p40 = {(r["model"], r["mode"], r["dataset"]): r for r in g11_pub40["per_dataset_and_mode"]}

    stock_q8_tb = st5[("q8", "tb-relay")]["mean"]
    stock_q8_sd = st5[("q8", "tb-relay")]["sample_sd"]

    q8_pp7 = h10[("q8", "pp", "off")]["mean"]
    q8_pp7_sd = h10[("q8", "pp", "off")]["sample_sd"]
    k4_runs = g6["runs"]["q8_fixed4"]
    q8_spec6 = (63.0 * len(k4_runs)) / sum(r["decode_s"] for r in k4_runs)

    q8_tp_nokw = h10[("q8", "tp", "off")]["mean"]
    q8_tp_nokw_sd = h10[("q8", "tp", "off")]["sample_sd"]
    q8_tp_kw = h10[("q8", "tp", "decode_only")]["mean"]
    q8_tp_kw_sd = h10[("q8", "tp", "decode_only")]["sample_sd"]
    q8_k4_kw = h10[("q8", "k4", "decode_only")]["mean"]
    q8_k4_kw_sd = h10[("q8", "k4", "decode_only")]["sample_sd"]

    q8_gsm_k5 = p40[("q8", "k5", "GSM8K")]["metrics"]["decode_tps"]["mean"]
    q8_gsm_k5_sp = p40[("q8", "k5", "GSM8K")]["speedup_vs_model_pp7"]

    ep7_runs = [r for r in g7b["single"] if r["mode"] == "uniform"]
    moe_ep7 = (63.0 * len(ep7_runs)) / sum(r["decode_s"] for r in ep7_runs)
    moe_pp7 = h10[("moe", "pp", "off")]["mean"]
    moe_pp7_sd = h10[("moe", "pp", "off")]["sample_sd"]
    moe_spec_orig = h10[("moe", "k3", "off")]["mean"]
    moe_spec_orig_sd = h10[("moe", "k3", "off")]["sample_sd"]
    moe_he_adap = p40[("moe", "adaptive", "HumanEval")]["metrics"]["decode_tps"]["mean"]
    moe_he_adap_sp = p40[("moe", "adaptive", "HumanEval")]["speedup_vs_model_pp7"]

    stock_min_gib = sum(g9_ext["moe_deployment"]["shared_required_original_files"].values()) / (1024**3)
    mini6_usable_gib = (g9_ext["moe_deployment"]["mini06_free_bytes"] - g9_ext["moe_deployment"]["floor_bytes"]) / (1024**3)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.60), gridspec_kw={"width_ratios": [1.44, 1.0]})
    fig.subplots_adjust(wspace=0.26)

    # --- Panel (a): 7-Node Dense 27B q8 (27.48 GiB) ---
    labels_q8 = [
        "Stock\nmlx.dist\n(TB4, 5t)",
        "PP=7\nOverlap\n(10t)",
        "1+6 Spec\nK=4\n(GigE)",
        "TP×PP\nNo KW\n(10t)",
        "TP×PP\n+ KW\n(10t)",
        "1+TP K=4\n+ KW\n(10t)",
        "1+TP K=5\n+ KW\n(GSM8K)",
    ]
    vals_q8 = [stock_q8_tb, q8_pp7, q8_spec6, q8_tp_nokw, q8_tp_kw, q8_k4_kw, q8_gsm_k5]
    sds_q8 = [stock_q8_sd, q8_pp7_sd, 0.0, q8_tp_nokw_sd, q8_tp_kw_sd, q8_k4_kw_sd, 0.0]
    cols_q8 = [C_GRAY, C_SKY, C_BLUE, C_VERM, C_AMBER, C_TEAL, "#047857"]
    hatches_q8 = ["///", "", "", "xxx", "", "", ""]

    x1 = np.arange(len(labels_q8))
    bars1 = ax1.bar(
        x1,
        vals_q8,
        yerr=[s if s > 0 else np.nan for s in sds_q8],
        error_kw=dict(ecolor=C_SLATE, elinewidth=0.75, capsize=2.0),
        width=0.56,
        color=cols_q8,
        edgecolor=C_SLATE,
        linewidth=0.7,
        zorder=3,
    )
    for bar, h in zip(bars1, hatches_q8):
        if h:
            bar.set_hatch(h)

    ax1.axvline(0.5, color=C_GRAY, linestyle=":", linewidth=0.9, zorder=2)
    ax1.axvline(5.5, color="#9CA3AF", linestyle="--", linewidth=0.85, zorder=2)
    ax1.text(3.0, 17.5, "orig-64 (10-trial mean±sd)", ha="center", va="top", fontsize=5.2, color=C_GRAY, style="italic")
    ax1.text(6.0, 17.5, "Pub40\npeak", ha="center", va="top", fontsize=5.0, color="#065F46", style="italic", linespacing=0.95)

    ax1.set_ylim(0, 18.2)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(labels_q8, fontsize=5.1)
    ax1.set_ylabel("Decode Throughput (tok/s)", fontsize=7.5)
    ax1.set_title("(a) 7-Node Dense 27B q8 (27.48 GiB)", pad=5, loc="left", fontsize=7.9)
    ax1.grid(axis="y", linestyle="--", zorder=0)

    for i, (bar, v, sd) in enumerate(zip(bars1, vals_q8, sds_q8)):
        extra = ""
        if i == 5:
            extra = f"\n({v/stock_q8_tb:.2f}× stk)"
        elif i == 6:
            extra = f"\n({q8_gsm_k5_sp:.2f}× PP)"
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            v + sd + 0.32,
            f"{v:.2f}{extra}",
            ha="center",
            va="bottom",
            fontsize=5.25,
            fontweight="bold",
            color=C_VERM if i == 3 else C_SLATE,
            linespacing=1.10,
        )

    ax1.annotate(
        "DVFS\ncollapse",
        xy=(3, q8_tp_nokw + 1.45),
        xytext=(3, 6.9),
        ha="center",
        fontsize=5.4,
        fontweight="bold",
        color=C_VERM,
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.9),
    )

    # --- Panel (b): 7-Node Sparse 35B-A3B MoE (19.03 GiB) ---
    labels_moe = [
        "Stock\nmlx_lm\n(PP)",
        "EP=7\nUniform\n(GigE)",
        "PP=7\nUnprof\n(10t)",
        "1+6 Spec\nK=3 TB4\n(10t)",
        "1+6 Adap\nTB4\n(HumEval)",
    ]
    vals_moe = [0.0, moe_ep7, moe_pp7, moe_spec_orig, moe_he_adap]
    sds_moe = [0.0, 0.0, moe_pp7_sd, moe_spec_orig_sd, 0.0]
    cols_moe = ["#FEE2E2", C_VERM, C_BLUE, C_TEAL, "#047857"]
    x2 = np.arange(len(labels_moe))

    ax2.bar(
        x2,
        vals_moe,
        yerr=[s if s > 0 else np.nan for s in sds_moe],
        error_kw=dict(ecolor=C_SLATE, elinewidth=0.75, capsize=2.0),
        width=0.56,
        color=cols_moe,
        edgecolor=C_SLATE,
        linewidth=0.7,
        zorder=3,
    )
    ax2.axvline(0.5, color=C_GRAY, linestyle=":", linewidth=0.9, zorder=2)
    ax2.axvline(3.5, color="#9CA3AF", linestyle="--", linewidth=0.85, zorder=2)
    ax2.text(2.0, 35.8, "orig-64 (10t)", ha="center", va="top", fontsize=5.2, color=C_GRAY, style="italic")
    ax2.text(4.0, 35.8, "Pub40\npeak", ha="center", va="top", fontsize=5.0, color="#065F46", style="italic", linespacing=0.95)

    inf_box = FancyBboxPatch(
        (-0.40, 0.8),
        0.80,
        14.2,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        facecolor="#FEF2F2",
        edgecolor=C_VERM,
        linestyle="--",
        linewidth=1.0,
        zorder=3,
    )
    ax2.add_patch(inf_box)
    ax2.text(
        0.0,
        7.9,
        f"Disk OOM\nmini06\n{stock_min_gib:.1f} GiB\n> {mini6_usable_gib:.1f} GiB",
        ha="center",
        va="center",
        fontsize=4.1,
        fontweight="bold",
        color="#991B1B",
        linespacing=1.22,
        zorder=4,
    )

    ax2.set_ylim(0, 37.0)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels_moe, fontsize=5.35)
    ax2.set_ylabel("Decode Throughput (tok/s)", fontsize=7.5)
    ax2.set_title("(b) 7-Node Sparse 35B-A3B MoE (19.03 GiB)", pad=5, loc="left", fontsize=7.9)
    ax2.grid(axis="y", linestyle="--", zorder=0)

    for i in range(1, len(vals_moe)):
        v = vals_moe[i]
        sd = sds_moe[i]
        extra = ""
        if i == 3:
            extra = f"\n({v/moe_pp7:.2f}× PP)"
        elif i == 4:
            extra = f"\n({moe_he_adap_sp:.2f}× PP)"
        ax2.text(
            x2[i],
            v + sd + 0.65,
            f"{v:.2f}{extra}",
            ha="center",
            va="bottom",
            fontsize=5.25,
            fontweight="bold",
            color=C_SLATE,
            linespacing=1.10,
        )

    ax2.annotate(
        f"{moe_spec_orig/moe_ep7:.1f}× vs EP",
        xy=(2.75, moe_spec_orig + 5.0),
        xytext=(1.45, 30.8),
        ha="center",
        fontsize=5.5,
        fontweight="bold",
        color="#065F46",
        arrowprops=dict(arrowstyle="->", color="#065F46", lw=0.9, connectionstyle="arc3,rad=-0.12"),
    )

    save_fig(fig, "fig4_ablation_waterfall")


# ==============================================================================
# Figure 5: Strictly Matched K=4 Aligned 7-Rank Perfetto Trace (Steady-State Round #2)
# ==============================================================================
def extract_window_spans(trace_path: pathlib.Path, t0: float, t1: float) -> dict[str, Any]:
    doc = load_json(trace_path)
    evs = [e for e in doc["traceEvents"] if e.get("ph") == "X"]
    dur_ms = (t1 - t0) / 1000.0

    per_rank: dict[int, dict[str, list[tuple[float, float]]]] = {}
    for r in range(7):
        revs = [e for e in evs if e["pid"] == r and e["ts"] + e["dur"] >= t0 and e["ts"] <= t1]

        def clip(ev: dict[str, Any]) -> tuple[float, float] | None:
            a = max(0.0, (ev["ts"] - t0) / 1000.0)
            b = min(dur_ms, (ev["ts"] + ev["dur"] - t0) / 1000.0)
            return (a, b - a) if b > a else None

        compute, allreduce, relay, warm = [], [], [], []
        has_tp_reduce = any(e["args"].get("op") == "tp_reduce" for e in revs)
        for e in revs:
            op = e["args"].get("op")
            nm = e.get("name", "")
            c = clip(e)
            if c is None:
                continue
            if r == 0 and op in ("draft_propose", "draft_prefetch", "draft_commit"):
                compute.append(c)
            elif r > 0 and op in ("joint_verify", "pipeline_stage"):
                compute.append(c)
            elif r > 0 and ((has_tp_reduce and op == "tp_reduce") or (not has_tp_reduce and nm == "net_send" and e["args"].get("dedicated"))):
                allreduce.append(c)
            elif op == "gpu_warm_wait":
                warm.append(c)
            elif nm in ("net_send", "net_recv") and e["args"].get("msg_type") == "PP_ACTIVATION" and {r, e["args"].get("peer")} in ({2, 3}, {4, 5}):
                relay.append(c)
        per_rank[r] = {"compute": compute, "allreduce": allreduce, "relay": relay, "warm": warm}
    return {"dur_ms": dur_ms, "ranks": per_rank}


def make_fig5(g11_trace: dict[str, Any]) -> None:
    mt_k4 = next(p for p in g11_trace["pairs"] if p["mode"] == "k4")
    r2 = next(r for r in mt_k4["matched_rounds"] if r["step"] == 1001)
    r1 = next(r for r in mt_k4["matched_rounds"] if r["step"] == 1000)

    slow = extract_window_spans(
        TRACES_V12 / "gate11_fig5_matched_k4_off.perfetto.json.gz",
        r2["off"]["begin_us"],
        r2["off"]["end_us"],
    )
    fast = extract_window_spans(
        TRACES_V12 / "gate11_fig5_matched_k4_warm.perfetto.json.gz",
        r2["warm"]["begin_us"],
        r2["warm"]["end_us"],
    )

    off_tps = mt_k4["trials"][0]["metrics"]["decode_tps"]
    warm_tps = mt_k4["trials"][1]["metrics"]["decode_tps"]
    full_ratio = mt_k4["decode_rate_ratio"]
    r1_ratio = r1["compression"]
    r2_ratio = r2["compression"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.0, 3.20), sharex=True)
    fig.subplots_adjust(hspace=0.36)

    rank_labels = [
        "r0 mini01 (Draft)",
        "r1 mini02 (S1-L)",
        "r2 mini03 (S1-R)",
        "r3 mini04 (S2-L)",
        "r4 mini05 (S2-R)",
        "r5 mini06 (S3-L)",
        "r6 mini07 (S3-R)",
    ]

    def draw_panel(ax: plt.Axes, data: dict[str, Any], title: str) -> None:
        dur = data["dur_ms"]
        for r in range(7):
            y = 6 - r
            ax.broken_barh([(0.0, dur)], (y - 0.34, 0.68), facecolors="#F1F5F9", edgecolors="#CBD5E1", linewidth=0.45, zorder=1)
            rk = data["ranks"][r]
            if rk["warm"]:
                ax.broken_barh(rk["warm"], (y - 0.34, 0.68), facecolors="#FDE68A", edgecolors=C_AMBER, linewidth=0.4, zorder=2)
            if rk["compute"]:
                col = C_PURPLE if r == 0 else C_BLUE
                ax.broken_barh(rk["compute"], (y - 0.34, 0.68), facecolors=col, edgecolors=C_SLATE, linewidth=0.45, zorder=3)
            if rk["allreduce"]:
                ax.broken_barh(rk["allreduce"], (y - 0.34, 0.68), facecolors=C_VERM, edgecolors="none", alpha=0.92, zorder=4)
            if rk["relay"]:
                rel_vis = [(s, max(d, 4.5)) for s, d in rk["relay"]]
                ax.broken_barh(rel_vis, (y - 0.34, 0.68), facecolors=C_TEAL, edgecolors="none", zorder=5)

        ax.axvline(dur, color=C_SLATE, linestyle="--", linewidth=0.9, zorder=6)
        ax.set_yticks(range(7))
        ax.set_yticklabels(rank_labels[::-1], fontsize=6.5)
        ax.set_ylim(-0.6, 6.6)
        ax.set_title(title, pad=4, loc="left", fontsize=7.55)
        ax.grid(axis="x", linestyle=":", zorder=0)

    draw_panel(
        ax1,
        slow,
        f"(a) Without Keep-Warm (Matched K=4, {off_tps:.2f} tok/s trial) — Steady-State Round #2 = {slow['dur_ms']:,.1f} ms",
    )
    ax1.text(
        slow["dur_ms"] - 18,
        5.8,
        "~1,000 ms idle bubble/rank\n→ triggers Stage-2 DVFS (378–515 ms/stage)",
        ha="right",
        va="top",
        fontsize=6.1,
        fontweight="bold",
        color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.7),
    )

    draw_panel(
        ax2,
        fast,
        f"(b) With Decode-Only Keep-Warm (Matched K=4, {warm_tps:.2f} tok/s trial; {full_ratio:.2f}× full-request) — Round #2 = {fast['dur_ms']:.1f} ms",
    )
    ax2.annotate(
        f"{r2_ratio:.2f}× shorter steady-state round\n({fast['dur_ms']:.1f} ms vs {slow['dur_ms']:,.1f} ms; identical K=4, 64/64 parity)\nStages held at 70–87 ms via decode-only keep-warm\n(Round #1 arming transition: {r1_ratio:.2f}×; full-request: {full_ratio:.2f}×)",
        xy=(fast["dur_ms"] + 6, 3.0),
        xytext=(480, 3.1),
        ha="left",
        va="center",
        fontsize=6.15,
        fontweight="bold",
        color="#065F46",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#ECFDF5", edgecolor="#6EE7B7", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#065F46", lw=1.2),
    )

    ax2.set_xlim(0, 1480)
    ax2.set_xlabel("Aligned Wall-Clock Time Within Strictly Matched K=4 Verification Round (ms, Decode Round #2)", fontsize=7.4)

    leg_handles = [
        mpatches.Patch(facecolor=C_PURPLE, edgecolor=C_SLATE, lw=0.5, label="Draft Propose/Prefetch (r0)"),
        mpatches.Patch(facecolor=C_BLUE, edgecolor=C_SLATE, lw=0.5, label="Target Stage Compute"),
        mpatches.Patch(facecolor=C_VERM, edgecolor="none", label="TP=2 AllReduce / Wire"),
        mpatches.Patch(facecolor=C_TEAL, edgecolor="none", label="Inter-Stage Relay"),
        mpatches.Patch(facecolor="#FDE68A", edgecolor=C_AMBER, lw=0.5, label="GPU Keep-Warm Wait"),
        mpatches.Patch(facecolor="#F1F5F9", edgecolor="#CBD5E1", lw=0.5, label="Idle Bubble / Wait"),
    ]
    fig.legend(
        handles=leg_handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 1.03),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=6.4,
        columnspacing=1.0,
        handlelength=1.2,
    )

    save_fig(fig, "fig5_perfetto_timeline")


# ==============================================================================
# Figure 6: Pub40-128 Public Benchmarks (mean±sd) & 10-Trial Energy-Latency Pareto
# ==============================================================================
def make_fig6(g11_pub40: dict[str, Any], g11_h10: dict[str, Any], g9_en: dict[str, Any]) -> None:
    pub = {(r["model"], r["mode"], r["dataset"]): r for r in g11_pub40["per_dataset_and_mode"]}
    h10 = {(c["model"], c["mode"], c["keepwarm"]): c["metrics"] for c in g11_h10["configurations"]}
    en9 = {(r["mode"], r["phase"]): r for r in g9_en["summary"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.66), gridspec_kw={"width_ratios": [1.30, 1.0]})
    fig.subplots_adjust(wspace=0.27)

    # --- Panel (a): Pub40-128 Decode Throughput (10 prompts/dataset, mean ± across-prompt sd) ---
    datasets = ["HumanEval", "GSM8K", "MT-Bench", "CNN/DailyMail", "all"]
    ds_labels = ["Human\nEval", "GSM8K", "MT-\nBench", "CNN/\nDM", "All 40\n(Mean)"]
    x = np.arange(len(datasets))
    w = 0.135

    def series(model: str, mode: str) -> tuple[list[float], list[float]]:
        means = [pub[(model, mode, d)]["metrics"]["decode_tps"]["mean"] for d in datasets]
        sds = [pub[(model, mode, d)]["metrics"]["decode_tps"]["sample_sd"] for d in datasets]
        return means, sds

    q8_pp_m, q8_pp_s = series("q8", "pp")
    q8_tp_m, q8_tp_s = series("q8", "tp")
    q8_k5_m, q8_k5_s = series("q8", "k5")
    moe_pp_m, moe_pp_s = series("moe", "pp")
    moe_k3_m, moe_k3_s = series("moe", "k3")
    moe_ad_m, moe_ad_s = series("moe", "adaptive")

    ax1.axvline(3.5, color="#9CA3AF", linestyle="--", linewidth=0.8, zorder=2)

    eb_kw = dict(ecolor=C_SLATE, elinewidth=0.60, capsize=1.35)
    ax1.bar(x - 2.5 * w, q8_pp_m, yerr=q8_pp_s, error_kw=eb_kw, width=w, color=C_SKY, edgecolor=C_SLATE, lw=0.45, label="q8 PP=7", zorder=3)
    ax1.bar(x - 1.5 * w, q8_tp_m, yerr=q8_tp_s, error_kw=eb_kw, width=w, color=C_BLUE, edgecolor=C_SLATE, lw=0.45, label="q8 TP×PP", zorder=3)
    ax1.bar(x - 0.5 * w, q8_k5_m, yerr=q8_k5_s, error_kw=eb_kw, width=w, color=C_TEAL, edgecolor=C_SLATE, lw=0.45, label="q8 1+TP K=5", zorder=3)
    ax1.bar(x + 0.5 * w, moe_pp_m, yerr=moe_pp_s, error_kw=eb_kw, width=w, color="#D1D5DB", edgecolor=C_SLATE, lw=0.45, hatch="///", label="35B PP=7", zorder=3)
    ax1.bar(x + 1.5 * w, moe_k3_m, yerr=moe_k3_s, error_kw=eb_kw, width=w, color=C_AMBER, edgecolor=C_SLATE, lw=0.45, label="35B 1+6 K=3", zorder=3)
    ax1.bar(x + 2.5 * w, moe_ad_m, yerr=moe_ad_s, error_kw=eb_kw, width=w, color=C_VERM, edgecolor=C_SLATE, lw=0.45, label="35B 1+6 Adap", zorder=3)

    ax1.set_xlim(-0.56, 4.58)
    ax1.set_ylim(0, 42.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(ds_labels, fontsize=6.0)
    ax1.set_ylabel("Decode Throughput (tok/s)", fontsize=7.4)
    ax1.set_title("(a) Pub40-128 Suite (mean±sd across prompts)", pad=5, loc="left", fontsize=7.3)
    ax1.grid(axis="y", linestyle="--", zorder=0)

    # Value labels above q8 K=5 and 35B Adap with subtle white halos
    for i in range(len(datasets)):
        qm, qs = q8_k5_m[i], q8_k5_s[i]
        if i == 4:
            q_lbl = f"{qm:.1f}\n({pub[('q8','k5','all')]['speedup_vs_model_pp7']:.2f}×)"
            qx, qy = x[i] - 0.16, qm + qs + 0.85
        elif i == 2:
            # MT-Bench: nudge slightly left of gray 35B PP=7 bar for crisp clearance
            q_lbl = f"{qm:.1f}"
            qx, qy = x[i] - 1.15 * w, qm + qs + 0.75
        else:
            q_lbl = f"{qm:.1f}"
            qx, qy = x[i] - 0.55 * w, qm + qs + 0.65
        ax1.text(
            qx,
            qy,
            q_lbl,
            ha="center",
            va="bottom",
            fontsize=4.45,
            fontweight="bold",
            color="#065F46",
            linespacing=0.95,
            zorder=6,
            bbox=dict(boxstyle="round,pad=0.09", facecolor="white", edgecolor="none", alpha=0.88),
        )

        mm, ms = moe_ad_m[i], moe_ad_s[i]
        if i == 4:
            m_lbl = f"{mm:.1f}\n({pub[('moe','adaptive','all')]['speedup_vs_model_pp7']:.2f}×)"
        else:
            m_lbl = f"{mm:.1f}"
        ax1.text(
            x[i] + 2.4 * w,
            mm + ms + 0.65,
            m_lbl,
            ha="center",
            va="bottom",
            fontsize=4.55,
            fontweight="bold",
            color="#991B1B",
            linespacing=0.95,
            zorder=6,
            bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.85),
        )

    ax1.legend(
        loc="upper right",
        ncol=2,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="#CBD5E1",
        fontsize=4.75,
        handlelength=0.95,
        columnspacing=0.45,
        handletextpad=0.26,
    )

    # --- Panel (b): 10-Trial Throughput vs. GPU-Only Power / Energy Pareto ---
    xs_iso = np.linspace(0.5, 11.4, 200)
    for j_val, lx, ly, ha_l in [
        (1.0, 10.7, 11.6, "right"),
        (5.0, 11.0, 56.2, "right"),
        (10.0, 2.75, 29.0, "left"),
    ]:
        ys_iso = j_val * xs_iso
        mask = ys_iso <= 65
        ax2.plot(xs_iso[mask], ys_iso[mask], ":", color="#9CA3AF", lw=0.8, zorder=1)
        ax2.text(lx, ly, f"{j_val:.0f} J/tok", fontsize=5.2, color=C_GRAY, ha=ha_l, va="bottom")

    # Build unified points: 10-trial means±sd for off & decode_only (plus 2-trial all for completeness)
    def pt_info(mode: str, ph: str) -> dict[str, float]:
        if ("q8", mode, ph) in h10:
            m = h10[("q8", mode, ph)]
            return {
                "tps": m["decode_tps"]["mean"],
                "tps_sd": m["decode_tps"]["sample_sd"],
                "w": m["cluster_gpu_w"]["mean"],
                "w_sd": m["cluster_gpu_w"]["sample_sd"],
                "j": m["cluster_gpu_j_per_token"]["mean"],
            }
        r = en9[(mode, ph)]
        return {"tps": r["decode_tps"], "tps_sd": 0.0, "w": r["cluster_gpu_w"], "w_sd": 0.0, "j": r["decode_j_per_tok"]}

    mode_styles = {
        "tp": ("o", C_BLUE, "TP×PP"),
        "k4": ("s", C_TEAL, "1+TP K=4"),
        "k5": ("^", C_VERM, "1+TP K=5"),
    }

    for mode, (mk, col, _) in mode_styles.items():
        pts = [(ph, pt_info(mode, ph)) for ph in ("off", "all", "decode_only")]
        ax2.plot([p["tps"] for _, p in pts], [p["w"] for _, p in pts], "-", color=col, lw=0.85, alpha=0.45, zorder=2)
        for ph, p in pts:
            if p["tps_sd"] > 0.05:
                ax2.errorbar(p["tps"], p["w"], xerr=p["tps_sd"], yerr=p["w_sd"], fmt="none", ecolor=col, elinewidth=0.9, capsize=2.0, zorder=3)
            if ph == "off":
                ax2.scatter(p["tps"], p["w"], marker=mk, s=40, facecolor="white", edgecolor=col, linewidth=1.35, zorder=4)
            elif ph == "all":
                ax2.scatter(p["tps"], p["w"], marker=mk, s=44, facecolor="#D1D5DB", edgecolor=col, linewidth=1.45, hatch="////", zorder=4)
            else:
                ax2.scatter(p["tps"], p["w"], marker=mk, s=56, facecolor=col, edgecolor=C_SLATE, linewidth=0.9, zorder=5)

    p_tp_off = pt_info("tp", "off")
    p_tp_dec = pt_info("tp", "decode_only")
    p_k4_off = pt_info("k4", "off")
    p_k4_dec = pt_info("k4", "decode_only")
    p_k5_dec = pt_info("k5", "decode_only")
    save_pct = (1.0 - p_k4_dec["j"] / p_tp_dec["j"]) * 100.0

    ax2.plot([p_k4_off["tps"], p_k4_dec["tps"]], [p_k4_off["w"], p_k4_dec["w"]], "--", color="#065F46", lw=1.1, alpha=0.8, zorder=3)

    ax2.annotate(
        f"K=5 dec_only (10t)\n{p_k5_dec['tps']:.2f} tok/s · {p_k5_dec['j']:.2f} J/tok",
        xy=(p_k5_dec["tps"] - 0.10, p_k5_dec["w"] + 1.0),
        xytext=(5.15, 62.2),
        ha="center",
        va="center",
        fontsize=4.95,
        fontweight="bold",
        color=C_VERM,
        linespacing=1.05,
        bbox=dict(boxstyle="round,pad=0.15", facecolor="#FFF7ED", edgecolor=C_VERM, lw=0.6),
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.85, connectionstyle="arc3,rad=-0.10"),
    )
    ax2.annotate(
        f"TP dec_only\n{p_tp_dec['j']:.2f} J/tok",
        xy=(p_tp_dec["tps"], p_tp_dec["w"]),
        xytext=(2.30, 44.8),
        ha="center",
        va="center",
        fontsize=5.15,
        fontweight="bold",
        color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.85),
    )
    ax2.annotate(
        f"K=4 dec_only (10t)\n{p_k4_dec['tps']:.2f} tok/s · {p_k4_dec['j']:.2f} J/tok\n(-{save_pct:.1f}% vs TP dec)",
        xy=(p_k4_dec["tps"], p_k4_dec["w"] - 1.6),
        xytext=(8.65, 31.0),
        ha="center",
        va="center",
        fontsize=4.95,
        fontweight="bold",
        color="#065F46",
        linespacing=1.05,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#ECFDF5", edgecolor=C_TEAL, lw=0.7),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.95),
    )
    ax2.annotate(
        f"off (10t): TP {p_tp_off['tps']:.2f}, K=4 {p_k4_off['tps']:.2f}±{p_k4_off['tps_sd']:.2f}\n{p_k4_off['j']:.2f}–{p_tp_off['j']:.2f} J/tok (DVFS bimodal)",
        xy=(p_k4_off["tps"] + 0.12, p_k4_off["w"] + 0.35),
        xytext=(5.95, 14.5),
        ha="center",
        va="center",
        fontsize=4.7,
        color=C_SLATE,
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#CBD5E1", lw=0.5),
        arrowprops=dict(arrowstyle="->", color=C_GRAY, lw=0.8),
    )

    ax2.set_xlim(0.8, 11.4)
    ax2.set_ylim(-2.5, 69.5)
    ax2.set_xlabel("Decode Throughput (tok/s, q8 orig-64, 10t)", fontsize=7.2)
    ax2.set_ylabel("7-Node GPU-Only Power (W)", fontsize=7.2)
    ax2.set_title("(b) Throughput vs. GPU-Only Power & Energy", pad=5, loc="left", fontsize=7.15)
    ax2.grid(True, linestyle="--", zorder=0)

    leg_b = [
        mpl.lines.Line2D([], [], color=C_BLUE, marker="o", ms=4.5, lw=0, label="TP"),
        mpl.lines.Line2D([], [], color=C_TEAL, marker="s", ms=4.5, lw=0, label="K=4"),
        mpl.lines.Line2D([], [], color=C_VERM, marker="^", ms=4.5, lw=0, label="K=5"),
        mpatches.Patch(facecolor="white", edgecolor=C_SLATE, lw=1.1, label="off"),
        mpatches.Patch(facecolor="#D1D5DB", edgecolor=C_SLATE, lw=1.1, hatch="////", label="all"),
        mpatches.Patch(facecolor=C_SLATE, edgecolor=C_SLATE, lw=0.9, label="dec"),
    ]
    ax2.legend(
        handles=leg_b,
        loc="lower right",
        ncol=2,
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        edgecolor="#CBD5E1",
        fontsize=5.2,
        handletextpad=0.3,
        columnspacing=0.6,
        handlelength=1.1,
    )

    save_fig(fig, "fig6_generalization_and_pareto")


def main() -> None:
    set_pub_style()
    print("Loading frozen data from bundle_raw/, bundle_v1_1/, and bundle_v1_2/...")
    g3_links = load_json(DATA / "gate3" / "links-warm.json")
    g6 = load_json(DATA / "GATE6_MEASUREMENTS.json")
    g7b = load_json(DATA / "GATE7B_MEASUREMENTS.json")
    g8a = load_json(DATA / "GATE8A_TB4_MEASUREMENTS.json")
    g8b = load_json(DATA / "GATE8B_MEASUREMENTS.json.gz")
    g8c = load_json(DATA / "GATE8C_MEASUREMENTS.json.gz")
    g9_dvfs = load_json(DATA / "gate9_dvfs_sweep.json")
    g9_en = load_json(DATA / "gate9_energy.json")
    g9_moe = load_json(DATA / "gate9_multiprompt_moe_histograms.json")
    g9_ext = load_json(DATA / "gate9_external_baseline.json")

    g11_h10 = load_json(DATA_V12 / "gate11_headline_10trials.json")
    g11_stock = load_json(DATA_V12 / "gate11_stock_5trials_relay.json")
    g11_trace = load_json(DATA_V12 / "gate11_matched_trace_summary.json")
    g11_pub40 = load_json(DATA_V12 / "gate11_public40_results.json")
    g11_moe40 = load_json(DATA_V12 / "gate11_public40_moe_histograms.json")
    g11_dvfs = load_json(DATA_V12 / "gate11_dvfs_freq_sweep.json")

    print("Generating 6 polished publication figures (v1.2 upgraded)...")
    make_fig1(g8a, g3_links)
    make_fig2(g8a, g3_links, g9_dvfs, g9_moe, g11_moe40, g11_dvfs)
    make_fig3(g8b, g8c)
    make_fig4(g6, g7b, g9_ext, g11_h10, g11_stock, g11_pub40)
    make_fig5(g11_trace)
    make_fig6(g11_pub40, g11_h10, g9_en)
    print("Done.")


def _cli() -> None:
    global BUNDLE_ROOT, BUNDLE, BUNDLE_V11, BUNDLE_V12, DATA, DATA_V11, DATA_V12, TRACES, TRACES_V12, FIG_DIR
    parser = argparse.ArgumentParser(description="Generate all 6 publication figures from verified MiniMesh artifacts.")
    parser.add_argument("--bundle-root", type=pathlib.Path, default=BUNDLE_ROOT, help="Directory containing bundle_raw/, bundle_v1_1/, bundle_v1_2/.")
    parser.add_argument("--out-dir", type=pathlib.Path, default=FIG_DIR, help="Output directory for PDF/PNG figures.")
    args = parser.parse_args()
    BUNDLE_ROOT = args.bundle_root.resolve()
    BUNDLE = BUNDLE_ROOT / "bundle_raw"
    BUNDLE_V11 = BUNDLE_ROOT / "bundle_v1_1"
    BUNDLE_V12 = BUNDLE_ROOT / "bundle_v1_2"
    DATA = BUNDLE / "data"
    DATA_V11 = BUNDLE_V11 / "docs"
    DATA_V12 = BUNDLE_V12 / "docs"
    TRACES = BUNDLE / "traces_selected"
    TRACES_V12 = BUNDLE_V12 / "traces_matched"
    FIG_DIR = args.out_dir.resolve()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    main()


if __name__ == "__main__":
    _cli()
