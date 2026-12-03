#!/usr/bin/env python3
"""Programmatically extract all MiniMesh benchmark metrics from bundle_raw/ into LaTeX macros.

ZERO HALLUCINATION RULE:
Every quantitative figure reported in the paper is derived directly from the
SHA-256-verified frozen JSON/JSON.GZ files and Perfetto traces in bundle_raw/.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import pathlib
import statistics
import sys
from typing import Any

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
OUT_DIR = pathlib.Path(os.environ.get("MINIMESH_OUT_DIR", str(ROOT / "paper"))).resolve()
OUT_TEX = OUT_DIR / "generated_metrics.tex"
OUT_JSON = OUT_DIR / "generated_metrics.json"


def load_json(path: pathlib.Path) -> Any:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(path.read_text(encoding="utf-8"))


def verify_manifest() -> tuple[int, int]:
    total = 0
    ok = 0
    for bdir, mname in [
        (BUNDLE, "MANIFEST.json"),
        (BUNDLE_V11, "MANIFEST_v1.1.json"),
        (BUNDLE_V12, "MANIFEST_v1.2.json"),
    ]:
        manifest = load_json(bdir / mname)
        files = manifest["files"]
        total += len(files)
        for rel, meta in files.items():
            expected = meta["sha256"] if isinstance(meta, dict) else meta
            p = bdir / rel
            if not p.exists():
                raise FileNotFoundError(f"Missing manifest file ({mname}): {p}")
            actual = hashlib.sha256(p.read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError(f"SHA-256 mismatch for {mname} {rel}: {actual} != {expected}")
            ok += 1
    return ok, total


def analyze_trace_step(path: pathlib.Path, step: int = 1010) -> dict[str, Any]:
    """Use bundle_raw/scripts/analyze_gate8d.py logic to extract exact step metrics."""
    sys.path.insert(0, str(BUNDLE / "scripts"))
    import analyze_gate8d  # type: ignore

    records = analyze_gate8d.analyze(path)
    matched = [r for r in records if r["step"] == step]
    if not matched:
        raise ValueError(f"Step {step} not found in {path}")
    return matched[0]


def fmt_int(x: float | int) -> str:
    return f"{int(round(x))}"


def fmt_comma_int(x: float | int) -> str:
    return f"{int(round(x)):,}"


def fmt_1(x: float) -> str:
    return f"{x:.1f}"


def fmt_2(x: float) -> str:
    return f"{x:.2f}"


def fmt_3(x: float) -> str:
    return f"{x:.3f}"


def main() -> None:
    verified_ok, verified_total = verify_manifest()

    manifest = load_json(BUNDLE / "MANIFEST.json")
    manifest_v11 = load_json(BUNDLE_V11 / "MANIFEST_v1.1.json")
    manifest_v12 = load_json(BUNDLE_V12 / "MANIFEST_v1.2.json")
    env = load_json(DATA / "gate9_environment.json")
    reg = load_json(DATA / "gate9_regression.json")
    prompts = load_json(DATA / "paper_prompts.json")

    g10_pub = load_json(DATA_V11 / "gate10_public16_results.json")
    g10_moe = load_json(DATA_V11 / "gate10_public16_moe_histograms.json")
    g10_lc = load_json(DATA_V11 / "gate10_long_context.json")
    g10_draft = load_json(DATA_V11 / "gate10_draft_pareto.json")

    g11_h10 = load_json(DATA_V12 / "gate11_headline_10trials.json")
    g11_stock = load_json(DATA_V12 / "gate11_stock_5trials_relay.json")
    g11_trace = load_json(DATA_V12 / "gate11_matched_trace_summary.json")
    g11_pub40 = load_json(DATA_V12 / "gate11_public40_results.json")
    g11_moe40 = load_json(DATA_V12 / "gate11_public40_moe_histograms.json")
    g11_ctq = load_json(DATA_V12 / "gate11_cross_topology_quality.json")
    g11_lc80 = load_json(DATA_V12 / "gate11_long_context_multitrial.json")
    g11_dvfs = load_json(DATA_V12 / "gate11_dvfs_freq_sweep.json")

    g3_links = load_json(DATA / "gate3" / "links-warm.json")
    g3_q4 = load_json(DATA / "gate3" / "physical.json")
    g3_q8 = load_json(DATA / "gate3" / "physical-q8.json")
    g4_q4 = load_json(DATA / "gate4" / "q4-final" / "overlap_bf16.json")
    g4_q4_blk = load_json(DATA / "gate4" / "q4-final" / "blocking.json")
    g4_q8 = load_json(DATA / "gate4" / "q8-final" / "overlap_bf16.json")
    g4_q8_blk = load_json(DATA / "gate4" / "q8-final" / "blocking.json")
    g5 = load_json(DATA / "GATE5_MEASUREMENTS.json")
    g6 = load_json(DATA / "GATE6_MEASUREMENTS.json")
    g7b = load_json(DATA / "GATE7B_MEASUREMENTS.json")
    g8a = load_json(DATA / "GATE8A_TB4_MEASUREMENTS.json")
    g8b = load_json(DATA / "GATE8B_MEASUREMENTS.json.gz")
    g8c = load_json(DATA / "GATE8C_MEASUREMENTS.json.gz")
    g8d = load_json(DATA / "GATE8D_MEASUREMENTS.json.gz")
    g9_en = load_json(DATA / "gate9_energy.json")
    g9_dvfs = load_json(DATA / "gate9_dvfs_sweep.json")
    g9_mp = load_json(DATA / "gate9_multiprompt_results.json")
    g9_moe = load_json(DATA / "gate9_multiprompt_moe_histograms.json")
    g9_ext = load_json(DATA / "gate9_external_baseline.json")

    macros: dict[str, str] = {}
    raw: dict[str, Any] = {}

    def put(name: str, val_str: str, raw_val: Any = None) -> None:
        if not name.isalpha():
            raise ValueError(f"Invalid LaTeX macro name (must be letters only): {name}")
        macros[name] = val_str
        raw[name] = val_str if raw_val is None else raw_val

    # ------------------------------------------------------------------
    # 1. Cluster, Software & Artifact Metadata
    # ------------------------------------------------------------------
    nodes = env["nodes"]
    put("ClusterNodes", fmt_int(len(nodes)), len(nodes))
    put("NodeRamGiB", fmt_int(nodes[0]["ram_bytes"] / (1024**3)), nodes[0]["ram_bytes"] / (1024**3))
    put("ClusterRamGiB", fmt_int(sum(n["ram_bytes"] for n in nodes) / (1024**3)))
    put("WiredLimitMiB", fmt_comma_int(nodes[0]["wired_limit_mb"]), nodes[0]["wired_limit_mb"])
    put("OsVersion", str(nodes[0]["os"]))
    put("PythonVersion", str(nodes[0]["python"]))
    put("MlxVersion", str(nodes[0]["mlx"]))
    put("MlxLmVersion", str(nodes[0]["mlx_lm"]))
    put("PytestPassed", fmt_int(reg["passed"]), reg["passed"])
    put("PytestFailed", fmt_int(reg["failed"]), reg["failed"])
    put("PytestSkipped", fmt_int(reg["skipped"]), reg["skipped"])
    put("ManifestFilesVerified", fmt_int(verified_ok), verified_ok)
    put("GitTag", str(manifest_v12["tag"]))
    put("GitCommitShort", str(manifest_v12["commit"])[:7])

    orig_len = len(g7b["prompt_ids"])
    put("PromptOrigTokens", fmt_int(orig_len), orig_len)
    for dom, key in [("Code", "code"), ("Math", "math"), ("Prose", "prose")]:
        dlen = len(prompts[key]["input_ids"])
        put(f"Prompt{dom}Tokens", fmt_int(dlen), dlen)

    # ------------------------------------------------------------------
    # 2. Fabric & Dual-Speed TB4 Cliff (Gate 3 & Gate 8A)
    # ------------------------------------------------------------------
    gige_rtts = [p["rtt_ms"] for p in g3_links]
    gige_64 = [r["wire_mbps"] for p in g3_links for r in p["rows"] if r["size_kib"] == 64 and r["mode"] == "BF16"]
    gige_512 = [r["wire_mbps"] for p in g3_links for r in p["rows"] if r["size_kib"] == 512 and r["mode"] == "BF16"]
    gige_512_med = statistics.median(gige_512)
    put("GigECtrlRttMin", fmt_3(min(gige_rtts)), min(gige_rtts))
    put("GigECtrlRttMax", fmt_3(max(gige_rtts)), max(gige_rtts))
    put("GigECtrlRttMed", fmt_2(statistics.median(gige_rtts)), statistics.median(gige_rtts))
    put("GigECtrlRttMedThree", fmt_3(statistics.median(gige_rtts)), statistics.median(gige_rtts))
    put("GigEBwSixFourMbps", fmt_int(statistics.median(gige_64)), statistics.median(gige_64))
    put("GigEBwFiveTwelveMbps", fmt_int(gige_512_med), gige_512_med)
    put("GigEBwFiveTwelveMin", fmt_int(min(gige_512)), min(gige_512))
    put("GigEBwFiveTwelveMax", fmt_int(max(gige_512)), max(gige_512))

    # Multi-hop default-buffer stall probes (28 directions, 2.5 s)
    b1500 = [x["bytes"] for x in g8a["mtu_1500"]["routed_1mib_burst_2p5s"]]
    b9000 = [x["bytes"] for x in g8a["mtu_9000"]["native_routed_1mib_burst_2p5s"]]
    put("TbStallDirs", fmt_int(len(b9000)), len(b9000))
    put("TbStallMtuFifteenMinKiB", fmt_1(min(b1500) / 1024.0), min(b1500) / 1024.0)
    put("TbStallMtuFifteenMaxKiB", fmt_1(max(b1500) / 1024.0), max(b1500) / 1024.0)
    put("TbStallMtuNineKMinKiB", fmt_1(min(b9000) / 1024.0), min(b9000) / 1024.0)
    put("TbStallMtuNineKMaxKiB", fmt_1(max(b9000) / 1024.0), max(b9000) / 1024.0)

    def tb_stats(mtu_key: str, group: str, hops: int) -> dict[str, float]:
        pairs = [p for p in g8a[mtu_key][group]["pairs"] if p["hops"] == hops]
        ctrl = statistics.median(p["control_rtt_ms"] for p in pairs)
        rtt64 = statistics.median(
            pr["median_ms"] for p in pairs for pr in p["payload_rtt"] if pr["size_kib"] == 64 and pr["mode"] == "BF16"
        )
        rtt8 = statistics.median(
            pr["median_ms"] for p in pairs for pr in p["payload_rtt"] if pr["size_kib"] == 8 and pr["mode"] == "BF16"
        )
        bws = {}
        for sz in (8, 64, 512, 4096):
            vals = [r["wire_mbps"] for p in pairs for r in p["rows"] if r["size_kib"] == sz and r["mode"] == "BF16"]
            bws[sz] = statistics.median(vals)
        return {"ctrl": ctrl, "rtt8": rtt8, "rtt64": rtt64, **bws}

    tb1 = tb_stats("mtu_9000", "native_direct", 1)
    tb2 = tb_stats("mtu_9000", "one_mss_routed", 2)
    tb3 = tb_stats("mtu_9000", "one_mss_routed", 3)
    tb2_1500 = tb_stats("mtu_1500", "one_mss_routed", 2)
    tb3_1500 = tb_stats("mtu_1500", "one_mss_routed", 3)

    put("TbOneHopBwFourMGbps", fmt_2(tb1[4096] / 1000.0), tb1[4096] / 1000.0)
    put("TbOneHopBwFourMMbps", fmt_comma_int(tb1[4096]), tb1[4096])
    put("TbOneHopBwFiveTwelveGbps", fmt_2(tb1[512] / 1000.0), tb1[512] / 1000.0)
    put("TbOneHopBwFiveTwelveMbps", fmt_comma_int(tb1[512]), tb1[512])
    put("TbOneHopBwSixFourMbps", fmt_comma_int(tb1[64]), tb1[64])
    put("TbOneHopBwEightKMbps", fmt_int(tb1[8]), tb1[8])
    put("TbOneHopCtrlRttMs", fmt_3(tb1["ctrl"]), tb1["ctrl"])
    put("TbOneHopRttSixFourMs", fmt_3(tb1["rtt64"]), tb1["rtt64"])

    put("TbTwoHopBwFourMMbps", fmt_int(tb2[4096]), tb2[4096])
    put("TbTwoHopBwFiveTwelveMbps", fmt_int(tb2[512]), tb2[512])
    put("TbTwoHopRttSixFourMs", fmt_2(tb2["rtt64"]), tb2["rtt64"])
    put("TbTwoHopCtrlRttMs", fmt_3(tb2["ctrl"]), tb2["ctrl"])
    put("TbTwoHopMtuFifteenBwFourMMbps", fmt_int(tb2_1500[4096]), tb2_1500[4096])
    put("TbTwoHopJumboGain", fmt_2(tb2[4096] / tb2_1500[4096]), tb2[4096] / tb2_1500[4096])

    put("TbThreeHopBwFourMMbps", fmt_int(tb3[4096]), tb3[4096])
    put("TbThreeHopBwFiveTwelveMbps", fmt_int(tb3[512]), tb3[512])
    put("TbThreeHopRttSixFourMs", fmt_2(tb3["rtt64"]), tb3["rtt64"])
    put("TbThreeHopCtrlRttMs", fmt_3(tb3["ctrl"]), tb3["ctrl"])
    put("TbThreeHopMtuFifteenBwFourMMbps", fmt_int(tb3_1500[4096]), tb3_1500[4096])
    put("TbThreeHopJumboGain", fmt_2(tb3[4096] / tb3_1500[4096]), tb3[4096] / tb3_1500[4096])

    put("TbCliffTwoHopRatio", fmt_1(tb1[4096] / tb2[4096]), tb1[4096] / tb2[4096])
    put("TbCliffThreeHopRatio", fmt_1(tb1[4096] / tb3[4096]), tb1[4096] / tb3[4096])
    put("TbVsGigERatio", fmt_1(tb1[4096] / gige_512_med), tb1[4096] / gige_512_med)

    # ------------------------------------------------------------------
    # 3. M4 Two-Stage DVFS Collapse (Gate 9B) & Cable #2 TP=2 Microbench (Gate 8C)
    # ------------------------------------------------------------------
    def dvfs_cond(sweep: str, node: str, rows: int, active: bool, gap_ms: int) -> dict[str, Any]:
        for c in g9_dvfs["conditions"]:
            if (
                c["sweep"] == sweep
                and c["node"] == node
                and c["rows"] == rows
                and c["active"] == active
                and c["gap_ms"] == gap_ms
            ):
                return c
        raise KeyError(f"DVFS condition not found: {(sweep, node, rows, active, gap_ms)}")

    t1_0_off = dvfs_cond("grid", "mini02", 1, False, 0)
    t1_0_on = dvfs_cond("grid", "mini02", 1, True, 0)
    t1_100_off = dvfs_cond("grid", "mini02", 1, False, 100)
    t1_300_off = dvfs_cond("grid", "mini02", 1, False, 300)
    t1_500_off = dvfs_cond("grid", "mini02", 1, False, 500)
    t1_850_off = dvfs_cond("grid", "mini02", 1, False, 850)
    t1_850_on = dvfs_cond("grid", "mini02", 1, True, 850)

    t5_0_off = dvfs_cond("grid", "mini02", 5, False, 0)
    t5_0_on = dvfs_cond("grid", "mini02", 5, True, 0)
    t5_100_off = dvfs_cond("grid", "mini02", 5, False, 100)
    t5_300_off = dvfs_cond("grid", "mini02", 5, False, 300)
    t5_500_off = dvfs_cond("grid", "mini02", 5, False, 500)
    t5_850_off = dvfs_cond("grid", "mini02", 5, False, 850)
    t5_850_on = dvfs_cond("grid", "mini02", 5, True, 850)

    put("DvfsTOneZeroOffMs", fmt_1(t1_0_off["total_ms"]["median"]), t1_0_off["total_ms"]["median"])
    put("DvfsTOneZeroOnMs", fmt_1(t1_0_on["total_ms"]["median"]), t1_0_on["total_ms"]["median"])
    put("DvfsTOneHundredOffMs", fmt_1(t1_100_off["total_ms"]["median"]), t1_100_off["total_ms"]["median"])
    put("DvfsTOneThreeHundredOffMs", fmt_1(t1_300_off["total_ms"]["median"]), t1_300_off["total_ms"]["median"])
    put("DvfsTOneEightFiftyOffMs", fmt_1(t1_850_off["total_ms"]["median"]), t1_850_off["total_ms"]["median"])
    put("DvfsTOneEightFiftyOnMs", fmt_1(t1_850_on["total_ms"]["median"]), t1_850_on["total_ms"]["median"])

    put("DvfsTFiveZeroOffMs", fmt_1(t5_0_off["total_ms"]["median"]), t5_0_off["total_ms"]["median"])
    put("DvfsTFiveZeroOnMs", fmt_1(t5_0_on["total_ms"]["median"]), t5_0_on["total_ms"]["median"])
    put("DvfsTFiveFiveHundredOffMs", fmt_1(t5_500_off["total_ms"]["median"]), t5_500_off["total_ms"]["median"])
    put("DvfsTFiveEightFiftyOffMs", fmt_1(t5_850_off["total_ms"]["median"]), t5_850_off["total_ms"]["median"])
    put("DvfsTFiveEightFiftyOnMs", fmt_1(t5_850_on["total_ms"]["median"]), t5_850_on["total_ms"]["median"])

    # Ratios matching Gate 9B
    r_t1_s1 = t1_100_off["total_ms"]["median"] / t1_0_off["total_ms"]["median"]
    r_t1_peak = t1_300_off["total_ms"]["median"] / t1_0_off["total_ms"]["median"]
    r_t5_s1 = t5_500_off["total_ms"]["median"] / t5_0_off["total_ms"]["median"]
    r_t5_s2 = t5_850_off["total_ms"]["median"] / t5_0_off["total_ms"]["median"]
    put("DvfsTOneStageOneRatio", fmt_2(r_t1_s1), r_t1_s1)
    put("DvfsTOnePeakRatio", fmt_2(r_t1_peak), r_t1_peak)
    put("DvfsTFiveStageOneRatio", fmt_2(r_t5_s1), r_t5_s1)
    put("DvfsTFiveStageTwoRatio", fmt_2(r_t5_s2), r_t5_s2)

    put("DvfsTOneZeroPowerW", fmt_2(t1_0_off["power"]["mean_w"]), t1_0_off["power"]["mean_w"])
    put("DvfsTFiveZeroPowerW", fmt_2(t5_0_off["power"]["mean_w"]), t5_0_off["power"]["mean_w"])
    t5_50_off = dvfs_cond("grid", "mini02", 5, False, 50)
    put("DvfsTFiveFiftyOffPowerW", fmt_2(t5_50_off["power"]["mean_w"]), t5_50_off["power"]["mean_w"])
    put("DvfsTFiveEightFiftyOffPowerW", fmt_2(t5_850_off["power"]["mean_w"]), t5_850_off["power"]["mean_w"])
    put("DvfsTFiveEightFiftyOnPowerW", fmt_2(t5_850_on["power"]["mean_w"]), t5_850_on["power"]["mean_w"])
    put("DvfsZeroFreqMHz", fmt_int(t1_0_off["power"]["mean_active_mhz"]), t1_0_off["power"]["mean_active_mhz"])

    lat_th = {(x["node"], x["rows"], x["latency_ratio"]): x for x in g9_dvfs["observed_latency_thresholds"]}
    put("DvfsOnsetTOneMs", fmt_int(lat_th[("mini02", 1, 1.2)]["first_ms"]))
    put("DvfsOnsetTFiveMs", fmt_int(lat_th[("mini02", 5, 1.2)]["first_ms"]))
    put("DvfsSevereTFiveMs", fmt_int(lat_th[("mini02", 5, 1.5)]["first_ms"]))
    put("DvfsStageTwoGapMs", "850", 850)

    fp = g8c["final_probe"]["summary"]
    put("PairTOneTotalMs", fmt_2(fp["1"]["total"]), fp["1"]["total"])
    put("PairTOneComputeMs", fmt_2(fp["1"]["compute"]), fp["1"]["compute"])
    put("PairTOneArMs", fmt_2(fp["1"]["reduce"]), fp["1"]["reduce"])
    put("PairTOneArPerCallUs", fmt_1(fp["1"]["per_us"]), fp["1"]["per_us"])
    put("PairTFiveTotalMs", fmt_2(fp["5"]["total"]), fp["5"]["total"])
    put("PairTFiveComputeMs", fmt_2(fp["5"]["compute"]), fp["5"]["compute"])
    put("PairTFiveArMs", fmt_2(fp["5"]["reduce"]), fp["5"]["reduce"])
    put("PairTFiveArPerCallUs", fmt_1(fp["5"]["per_us"]), fp["5"]["per_us"])

    # ------------------------------------------------------------------
    # 4. MoE Routing Skew & Prefill->Decode Phase Shift (Gate 7B & Gate 9C)
    # ------------------------------------------------------------------
    for dom_tag, key in [
        ("Orig", "orig"),
        ("Code", "code"),
        ("Math", "math"),
        ("Prose", "prose"),
        ("Pooled", "pooled"),
    ]:
        m = g9_moe[key]["metrics"]
        put(f"Moe{dom_tag}PrefillGini", fmt_3(m["prefill_gini"]), m["prefill_gini"])
        put(f"Moe{dom_tag}DecodeGini", fmt_3(m["decode_gini"]), m["decode_gini"])
        put(f"Moe{dom_tag}PrefillTopSixteenPct", fmt_1(m["prefill_top16"] * 100.0), m["prefill_top16"] * 100.0)
        put(f"Moe{dom_tag}DecodeTopSixteenPct", fmt_1(m["decode_top16"] * 100.0), m["decode_top16"] * 100.0)
        put(f"Moe{dom_tag}PrefillTopThirtyTwoPct", fmt_1(m["prefill_top32"] * 100.0), m["prefill_top32"] * 100.0)
        put(f"Moe{dom_tag}DecodeTopThirtyTwoPct", fmt_1(m["decode_top32"] * 100.0), m["decode_top32"] * 100.0)
        put(f"Moe{dom_tag}TopSixteenOverlapPct", fmt_1(m["top16_set_overlap"] * 100.0), m["top16_set_overlap"] * 100.0)
        put(
            f"Moe{dom_tag}DecOnPrefTopSixteenPct",
            fmt_1(m["decode_mass_on_prefill_top16"] * 100.0),
            m["decode_mass_on_prefill_top16"] * 100.0,
        )

    # Gate 7B wire traffic & 7-stream EP
    def g7b_group(runs_list: list[dict[str, Any]], mode: str) -> dict[str, float]:
        xs = [r for r in runs_list if r["mode"] == mode]
        ttft_ms = statistics.mean(r["ttft_s"] * 1000.0 for r in xs)
        dec_tps = (63.0 * len(xs)) / sum(r["decode_s"] for r in xs)
        pref_tps = (509.0 * len(xs)) / sum(r["prefill_s"] for r in xs)
        # Decode wire bytes from phase dict
        dec_wire_kib = statistics.mean(r["phase"]["decode"]["bytes"] / 1024.0 / 63.0 for r in xs)
        return {"ttft_ms": ttft_ms, "dec_tps": dec_tps, "pref_tps": pref_tps, "dec_wire_kib": dec_wire_kib}

    g7_block = g7b_group(g7b["runs"], "blocking")
    g7_over = g7b_group(g7b["runs"], "overlap")
    g7_ep_u1 = g7b_group(g7b["single"], "uniform")
    g7_ep_s1 = g7b_group(g7b["single"], "shadow")

    put("MoePpBlockTps", fmt_2(g7_block["dec_tps"]), g7_block["dec_tps"])
    put("MoePpOverlapTps", fmt_2(g7_over["dec_tps"]), g7_over["dec_tps"])
    put("MoePpOverlapTtftMs", fmt_1(g7_over["ttft_ms"]), g7_over["ttft_ms"])
    put("MoePpOverlapPrefillTps", fmt_2(g7_over["pref_tps"]), g7_over["pref_tps"])
    put("MoeEpUniformTps", fmt_2(g7_ep_u1["dec_tps"]), g7_ep_u1["dec_tps"])
    put("MoeEpUniformPrefillTps", fmt_2(g7_ep_u1["pref_tps"]), g7_ep_u1["pref_tps"])
    put("MoeEpShadowTps", fmt_2(g7_ep_s1["dec_tps"]), g7_ep_s1["dec_tps"])
    put("MoeEpShadowPrefillTps", fmt_2(g7_ep_s1["pref_tps"]), g7_ep_s1["pref_tps"])
    put("MoeEpSingleShadowPrefillRatio", fmt_2(g7_ep_s1["pref_tps"] / g7_ep_u1["pref_tps"]))
    put("MoeEpSingleShadowDecodeRatio", fmt_2(g7_ep_s1["dec_tps"] / g7_ep_u1["dec_tps"]))
    put("MoePpDecodeKiBPerTok", fmt_2(g7_over["dec_wire_kib"]), g7_over["dec_wire_kib"])
    put("MoeEpUniformDecodeKiBPerTok", fmt_1(g7_ep_u1["dec_wire_kib"]), g7_ep_u1["dec_wire_kib"])
    put("MoeEpShadowDecodeKiBPerTok", fmt_1(g7_ep_s1["dec_wire_kib"]), g7_ep_s1["dec_wire_kib"])
    put(
        "MoeWireRatioEpOverPp",
        fmt_1(g7_ep_u1["dec_wire_kib"] / g7_over["dec_wire_kib"]),
        g7_ep_u1["dec_wire_kib"] / g7_over["dec_wire_kib"],
    )
    put(
        "MoeEpSingleShadowWireDropPct",
        fmt_1((1.0 - g7_ep_s1["dec_wire_kib"] / g7_ep_u1["dec_wire_kib"]) * 100.0),
    )
    # Analytical vs. empirical MoE decode wire payload breakdown (Qwen3.6-35B-A3B: H=2048 -> 4.00 KiB BF16, 40L, Top-8)
    moe_mc = next(r["ranks"][0]["model_config"] for r in g10_pub["runs"] if r["model"] == "moe")
    moe_h = moe_mc["hidden_size"]
    moe_act_kib = (moe_h * 2.0) / 1024.0
    moe_pp_ideal_kib = 6.0 * moe_act_kib
    moe_ep_ideal_kib = 40.0 * (8.0 * 6.0 / 7.0) * 2.0 * moe_act_kib
    moe_ep_active_peers = statistics.mean(
        r["phase"]["decode"]["active_peers"] for r in g7b["single"] if r["mode"] == "uniform"
    )
    moe_ep_dedup_floor_kib = 40.0 * moe_ep_active_peers * 2.0 * moe_act_kib
    moe_ep_disp_only_kib = 40.0 * (moe_ep_active_peers + 8.0 * 6.0 / 7.0) * moe_act_kib
    put("MoeHiddenSize", fmt_comma_int(moe_h))
    put("MoeActivationKiB", fmt_2(moe_act_kib))
    put("MoePpIdealPayloadKiB", fmt_2(moe_pp_ideal_kib))
    put("MoePpPayloadPct", fmt_1((moe_pp_ideal_kib / g7_over["dec_wire_kib"]) * 100.0))
    put("MoePpControlKiB", fmt_2(g7_over["dec_wire_kib"] - moe_pp_ideal_kib))
    put("MoeEpIdealPayloadKiB", fmt_1(moe_ep_ideal_kib))
    put("MoeEpPayloadPct", fmt_1((moe_ep_ideal_kib / g7_ep_u1["dec_wire_kib"]) * 100.0))
    put("MoeEpControlPct", fmt_1((1.0 - moe_ep_ideal_kib / g7_ep_u1["dec_wire_kib"]) * 100.0))
    put("MoeEpActiveRemotePeers", fmt_2(moe_ep_active_peers))
    put("MoeEpDedupFloorKiB", fmt_1(moe_ep_dedup_floor_kib))
    put("MoeEpDedupFloorRatio", fmt_1(moe_ep_dedup_floor_kib / g7_over["dec_wire_kib"]))
    put("MoeEpDispOnlyDedupRatio", fmt_1(moe_ep_disp_only_kib / g7_over["dec_wire_kib"]))

    # Gate 7B 7-stream concurrent EP (GigE) & Shadow increment size
    g7_u7 = [r for r in g7b["runs"] if r["mode"] == "uniform" and r["streams"] == 7]
    g7_s7 = [r for r in g7b["runs"] if r["mode"] == "shadow" and r["streams"] == 7]
    ep_u7_pre = (7.0 * 509.0 * len(g7_u7)) / sum(r["prefill_s"] for r in g7_u7)
    ep_u7_dec = (7.0 * 63.0 * len(g7_u7)) / sum(r["decode_s"] for r in g7_u7)
    ep_s7_pre = (7.0 * 509.0 * len(g7_s7)) / sum(r["prefill_s"] for r in g7_s7)
    ep_s7_dec = (7.0 * 63.0 * len(g7_s7)) / sum(r["decode_s"] for r in g7_s7)
    put("MoeEpGigESevenPreTps", fmt_2(ep_u7_pre), ep_u7_pre)
    put("MoeEpGigESevenDecTps", fmt_2(ep_u7_dec), ep_u7_dec)
    put("MoeEpGigEShadowSevenPreTps", fmt_2(ep_s7_pre), ep_s7_pre)
    put("MoeEpGigEShadowSevenDecTps", fmt_2(ep_s7_dec), ep_s7_dec)
    put("MoeEpGigEShadowPreRatio", fmt_2(ep_s7_pre / ep_u7_pre), ep_s7_pre / ep_u7_pre)
    put("MoeEpGigEShadowDecRatio", fmt_2(ep_s7_dec / ep_u7_dec), ep_s7_dec / ep_u7_dec)
    shadow_inc_gib = g7b["inventory"]["mini01"]["moe_q4_ep7_shadow"]["bytes"] / (1024**3)
    put("MoeShadowExtraGiB", fmt_3(shadow_inc_gib), shadow_inc_gib)

    # Gate 8B dual-fabric & pure TB4 EP=7 (1-stream & 7-stream)
    def g8b_ep(mode: str, fabric: str, streams: int) -> tuple[float, float]:
        r = next(x for x in g8b["runs"] if x["mode"] == mode and x["fabric"] == fabric and x["streams"] == streams)
        st = r["stats"]
        if streams == 1:
            return 509.0 / st["pre"], 63.0 / st["dec"]
        return (7.0 * 509.0) / st["cluster_pre"], (7.0 * 63.0) / st["cluster_dec"]

    tb1_pre, tb1_dec = g8b_ep("uniform", "tb7", 1)
    hyb1_pre, hyb1_dec = g8b_ep("uniform", "hybrid7", 1)
    hyb1_sh_pre, hyb1_sh_dec = g8b_ep("shadow", "hybrid7", 1)
    tb7_pre, tb7_dec = g8b_ep("uniform", "tb7", 7)
    hyb7_pre, hyb7_dec = g8b_ep("uniform", "hybrid7", 7)
    hyb7_sh_pre, hyb7_sh_dec = g8b_ep("shadow", "hybrid7", 7)
    put("MoeEpTbOnePreTps", fmt_2(tb1_pre), tb1_pre)
    put("MoeEpTbOneDecTps", fmt_2(tb1_dec), tb1_dec)
    put("MoeEpHybOnePreTps", fmt_2(hyb1_pre), hyb1_pre)
    put("MoeEpHybOneDecTps", fmt_2(hyb1_dec), hyb1_dec)
    put("MoeEpHybShadowOnePreTps", fmt_2(hyb1_sh_pre), hyb1_sh_pre)
    put("MoeEpHybShadowOneDecTps", fmt_2(hyb1_sh_dec), hyb1_sh_dec)
    put("MoeEpTbSevenPreTps", fmt_2(tb7_pre), tb7_pre)
    put("MoeEpTbSevenDecTps", fmt_2(tb7_dec), tb7_dec)
    put("MoeEpTbSevenVsGigERatio", fmt_2(tb7_pre / ep_u7_pre), tb7_pre / ep_u7_pre)
    put("MoeEpHybSevenPreTps", fmt_2(hyb7_pre), hyb7_pre)
    put("MoeEpHybSevenDecTps", fmt_2(hyb7_dec), hyb7_dec)
    put("MoeEpHybShadowSevenPreTps", fmt_2(hyb7_sh_pre), hyb7_sh_pre)
    put("MoeEpHybShadowSevenDecTps", fmt_2(hyb7_sh_dec), hyb7_sh_dec)
    put("MoeEpHybShadowPreRatio", fmt_2(hyb7_sh_pre / hyb7_pre), hyb7_sh_pre / hyb7_pre)
    put("MoeEpHybShadowDecRatio", fmt_2(hyb7_sh_dec / hyb7_dec), hyb7_sh_dec / hyb7_dec)

    # Checkpoint sizes & model architecture dimensions
    moe_repo_gib = g9_ext["moe_deployment"]["full_repo_bytes"] / (1024**3)
    put("MoeCheckpointGiB", fmt_2(moe_repo_gib), moe_repo_gib)
    stock_min_bytes = sum(g9_ext["moe_deployment"]["shared_required_original_files"].values())
    stock_min_gib = stock_min_bytes / (1024**3)
    mini6_free_gib = g9_ext["moe_deployment"]["mini06_free_bytes"] / (1024**3)
    mini6_floor_gib = g9_ext["moe_deployment"]["floor_bytes"] / (1024**3)
    put("MoeStockMinReqGiB", fmt_2(stock_min_gib), stock_min_gib)
    put("MoeStockMiniSixFreeGiB", fmt_2(mini6_free_gib), mini6_free_gib)
    put("MoeStockMiniSixFloorGiB", fmt_1(mini6_floor_gib), mini6_floor_gib)
    put("MoeStockMiniSixUsableGiB", fmt_2(mini6_free_gib - mini6_floor_gib), mini6_free_gib - mini6_floor_gib)

    q8_all_files = g6["small_q8_files"]
    q8_safetensors_bytes = sum(
        (v[0] if isinstance(v, list) else (v["bytes"] if isinstance(v, dict) else v))
        for k, v in q8_all_files.items()
        if k.startswith("q8/") and k.endswith(".safetensors")
    )
    q4_safetensors_bytes = sum(
        (v[0] if isinstance(v, list) else (v["bytes"] if isinstance(v, dict) else v))
        for k, v in g6["q4_files"].items()
        if k.endswith(".safetensors")
    )
    sm_safetensors_bytes = sum(
        (v[0] if isinstance(v, list) else (v["bytes"] if isinstance(v, dict) else v))
        for k, v in q8_all_files.items()
        if k.startswith("small/") and k.endswith(".safetensors")
    )
    put("QEightCheckpointGiB", fmt_2(q8_safetensors_bytes / (1024**3)), q8_safetensors_bytes / (1024**3))
    put("QFourCheckpointGiB", fmt_2(q4_safetensors_bytes / (1024**3)), q4_safetensors_bytes / (1024**3))
    put("SmallDraftCheckpointGiB", fmt_2(sm_safetensors_bytes / (1024**3)), sm_safetensors_bytes / (1024**3))
    put("DenseVocabSize", fmt_comma_int(g3_q4[0]["summary"]["ranks"][0]["result"]["model_config"]["vocab_size"]))
    put("DenseNumLayers", fmt_int(g3_q4[0]["summary"]["ranks"][0]["result"]["model_config"]["num_hidden_layers"]))
    put("MoeNumLayers", fmt_int(len(g9_moe["orig"]["prefill"])))
    put("MoeNumExperts", fmt_int(len(g9_moe["orig"]["prefill"][0])))
    put("MinimeshPeakSwapMiB", fmt_int(g8c["q8_summary"]["base"]["swap"]), g8c["q8_summary"]["base"]["swap"])
    put("MinimeshTpPeakRssMiB", fmt_comma_int(g8d["cases"]["8d_base"]["rss"]), g8d["cases"]["8d_base"]["rss"])
    put("MinimeshSpecPeakRssMiB", fmt_comma_int(g8c["q8_summary"]["k4"]["rss"]), g8c["q8_summary"]["k4"]["rss"])
    put("RowOracleRows", fmt_int(len(g8c["one_node_row_oracle"])), len(g8c["one_node_row_oracle"]))

    # ------------------------------------------------------------------
    # 5. Option-1 Commit & Amortization (Gate 5, 6, 8B, 8C)
    # ------------------------------------------------------------------
    st_bench = g5["local"]["stage_microbenchmark"]["samples"]
    # Exclude warmup trial 0
    s1 = [x["forward_ms"] for x in st_bench if x["trial"] >= 1 and x["rows"] == 1]
    s5 = [x["forward_ms"] for x in st_bench if x["trial"] >= 1 and x["rows"] == 5]
    c5 = [x["commit_ms"] for x in st_bench if x["trial"] >= 1 and x["rows"] == 5]
    s1_m, s5_m, c5_m = statistics.mean(s1), statistics.mean(s5), statistics.mean(c5)
    amort = (5.0 * s1_m) / (s5_m + c5_m)
    put("OptOneStageOneTokMs", fmt_2(s1_m), s1_m)
    put("OptOneStageFiveTokMs", fmt_2(s5_m), s5_m)
    put("OptOneLocalCommitMs", fmt_3(c5_m), c5_m)
    put("OptOneAmortizationFactor", fmt_2(amort), amort)

    # Commit latency range across cluster experiments: 8B MoE K=3 (0.152 ms) to 8C q8 K=4 (0.644 ms)
    g8b_k3_runs = [
        r for r in g8b["runs"]
        if r["mode"] == "k3" and r["fabric"] == "tb7" and r["streams"] == 1
    ]
    moe_k3_commit = sum(r["stats"]["commit_total"] for r in g8b_k3_runs) / sum(r["stats"]["rounds"] for r in g8b_k3_runs)
    q8_k4_commit_8c = g8c["q8_summary"]["k4"]["commit"]
    q8_k3_commit_8c = g8c["q8_summary"]["k3"]["commit"]
    put("OptOneCommitMinMs", fmt_2(moe_k3_commit), moe_k3_commit)
    put("OptOneCommitMaxMs", fmt_2(q8_k4_commit_8c), q8_k4_commit_8c)
    put("OptOneCommitQEightKThreeMs", fmt_3(q8_k3_commit_8c), q8_k3_commit_8c)
    put("OptOneCommitQEightKFourMs", fmt_3(q8_k4_commit_8c), q8_k4_commit_8c)

    # ------------------------------------------------------------------
    # 6. End-to-End Progression & Ablation Waterfall (Gates 3-9)
    # ------------------------------------------------------------------
    # Gate 3 & 4
    put("QFourGateThreeBlockTps", fmt_2(g3_q4[0]["summary"]["decode_tps"]), g3_q4[0]["summary"]["decode_tps"])
    put("QEightGateThreeBlockTps", fmt_2(g3_q8[0]["summary"]["decode_tps"]), g3_q8[0]["summary"]["decode_tps"])
    put("QFourGateFourOverlapTps", fmt_2(g4_q4["summary"]["decode_tps"]), g4_q4["summary"]["decode_tps"])
    put("QEightGateFourFiveNodeTps", fmt_2(g4_q8["summary"]["decode_tps"]), g4_q8["summary"]["decode_tps"])
    put("QFourPrefillBlockTps", fmt_1(g4_q4_blk["prefill_tps"]), g4_q4_blk["prefill_tps"])
    put("QFourPrefillOverlapTps", fmt_1(g4_q4["prefill_tps"]), g4_q4["prefill_tps"])
    put("QEightPrefillBlockTps", fmt_1(g4_q8_blk["prefill_tps"]), g4_q8_blk["prefill_tps"])
    put("QEightPrefillOverlapTps", fmt_1(g4_q8["prefill_tps"]), g4_q8["prefill_tps"])
    put("QFourStageFusionSpeedup", fmt_2(g4_q4["summary"]["decode_tps"] / g3_q4[0]["summary"]["decode_tps"]))
    put("QEightStageFusionSpeedup", fmt_2(g4_q8["summary"]["decode_tps"] / g3_q8[0]["summary"]["decode_tps"]))

    # Gate 5
    g5_q4_k3 = next(r for r in g5["models"]["q4"]["runs"] if r["k"] == 3)
    g5_q8_k4 = next(r for r in g5["models"]["q8"]["runs"] if r["k"] == 4)
    put("QFourGateFiveKThreeTps", fmt_2(g5_q4_k3["tps"]), g5_q4_k3["tps"])
    put("QEightGateFiveKFourTps", fmt_2(g5_q8_k4["tps"]), g5_q8_k4["tps"])

    # Gate 6 (pooled 126 / sum(decode_s))
    def g6_pool(key: str) -> tuple[float, float]:
        runs = g6["runs"][key]
        tps = (63.0 * len(runs)) / sum(r["decode_s"] for r in runs)
        ttft = statistics.mean(r["ttft_ms"] for r in runs)
        return tps, ttft

    g6_pp7_tps, g6_pp7_ttft = g6_pool("q8_pp7")
    g6_k4_tps, g6_k4_ttft = g6_pool("q8_fixed4")
    g6_q4_adap_tps, g6_q4_adap_ttft = g6_pool("q4_tau060")
    put("QEightPpSevenTps", fmt_2(g6_pp7_tps), g6_pp7_tps)
    put("QEightPpSevenTtftMs", fmt_comma_int(g6_pp7_ttft), g6_pp7_ttft)
    put("QEightSpecSixKFourTps", fmt_2(g6_k4_tps), g6_k4_tps)
    put("QEightSpecSixKFourTtftMs", fmt_comma_int(g6_k4_ttft), g6_k4_ttft)
    put("QEightSpecSixSpeedup", fmt_2(g6_k4_tps / g6_pp7_tps), g6_k4_tps / g6_pp7_tps)
    put("QFourAdaptiveTps", fmt_2(g6_q4_adap_tps), g6_q4_adap_tps)

    # Gate 8C
    put("QEightGateEightCTpTps", fmt_2(g8c["q8_summary"]["base"]["rate"]), g8c["q8_summary"]["base"]["rate"])
    put("QEightGateEightCKThreeTps", fmt_2(g8c["q8_summary"]["k3"]["rate"]), g8c["q8_summary"]["k3"]["rate"])
    put("QEightGateEightCKFourTps", fmt_2(g8c["q8_summary"]["k4"]["rate"]), g8c["q8_summary"]["k4"]["rate"])

    put("MoeSpecKThreeTps", fmt_2(g8c["moe_summary"]["k3"]["rate"]), g8c["moe_summary"]["k3"]["rate"])
    put("MoeSpecKThreeTtftMs", fmt_1(g8c["moe_summary"]["k3"]["ttft"]), g8c["moe_summary"]["k3"]["ttft"])
    put("MoeSpecKThreeAcceptPct", fmt_1(g8c["moe_summary"]["k3"]["acceptance"] * 100.0), g8c["moe_summary"]["k3"]["acceptance"] * 100.0)
    put("MoeSpecKFourTps", fmt_2(g8c["moe_summary"]["k4"]["rate"]), g8c["moe_summary"]["k4"]["rate"])
    put("MoeSpecAdaptiveTps", fmt_2(g8c["moe_summary"]["adaptive"]["rate"]), g8c["moe_summary"]["adaptive"]["rate"])
    put("MoeSpecKThreeSpeedupPp", fmt_2(g8c["moe_summary"]["k3"]["rate"] / g7_over["dec_tps"]), g8c["moe_summary"]["k3"]["rate"] / g7_over["dec_tps"])
    put("MoeSpecKThreeSpeedupEp", fmt_2(g8c["moe_summary"]["k3"]["rate"] / g7_ep_u1["dec_tps"]), g8c["moe_summary"]["k3"]["rate"] / g7_ep_u1["dec_tps"])
    put("MoeEpVsPpSeven", fmt_2(g7_ep_u1["dec_tps"] / g7_over["dec_tps"]), g7_ep_u1["dec_tps"] / g7_over["dec_tps"])

    # Gate 8D
    put("QEightGateEightDTpTps", fmt_2(g8d["cases"]["8d_base"]["rate"]), g8d["cases"]["8d_base"]["rate"])
    put("QEightGateEightDKThreeTps", fmt_2(g8d["cases"]["8d_k3"]["rate"]), g8d["cases"]["8d_k3"]["rate"])
    put("QEightGateEightDKFourTps", fmt_2(g8d["cases"]["8d_k4"]["rate"]), g8d["cases"]["8d_k4"]["rate"])
    put("QEightGateEightDKFiveTps", fmt_2(g8d["cases"]["8d_k5"]["rate"]), g8d["cases"]["8d_k5"]["rate"])
    fast_comp = [
        r["active_ms"] - (r["ar_ms"] or 0.0)
        for case_k in ("8d_base", "8d_k4", "8d_k5")
        for r in g8d["cases"][case_k]["ranks"][1:]
    ]
    put("FastStageComputeMinMs", fmt_int(min(fast_comp)), min(fast_comp))
    put("FastStageComputeMaxMs", fmt_int(max(fast_comp)), max(fast_comp))

    # ------------------------------------------------------------------
    # 7. Gate 9A Energy & Keep-Warm Pareto (gate9_energy.json)
    # ------------------------------------------------------------------
    en_map = {(r["mode"], r["phase"]): r for r in g9_en["summary"]}
    for mode_tag, mkey in [("Tp", "tp"), ("KFour", "k4"), ("KFive", "k5")]:
        for phase_tag, pkey in [("Off", "off"), ("All", "all"), ("DecOnly", "decode_only")]:
            r = en_map[(mkey, pkey)]
            p = f"En{mode_tag}{phase_tag}"
            put(f"{p}Tps", fmt_2(r["decode_tps"]), r["decode_tps"])
            put(f"{p}TtftMs", fmt_comma_int(r["ttft_ms"]), r["ttft_ms"])
            put(f"{p}ClusterW", fmt_2(r["cluster_gpu_w"]), r["cluster_gpu_w"])
            put(f"{p}TargetSixW", fmt_2(r["target6_gpu_w"]), r["target6_gpu_w"])
            put(f"{p}MeanNodeW", fmt_2(r["mean_node_gpu_w"]), r["mean_node_gpu_w"])
            put(f"{p}DecJPerTok", fmt_2(r["decode_j_per_tok"]), r["decode_j_per_tok"])
            put(f"{p}ReqJPerOut", fmt_2(r["request_j_per_output"]), r["request_j_per_output"])

    # Headline q8 speedups
    q8_best_orig = en_map[("k4", "decode_only")]["decode_tps"]
    put("QEightHeadlineOrigTps", fmt_2(q8_best_orig), q8_best_orig)
    put("QEightSpeedupOverPpSeven", fmt_2(q8_best_orig / g6_pp7_tps), q8_best_orig / g6_pp7_tps)
    put("EnTpOffVsPpSeven", fmt_2(en_map[("tp", "off")]["decode_tps"] / g6_pp7_tps), en_map[("tp", "off")]["decode_tps"] / g6_pp7_tps)
    put("EnTpDecOnlyVsPpSeven", fmt_2(en_map[("tp", "decode_only")]["decode_tps"] / g6_pp7_tps), en_map[("tp", "decode_only")]["decode_tps"] / g6_pp7_tps)
    put("QEightKeepWarmRescueVsEightC", fmt_2(q8_best_orig / g8c["q8_summary"]["k4"]["rate"]), q8_best_orig / g8c["q8_summary"]["k4"]["rate"])
    put("QEightKeepWarmRescueVsOff", fmt_2(q8_best_orig / en_map[("k4", "off")]["decode_tps"]), q8_best_orig / en_map[("k4", "off")]["decode_tps"])
    put("QEightSpecEnergySavingsPct", fmt_1((1.0 - en_map[("k4", "decode_only")]["decode_j_per_tok"] / en_map[("tp", "decode_only")]["decode_j_per_tok"]) * 100.0))

    # ------------------------------------------------------------------
    # 8. Gate 9C Multi-Domain 128-token Generalization
    # ------------------------------------------------------------------
    mp_map = {(r["model"], r["prompt"], r["mode"]): r for r in g9_mp["metrics"]}
    for ptag, pkey in [("Orig", "orig128"), ("Code", "code"), ("Math", "math"), ("Prose", "prose")]:
        for mtag, mkey in [("Pp", "pp"), ("Tp", "tp"), ("KFour", "k4"), ("KFive", "k5")]:
            r = mp_map[("q8", pkey, mkey)]
            pref = f"MpQEight{ptag}{mtag}"
            put(f"{pref}Tps", fmt_2(r["decode_tps"]), r["decode_tps"])
            put(f"{pref}SpeedPp", fmt_2(r["speedup_pp"]), r["speedup_pp"])
            put(f"{pref}SpeedTgt", fmt_2(r["speedup_target"]), r["speedup_target"])
            put(f"{pref}TtftMs", fmt_comma_int(r["ttft_ms"]), r["ttft_ms"])
            if r["acceptance"] is not None:
                put(f"{pref}AcceptPct", fmt_1(r["acceptance"] * 100.0), r["acceptance"] * 100.0)
        for mtag, mkey in [("Pp", "pp"), ("KThree", "k3"), ("Adap", "adaptive")]:
            r = mp_map[("moe", pkey, mkey)]
            pref = f"MpMoe{ptag}{mtag}"
            put(f"{pref}Tps", fmt_2(r["decode_tps"]), r["decode_tps"])
            put(f"{pref}SpeedPp", fmt_2(r["speedup_pp"]), r["speedup_pp"])
            put(f"{pref}TtftMs", fmt_comma_int(r["ttft_ms"]), r["ttft_ms"])
            if r["acceptance"] is not None:
                put(f"{pref}AcceptPct", fmt_1(r["acceptance"] * 100.0), r["acceptance"] * 100.0)

    # Parity count across all 16 speculative runs
    spec_runs = [r for r in g9_mp["metrics"] if r["mode"] not in ("pp", "tp")]
    exact_tgt = sum(1 for r in spec_runs if r["target_parity"]["equal"] == r["target_parity"]["total"])
    put("MpSpecTotalRuns", fmt_int(len(spec_runs)), len(spec_runs))
    put("MpSpecTargetExactRuns", fmt_int(exact_tgt), exact_tgt)
    put("MpQEightOrigFirstDiv", fmt_int(mp_map[("q8", "orig128", "tp")]["pp7_parity"]["first_difference_1based"]))
    put("MpQEightMathFirstDiv", fmt_int(mp_map[("q8", "math", "tp")]["pp7_parity"]["first_difference_1based"]))
    put("MpQEightProseFirstDiv", fmt_int(mp_map[("q8", "prose", "tp")]["pp7_parity"]["first_difference_1based"]))

    # Decode-only first warm span offset after first token
    dec_only_offsets = [
        r["first_warm_minus_first_token_ms"]
        for r in g9_en["runs"]
        if r["phase"] == "decode_only" and r.get("first_warm_minus_first_token_ms") is not None
    ]
    put("EnDecOnlyFirstWarmMinMs", fmt_1(min(dec_only_offsets)), min(dec_only_offsets))
    put("EnDecOnlyFirstWarmMaxMs", fmt_1(max(dec_only_offsets)), max(dec_only_offsets))

    # Shard audit counts (Gate 8C real_q8_shard_audit)
    sa = g8c["real_q8_shard_audit"]
    put("ShardAuditLayers", fmt_int(len(sa["layers"]) if isinstance(sa["layers"], list) else sa["layers"]))

    # ------------------------------------------------------------------
    # 9. Gate 9D Stock mlx.distributed External Baseline
    # ------------------------------------------------------------------
    ext_map = {(r["model"], r["fabric"]): r for r in g9_ext["summary"]}
    put("StockQFourGigETps", fmt_2(ext_map[("q4", "en03")]["decode_tps"]), ext_map[("q4", "en03")]["decode_tps"])
    put("StockQFourGigETtftMs", fmt_comma_int(ext_map[("q4", "en03")]["ttft_ms"]), ext_map[("q4", "en03")]["ttft_ms"])
    put("StockQFourGigESwapMiB", fmt_comma_int(ext_map[("q4", "en03")]["peak_host_swap_mib"]))
    put("StockQFourGigERssMiB", fmt_comma_int(ext_map[("q4", "en03")]["peak_rss_mib"]))
    put("StockQEightGigETps", fmt_2(ext_map[("q8", "en0-relay")]["decode_tps"]), ext_map[("q8", "en0-relay")]["decode_tps"])
    put("StockQEightGigETtftMs", fmt_comma_int(ext_map[("q8", "en0-relay")]["ttft_ms"]), ext_map[("q8", "en0-relay")]["ttft_ms"])
    put("StockQEightGigESwapMiB", fmt_comma_int(ext_map[("q8", "en0-relay")]["peak_host_swap_mib"]))
    put("StockQEightGigERssMiB", fmt_comma_int(ext_map[("q8", "en0-relay")]["peak_rss_mib"]))
    put("StockQEightTbTps", fmt_2(ext_map[("q8", "tb-relay")]["decode_tps"]), ext_map[("q8", "tb-relay")]["decode_tps"])
    put("StockQEightTbTtftMs", fmt_comma_int(ext_map[("q8", "tb-relay")]["ttft_ms"]), ext_map[("q8", "tb-relay")]["ttft_ms"])
    put("StockQEightTbRssMiB", fmt_comma_int(ext_map[("q8", "tb-relay")]["peak_rss_mib"]), ext_map[("q8", "tb-relay")]["peak_rss_mib"])
    put("StockQEightTbSwapMiB", fmt_comma_int(ext_map[("q8", "tb-relay")]["peak_host_swap_mib"]))

    mm_tb_pp = g9_ext["minimesh_q8_tb4_pp7"]
    put("MinimeshQEightTbPpSevenTps", fmt_2(mm_tb_pp["decode_tps"]), mm_tb_pp["decode_tps"])
    put("MinimeshQEightTbPpSevenTtftMs", fmt_comma_int(mm_tb_pp["ttft_ms"]), mm_tb_pp["ttft_ms"])
    put("QFourAdaptiveTtftMs", fmt_comma_int(g6_q4_adap_ttft), g6_q4_adap_ttft)
    put("QFourOverlapTtftMs", fmt_comma_int(g4_q4["summary"]["ttft_ms"]), g4_q4["summary"]["ttft_ms"])
    put("QFourAdaptiveSpeedupPp", fmt_2(g6_q4_adap_tps / g4_q4["summary"]["decode_tps"]))
    put("QFourAdaptiveSpeedupStock", fmt_2(g6_q4_adap_tps / ext_map[("q4", "en03")]["decode_tps"]))
    # Matched-prompt speedup ONLY (orig 64-tok vs stock orig 64-tok; never cross-prompt)
    put(
        "QEightSpeedupOverStockTb",
        fmt_2(q8_best_orig / ext_map[("q8", "tb-relay")]["decode_tps"]),
        q8_best_orig / ext_map[("q8", "tb-relay")]["decode_tps"],
    )

    # ------------------------------------------------------------------
    # 10. Real Perfetto Trace Step 1010 Metrics (Fig 5)
    # ------------------------------------------------------------------
    slow_rec = analyze_trace_step(TRACES / "gate8c_q8_direct_k4_t1.perfetto.json.gz", 1010)
    fast_rec = analyze_trace_step(TRACES / "gate9_q8_orig_k5_decode_only_1.perfetto.json.gz", 1010)
    k5_dec1_run = next(r for r in g9_en["runs"] if r["label"] == "gate9_q8_orig_k5_decode_only_1")
    fast_trial_tps = 63.0 / k5_dec1_run["ranks"][0]["decode_s"]
    g8c_k4_t1 = next(r for r in g8c["q8_runs"] if r["mode"] == "k4" and r["trial"] == 1)
    slow_trial_tps = 63.0 / g8c_k4_t1["ranks"][0]["decode_s"]

    put("TraceSlowRoundMs", fmt_1(slow_rec["ms"]), slow_rec["ms"])
    put("TraceFastRoundMs", fmt_1(fast_rec["ms"]), fast_rec["ms"])
    put("TraceRoundSpeedup", fmt_2(slow_rec["ms"] / fast_rec["ms"]), slow_rec["ms"] / fast_rec["ms"])
    put("TraceSlowTrialTps", fmt_2(slow_trial_tps), slow_trial_tps)
    put("TraceFastTrialTps", fmt_2(fast_trial_tps), fast_trial_tps)
    slow_stages = [slow_rec["ranks"][r]["stage_ms"] for r in (1, 3, 6)]
    fast_stages = [fast_rec["ranks"][r]["stage_ms"] for r in range(1, 7)]
    put("TraceSlowStageOneMs", fmt_int(slow_stages[0]), slow_stages[0])
    put("TraceSlowStageTwoMs", fmt_int(slow_stages[1]), slow_stages[1])
    put("TraceSlowStageThreeMs", fmt_int(slow_stages[2]), slow_stages[2])
    put("TraceFastStageMinMs", fmt_int(min(fast_stages)), min(fast_stages))
    put("TraceFastStageMaxMs", fmt_int(max(fast_stages)), max(fast_stages))

    # ------------------------------------------------------------------
    # 11. v1.1 Public 16-Prompt Benchmarks, MoE Routing, Long-Context & Draft Pareto
    # ------------------------------------------------------------------
    pub_map = {(r["model"], r["mode"], r["dataset"]): r for r in g10_pub["summary"]}
    ds_tags = [
        ("He", "HumanEval"),
        ("Gsm", "GSM8K"),
        ("Mt", "MT-Bench"),
        ("Cnn", "CNN/DailyMail"),
        ("All", "全部"),
    ]
    for dtag, dkey in ds_tags:
        for mtag, mkey in [("Pp", "pp"), ("Tp", "tp"), ("KFour", "k4"), ("KFive", "k5")]:
            r = pub_map[("q8", mkey, dkey)]
            pref = f"PubQEight{dtag}{mtag}"
            put(f"{pref}Mean", fmt_2(r["decode_tps"]["mean"]), r["decode_tps"]["mean"])
            put(f"{pref}Sd", fmt_2(r["decode_tps"]["sample_sd"]), r["decode_tps"]["sample_sd"])
            put(f"{pref}TtftMean", fmt_comma_int(r["ttft_ms"]["mean"]), r["ttft_ms"]["mean"])
            put(f"{pref}SpeedPpMean", fmt_2(r["speedup_pp"]["mean"]), r["speedup_pp"]["mean"])
            put(f"{pref}SpeedPpSd", fmt_2(r["speedup_pp"]["sample_sd"]), r["speedup_pp"]["sample_sd"])
            if r["acceptance_pct"] is not None:
                put(f"{pref}AcceptMean", fmt_1(r["acceptance_pct"]["mean"]), r["acceptance_pct"]["mean"])
                put(f"{pref}AcceptSd", fmt_1(r["acceptance_pct"]["sample_sd"]), r["acceptance_pct"]["sample_sd"])
        # SCIENTIFIC INTEGRITY GUARD: NEVER export speedup_pp for 35B-A3B against profiled PP=7!
        for mtag, mkey in [("KThree", "k3"), ("Adap", "adaptive")]:
            r = pub_map[("moe", mkey, dkey)]
            pref = f"PubMoe{dtag}{mtag}"
            put(f"{pref}Mean", fmt_2(r["decode_tps"]["mean"]), r["decode_tps"]["mean"])
            put(f"{pref}Sd", fmt_2(r["decode_tps"]["sample_sd"]), r["decode_tps"]["sample_sd"])
            put(f"{pref}TtftMean", fmt_comma_int(r["ttft_ms"]["mean"]), r["ttft_ms"]["mean"])
            if r["acceptance_pct"] is not None:
                put(f"{pref}AcceptMean", fmt_1(r["acceptance_pct"]["mean"]), r["acceptance_pct"]["mean"])
                put(f"{pref}AcceptSd", fmt_1(r["acceptance_pct"]["sample_sd"]), r["acceptance_pct"]["sample_sd"])

    # Profiled PP=7 throughput exported ONLY for transparent methodology footnote
    prof_all = pub_map[("moe", "profile", "全部")]
    put("PubMoeProfiledPpMean", fmt_2(prof_all["decode_tps"]["mean"]), prof_all["decode_tps"]["mean"])
    put("PubMoeProfiledPpSd", fmt_2(prof_all["decode_tps"]["sample_sd"]), prof_all["decode_tps"]["sample_sd"])
    unprof_moe_pp_mean = statistics.mean(
        [mp_map[("moe", d, "pp")]["decode_tps"] for d in ("orig128", "code", "math", "prose")]
    )
    put(
        "PubMoeProfileSlowdownPct",
        fmt_1((1.0 - prof_all["decode_tps"]["mean"] / unprof_moe_pp_mean) * 100.0),
    )
    put(
        "QEightTpKeepWarmRescueVsOff",
        fmt_2(en_map[("tp", "decode_only")]["decode_tps"] / en_map[("tp", "off")]["decode_tps"]),
    )

    q8_tp_all = pub_map[("q8", "tp", "全部")]
    q8_pp_all = pub_map[("q8", "pp", "全部")]
    put("PubTotalPrompts", fmt_int(q8_tp_all["prompts"]))
    put("PubQEightTpPpExact", fmt_int(q8_tp_all["pp_exact"]))
    put("PubQEightHeTpPpExact", fmt_int(pub_map[("q8", "tp", "HumanEval")]["pp_exact"]))
    put("PubQEightTpPpMatchTok", fmt_comma_int(q8_tp_all["pp_matching_tokens"]))
    q8_pp_runs = {r["item_id"]: r["ranks"][0]["generated_token_ids"] for r in g10_pub["runs"] if r["model"] == "q8" and r["mode"] == "pp"}
    q8_tp_runs = {r["item_id"]: r["ranks"][0]["generated_token_ids"] for r in g10_pub["runs"] if r["model"] == "q8" and r["mode"] == "tp"}
    put(
        "PubQEightGsmOneDiffMatch",
        fmt_int(sum(a == b for a, b in zip(q8_pp_runs["test/1029"], q8_tp_runs["test/1029"]))),
    )
    put(
        "PubQEightCnnNearMatch",
        fmt_int(sum(a == b for a, b in zip(q8_pp_runs["e2bccd4dec93c9bb7b327827dae004c2d494ec31"], q8_tp_runs["e2bccd4dec93c9bb7b327827dae004c2d494ec31"]))),
    )
    put("PubQEightTotalTok", fmt_comma_int(q8_tp_all["target_matching_tokens"]))
    put("PubSpecVerifiedPositions", fmt_comma_int(4 * q8_tp_all["target_matching_tokens"]))
    put("PubQEightAllPpCvPct", fmt_2((q8_pp_all["decode_tps"]["sample_sd"] / q8_pp_all["decode_tps"]["mean"]) * 100.0))

    # Per-prompt pure speculative speedup of q8 1+TP over its own TP baseline (100% identical sequences)
    pub_by_item = {
        (r["model"], r["mode"], r["item_id"]): (r["output_tokens"] - 1) / r["ranks"][0]["decode_s"]
        for r in g10_pub["runs"]
        if r["model"] == "q8"
    }
    pub_q8_items = sorted({r["item_id"] for r in g10_pub["runs"] if r["model"] == "q8"})
    q8_k5_over_tp = [pub_by_item[("q8", "k5", p)] / pub_by_item[("q8", "tp", p)] for p in pub_q8_items]
    q8_k4_over_tp = [pub_by_item[("q8", "k4", p)] / pub_by_item[("q8", "tp", p)] for p in pub_q8_items]
    put("PubQEightAllKFiveSpeedTpMean", fmt_2(statistics.mean(q8_k5_over_tp)))
    put("PubQEightAllKFiveSpeedTpSd", fmt_2(statistics.stdev(q8_k5_over_tp)))
    put("PubQEightAllKFourSpeedTpMean", fmt_2(statistics.mean(q8_k4_over_tp)))
    mesh_probes = sum(len(v) for v in g8a["mtu_9000"]["mesh"]["traces"].values())
    put("ClusterMeshProbes", fmt_int(mesh_probes))
    put("ClusterDirectedPaths", fmt_int(mesh_probes - len(g8a["mtu_9000"]["mesh"]["traces"])))

    # 16-Prompt MoE router histograms
    for dtag, dkey in ds_tags:
        s = g10_moe["summary"][dkey]
        pref = f"PubMoeHist{dtag}"
        put(f"{pref}PrefGini", fmt_3(s["prefill_gini"]["mean"]), s["prefill_gini"]["mean"])
        put(f"{pref}DecGini", fmt_3(s["decode_gini"]["mean"]), s["decode_gini"]["mean"])
        put(f"{pref}PrefTopSixteen", fmt_1(s["prefill_top16"]["mean"] * 100.0))
        put(f"{pref}DecTopSixteen", fmt_1(s["decode_top16"]["mean"] * 100.0))
        put(f"{pref}DecOnPref", fmt_1(s["decode_mass_on_prefill_top16"]["mean"] * 100.0))
        put(f"{pref}DecOnPrefSd", fmt_1(s["decode_mass_on_prefill_top16"]["sample_sd"] * 100.0))
        put(f"{pref}DecOnPrefTwo", fmt_2(s["decode_mass_on_prefill_top16"]["mean"] * 100.0))
        put(f"{pref}DecOnPrefSdTwo", fmt_2(s["decode_mass_on_prefill_top16"]["sample_sd"] * 100.0))

    # 2K-16K Long-Context Prefill Scaling
    lc_map = {(c["model"], c["tokens"], c["microbatch"]): c for c in g10_lc["comparisons"]}
    put("LcTotalPairs", fmt_int(len(g10_lc["comparisons"])))
    put("LcVerifiedPairs", fmt_int(sum(1 for c in g10_lc["comparisons"] if c["parity"]["equal"] == c["parity"]["total"])))
    put("LcMaxTokens", fmt_comma_int(max(c["tokens"] for c in g10_lc["comparisons"])))

    moe_16k_32 = lc_map[("moe", 16384, 32)]
    moe_16k_128 = lc_map[("moe", 16384, 128)]
    q8_16k_32 = lc_map[("q8", 16384, 32)]
    q8_16k_64 = lc_map[("q8", 16384, 64)]
    q8_16k_128 = lc_map[("q8", 16384, 128)]

    put("LcMoeSixteenKMbThirtyTwoGigETtftS", fmt_2(moe_16k_32["ready7"]["ttft_s"]))
    put("LcMoeSixteenKMbThirtyTwoTbTtftS", fmt_2(moe_16k_32["tb7"]["ttft_s"]))
    put("LcMoeSixteenKMbThirtyTwoTbPreTps", fmt_1(moe_16k_32["tb7"]["prefill_tps"]))
    put("LcMoeSixteenKRatio", fmt_3(moe_16k_32["tb7"]["prefill_tps"] / moe_16k_32["ready7"]["prefill_tps"]))
    put("LcMoeSixteenKMbOneTwentyEightGigETtftS", fmt_2(moe_16k_128["ready7"]["ttft_s"]))
    put("LcMoeSixteenKMbOneTwentyEightTbTtftS", fmt_2(moe_16k_128["tb7"]["ttft_s"]))
    put("LcMoeSixteenKMbOneTwentyEightGigEPreTps", fmt_1(moe_16k_128["ready7"]["prefill_tps"]))
    put("LcMoeSixteenKMbOneTwentyEightTbPreTps", fmt_1(moe_16k_128["tb7"]["prefill_tps"]))
    put("LcMoeSixteenKMbDropPct", fmt_1((1.0 - moe_16k_128["tb7"]["ttft_s"] / moe_16k_32["tb7"]["ttft_s"]) * 100.0))

    put("LcQEightSixteenKMbThirtyTwoGigETtftS", fmt_2(q8_16k_32["ready7"]["ttft_s"]))
    put("LcQEightSixteenKMbThirtyTwoTbTtftS", fmt_2(q8_16k_32["tb7"]["ttft_s"]))
    put("LcQEightSixteenKRatio", fmt_3(q8_16k_32["tb7"]["prefill_tps"] / q8_16k_32["ready7"]["prefill_tps"]))
    put("LcQEightSixteenKMbSixFourTbTtftS", fmt_2(q8_16k_64["tb7"]["ttft_s"]))
    put("LcQEightSixteenKMbOneTwentyEightGigETtftS", fmt_2(q8_16k_128["ready7"]["ttft_s"]))
    put("LcQEightSixteenKMbOneTwentyEightTbTtftS", fmt_2(q8_16k_128["tb7"]["ttft_s"]))
    put("LcQEightSixteenKMbOneTwentyEightTbPreTps", fmt_1(q8_16k_128["tb7"]["prefill_tps"]))

    # Draft-Size Admission Boundary (small vs xmid)
    dm = g10_draft["measured"]
    put("DraftSmallMsMin", fmt_2(min(x["draft_ms_per_tok"] for x in dm)))
    put("DraftSmallMsMax", fmt_2(max(x["draft_ms_per_tok"] for x in dm)))
    put("DraftSmallAcceptPct", fmt_2(dm[0]["acceptance_pct"]))
    put("DraftSmallEmitPerRound", fmt_2(dm[0]["emitted_per_round"]))
    put("DraftSmallTpsMin", fmt_2(min(x["decode_tps"] for x in dm)))
    put("DraftSmallTpsMax", fmt_2(max(x["decode_tps"] for x in dm)))
    put("DraftSmallRssGiB", fmt_2(max(x["mini01_peak_rss_gib"] for x in dm)))

    xp = {p["k"]: p for p in g10_draft["xmid_audit"]["plans"]}
    xprof = g10_draft["xmid_audit"]["profile"]
    put("DraftXmidWeightGiB", fmt_2(xp[3]["weight_bytes"] / (1024**3)))
    put("DraftXmidReqKThreeGiB", fmt_2(xp[3]["total_bytes"] / (1024**3)))
    put("DraftXmidReqKFourGiB", fmt_2(xp[4]["total_bytes"] / (1024**3)))
    put("DraftXmidSafeBudgetGiB", fmt_2(xp[3]["safe_bytes"] / (1024**3)))
    put("DraftXmidMiniOneAvailGiB", fmt_2(xprof["available_bytes"] / (1024**3)))
    put("DraftXmidWiredLimitGiB", fmt_2(xprof["wired_limit_bytes"] / (1024**3)))
    put("DraftXmidSafeRatioPct", fmt_int(round((xprof["safe_bytes"] / xprof["available_bytes"]) * 100.0)))

    # ------------------------------------------------------------------
    # 12. v1.2 Statistical Hardening (10-Trial Flagship, 5-Trial Stock + Relay,
    #     Matched K=4 Traces, Pub40-128, Variance Decomp, Cross-Topology Quality,
    #     80-Run Long-Context Fieller CIs, and 100 ms macmon DVFS Freq Sweep)
    # ------------------------------------------------------------------
    # 12A. 10-trial flagship orig-64
    h10_map = {(c["model"], c["mode"], c["keepwarm"]): c for c in g11_h10["configurations"]}
    h10_specs = [
        ("QEightPp", ("q8", "pp", "off")),
        ("QEightTpOff", ("q8", "tp", "off")),
        ("QEightTpDec", ("q8", "tp", "decode_only")),
        ("QEightKFourOff", ("q8", "k4", "off")),
        ("QEightKFourDec", ("q8", "k4", "decode_only")),
        ("QEightKFiveDec", ("q8", "k5", "decode_only")),
        ("MoePp", ("moe", "pp", "off")),
        ("MoeKThree", ("moe", "k3", "off")),
        ("MoeAdap", ("moe", "adaptive", "off")),
    ]
    for tag, key in h10_specs:
        c = h10_map[key]
        m = c["metrics"]
        p = f"Hten{tag}"
        dt = m["decode_tps"]
        tt = m["ttft_ms"]
        put(f"{p}Tps", fmt_2(dt["mean"]), dt["mean"])
        put(f"{p}TpsThree", fmt_3(dt["mean"]), dt["mean"])
        put(f"{p}TpsSd", fmt_2(dt["sample_sd"]), dt["sample_sd"])
        put(f"{p}TpsSdThree", fmt_3(dt["sample_sd"]), dt["sample_sd"])
        put(f"{p}TpsCiLo", fmt_2(dt["ci95"][0]), dt["ci95"][0])
        put(f"{p}TpsCiHi", fmt_2(dt["ci95"][1]), dt["ci95"][1])
        put(f"{p}TpsCiLoThree", fmt_3(dt["ci95"][0]), dt["ci95"][0])
        put(f"{p}TpsCiHiThree", fmt_3(dt["ci95"][1]), dt["ci95"][1])
        put(f"{p}TpsMin", fmt_2(dt["min"]), dt["min"])
        put(f"{p}TpsMax", fmt_2(dt["max"]), dt["max"])
        put(f"{p}Ttft", fmt_comma_int(tt["mean"]), tt["mean"])
        put(f"{p}TtftSd", fmt_int(tt["sample_sd"]), tt["sample_sd"])
        if "cluster_gpu_w" in m:
            gw = m["cluster_gpu_w"]
            gj = m["cluster_gpu_j_per_token"]
            put(f"{p}ClusterW", fmt_2(gw["mean"]), gw["mean"])
            put(f"{p}ClusterWSd", fmt_2(gw["sample_sd"]), gw["sample_sd"])
            put(f"{p}NodeW", fmt_2(gw["mean"] / 7.0), gw["mean"] / 7.0)
            put(f"{p}JTok", fmt_2(gj["mean"]), gj["mean"])
            put(f"{p}JTokSd", fmt_2(gj["sample_sd"]), gj["sample_sd"])
            put(f"{p}JTokThree", fmt_3(gj["mean"]), gj["mean"])

    # 12B. 5-trial stock mlx.distributed & relay byte/packet/CPU/RSS audit
    st5_map = {(c["model"], c["fabric"]): c for c in g11_stock["configurations"]}
    for tag, key in [("QEightTb", ("q8", "tb-relay")), ("QEightGigE", ("q8", "en0-relay")), ("QFourGigE", ("q4", "en03"))]:
        c = st5_map[key]
        ts = c["timed_stats"]
        p = f"StockFive{tag}"
        put(f"{p}Tps", fmt_2(ts["decode_tps"]["mean"]), ts["decode_tps"]["mean"])
        put(f"{p}TpsThree", fmt_3(ts["decode_tps"]["mean"]), ts["decode_tps"]["mean"])
        put(f"{p}TpsSdThree", fmt_3(ts["decode_tps"]["sample_sd"]), ts["decode_tps"]["sample_sd"])
        put(f"{p}TpsCiLoThree", fmt_3(ts["decode_tps"]["ci95"][0]), ts["decode_tps"]["ci95"][0])
        put(f"{p}TpsCiHiThree", fmt_3(ts["decode_tps"]["ci95"][1]), ts["decode_tps"]["ci95"][1])
        put(f"{p}Ttft", fmt_comma_int(ts["ttft_ms"]["mean"]), ts["ttft_ms"]["mean"])
        put(f"{p}TtftSd", fmt_int(ts["ttft_ms"]["sample_sd"]), ts["ttft_ms"]["sample_sd"])
        put(f"{p}RssMiB", fmt_comma_int(ts["peak_rss_to_date_mib"]["mean"]))
        put(f"{p}SwapMiB", fmt_comma_int(ts["peak_host_swap_mib"]["mean"]))

    st_tb_tps = st5_map[("q8", "tb-relay")]["timed_stats"]["decode_tps"]["mean"]
    st_en_tps = st5_map[("q8", "en0-relay")]["timed_stats"]["decode_tps"]["mean"]
    st_q4_tps = st5_map[("q4", "en03")]["timed_stats"]["decode_tps"]["mean"]
    put("StockFiveTbVsGigEPct", fmt_2((1.0 - st_en_tps / st_tb_tps) * 100.0))

    # Relay steady-state byte/packet/CPU/RSS audit across timed trials 1..5
    for tag, fab in [("Tb", "tb-relay"), ("GigE", "en0-relay")]:
        ph = st5_map[("q8", fab)]["relay"]["phases"]
        st_rows = [ph[f"trial{i}_steady"] for i in range(1, 6)]
        pre_rows = [ph[f"trial{i}_prefill"] for i in range(1, 6)]
        dec_rows = [ph[f"trial{i}_decode"] for i in range(1, 6)]
        p2l = sum(x["bytes_physical_to_loopback"] for x in st_rows)
        l2p = sum(x["bytes_loopback_to_physical"] for x in st_rows)
        rxp = sum(x["rx_packets"] for x in st_rows)
        dur = sum((x["to_utc_ns"] - x["from_utc_ns"]) / 1e9 for x in st_rows)
        w_cpu = sum(x["mini03_cpu_percent"] * (x["to_utc_ns"] - x["from_utc_ns"]) for x in st_rows) / sum(
            (x["to_utc_ns"] - x["from_utc_ns"]) for x in st_rows
        )
        max_rss = max(x["mini03_peak_rss_mib"] for x in st_rows)
        p = f"Relay{tag}"
        put(f"{p}BootBytes", fmt_int(ph["bootstrap"]["bytes_physical_to_loopback"] + ph["bootstrap"]["bytes_loopback_to_physical"]))
        put(f"{p}SteadyBytes", fmt_comma_int(p2l), p2l)
        put(f"{p}SteadyMB", fmt_1(p2l / 1e6), p2l / 1e6)
        put(f"{p}SteadyMiB", fmt_2(p2l / (1024**2)), p2l / (1024**2))
        put(f"{p}PerTrialMiB", fmt_2((p2l / 5.0) / (1024**2)))
        put(f"{p}PrePerTrialMiB", fmt_2((sum(x["bytes_physical_to_loopback"] for x in pre_rows) / 5.0) / (1024**2)))
        put(f"{p}DecPerTrialMiB", fmt_2((sum(x["bytes_physical_to_loopback"] for x in dec_rows) / 5.0) / (1024**2)))
        put(f"{p}RevBytes", fmt_int(l2p), l2p)
        put(f"{p}RxPkts", fmt_comma_int(rxp), rxp)
        put(f"{p}RateMBs", fmt_2(p2l / 1e6 / dur))
        put(f"{p}CpuPct", fmt_2(w_cpu), w_cpu)
        put(f"{p}RssMiB", fmt_1(max_rss), max_rss)

    # Derived 10-trial flagship ratios
    h10_q8_pp = h10_map[("q8", "pp", "off")]["metrics"]["decode_tps"]["mean"]
    h10_q8_tpoff = h10_map[("q8", "tp", "off")]["metrics"]["decode_tps"]["mean"]
    h10_q8_tpdec = h10_map[("q8", "tp", "decode_only")]["metrics"]["decode_tps"]["mean"]
    h10_q8_k4off = h10_map[("q8", "k4", "off")]["metrics"]["decode_tps"]["mean"]
    h10_q8_k4dec = h10_map[("q8", "k4", "decode_only")]["metrics"]["decode_tps"]["mean"]
    h10_q8_k4off_sd = h10_map[("q8", "k4", "off")]["metrics"]["decode_tps"]["sample_sd"]
    h10_q8_k4dec_sd = h10_map[("q8", "k4", "decode_only")]["metrics"]["decode_tps"]["sample_sd"]
    h10_tp_j = h10_map[("q8", "tp", "decode_only")]["metrics"]["cluster_gpu_j_per_token"]["mean"]
    h10_k4_j = h10_map[("q8", "k4", "decode_only")]["metrics"]["cluster_gpu_j_per_token"]["mean"]
    h10_moe_pp = h10_map[("moe", "pp", "off")]["metrics"]["decode_tps"]["mean"]
    h10_moe_k3 = h10_map[("moe", "k3", "off")]["metrics"]["decode_tps"]["mean"]
    h10_moe_ad = h10_map[("moe", "adaptive", "off")]["metrics"]["decode_tps"]["mean"]

    put("HtenQEightSpeedupPp", fmt_2(h10_q8_k4dec / h10_q8_pp))
    put("HtenQEightSpeedupStockTb", fmt_2(h10_q8_k4dec / st_tb_tps))
    put("HtenQEightTpOffVsPp", fmt_2(h10_q8_tpoff / h10_q8_pp))
    put("HtenQEightTpDecVsPp", fmt_2(h10_q8_tpdec / h10_q8_pp))
    put("HtenQEightKFourOffVsPp", fmt_2(h10_q8_k4off / h10_q8_pp))
    put("HtenQEightTpKwRescue", fmt_2(h10_q8_tpdec / h10_q8_tpoff))
    put("HtenQEightKFourKwRescue", fmt_2(h10_q8_k4dec / h10_q8_k4off))
    put("HtenQEightKFourSdCollapse", fmt_2(h10_q8_k4off_sd / h10_q8_k4dec_sd))
    put("HtenQEightSpecEnergySavingsPct", fmt_1((1.0 - h10_k4_j / h10_tp_j) * 100.0))
    put("HtenMoeKThreeSpeedupPp", fmt_2(h10_moe_k3 / h10_moe_pp))
    put("HtenMoeAdapSpeedupPp", fmt_2(h10_moe_ad / h10_moe_pp))
    put("HtenMoeKThreeSpeedupEp", fmt_2(h10_moe_k3 / g7_ep_u1["dec_tps"]))
    put("HtenQFourAdaptiveSpeedupStock", fmt_2(g6_q4_adap_tps / st_q4_tps))

    # 12C. Matched K=4 Perfetto Trace Metrics (Fig 5 upgrade)
    mt_k4 = next(p for p in g11_trace["pairs"] if p["mode"] == "k4")
    mt_k4_r1 = next(r for r in mt_k4["matched_rounds"] if r["step"] == 1000)
    mt_k4_r2 = next(r for r in mt_k4["matched_rounds"] if r["step"] == 1001)
    put("TraceMatchKFourOffTps", fmt_2(mt_k4["trials"][0]["metrics"]["decode_tps"]))
    put("TraceMatchKFourWarmTps", fmt_2(mt_k4["trials"][1]["metrics"]["decode_tps"]))
    put("TraceMatchKFourFullReqRatio", fmt_2(mt_k4["decode_rate_ratio"]))
    put("TraceMatchKFourROneOffMs", fmt_comma_int(mt_k4_r1["off"]["wall_ms"]) if mt_k4_r1["off"]["wall_ms"] >= 10000 else f"{mt_k4_r1['off']['wall_ms']:,.1f}")
    put("TraceMatchKFourROneWarmMs", fmt_1(mt_k4_r1["warm"]["wall_ms"]))
    put("TraceMatchKFourROneRatio", fmt_2(mt_k4_r1["compression"]))
    put("TraceMatchKFourRTwoOffMs", f"{mt_k4_r2['off']['wall_ms']:,.1f}")
    put("TraceMatchKFourRTwoWarmMs", fmt_1(mt_k4_r2["warm"]["wall_ms"]))
    put("TraceMatchKFourRTwoRatio", fmt_2(mt_k4_r2["compression"]))
    s2_off_s = [r["off"]["wall_ms"] / 1000.0 for r in mt_k4["matched_rounds"] if 1000 <= r["step"] <= 1008]
    s1_off_s = [r["off"]["wall_ms"] / 1000.0 for r in mt_k4["matched_rounds"] if r["step"] >= 1009]
    put("TraceMatchKFourOffStageTwoMinS", fmt_2(min(s2_off_s)))
    put("TraceMatchKFourOffStageTwoMaxS", fmt_2(max(s2_off_s)))
    put("TraceMatchKFourOffStageOneMinS", fmt_2(min(s1_off_s)))
    put("TraceMatchKFourOffStageOneMaxS", fmt_2(max(s1_off_s)))

    # Per-rank stage durations on matched K=4 Round #2 (step 1001) & Round #1 (step 1000)
    mk4_off_r2 = analyze_trace_step(TRACES_V12 / "gate11_fig5_matched_k4_off.perfetto.json.gz", 1001)
    mk4_warm_r2 = analyze_trace_step(TRACES_V12 / "gate11_fig5_matched_k4_warm.perfetto.json.gz", 1001)
    mk4_warm_r1 = analyze_trace_step(TRACES_V12 / "gate11_fig5_matched_k4_warm.perfetto.json.gz", 1000)
    off_r2_stages = [mk4_off_r2["ranks"][r]["stage_ms"] for r in (1, 3, 6)]
    warm_r2_stages = [mk4_warm_r2["ranks"][r]["stage_ms"] for r in range(1, 7)]
    put("TraceMatchKFourRTwoOffStageOneMs", fmt_int(off_r2_stages[0]))
    put("TraceMatchKFourRTwoOffStageTwoMs", fmt_int(off_r2_stages[1]))
    put("TraceMatchKFourRTwoOffStageThreeMs", fmt_int(off_r2_stages[2]))
    put("TraceMatchKFourRTwoWarmStageMinMs", fmt_int(min(warm_r2_stages)))
    put("TraceMatchKFourRTwoWarmStageMaxMs", fmt_int(max(warm_r2_stages)))
    put("TraceMatchKFourROneWarmStageOneMs", fmt_int(mk4_warm_r1["ranks"][1]["stage_ms"]))

    # 12D. Pub40-128 Cross-Domain Results, Profiling Overhead & Variance Decomposition
    p40_map = {(r["model"], r["mode"], r["dataset"]): r for r in g11_pub40["per_dataset_and_mode"]}
    # Compute acceptance % per (model, mode, dataset) from trial-1 uninstrumented runs
    from collections import defaultdict
    acc40: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for r in g11_pub40["raw_runs"]:
        if r.get("trial", 1) != 1 or r.get("record_top2") or r["mode"] not in ("k4", "k5", "k3", "adaptive"):
            continue
        rds = r["ranks"][0].get("rounds", [])
        prop = sum(len(rd["proposed"]) for rd in rds)
        acc = sum(max(0, len(rd["emitted"]) - 1) for rd in rds)
        if prop > 0:
            pct = 100.0 * acc / prop
            acc40[(r["model"], r["mode"], r["dataset"])].append(pct)
            acc40[(r["model"], r["mode"], "all")].append(pct)

    p40_ds = [
        ("He", "HumanEval"),
        ("Gsm", "GSM8K"),
        ("Mt", "MT-Bench"),
        ("Cnn", "CNN/DailyMail"),
        ("All", "all"),
    ]
    for dtag, dkey in p40_ds:
        for mtag, mkey in [("Pp", "pp"), ("Tp", "tp"), ("KFour", "k4"), ("KFive", "k5")]:
            r = p40_map[("q8", mkey, dkey)]
            pref = f"PubFortyQEight{dtag}{mtag}"
            put(f"{pref}Mean", fmt_2(r["metrics"]["decode_tps"]["mean"]), r["metrics"]["decode_tps"]["mean"])
            put(f"{pref}Sd", fmt_2(r["metrics"]["decode_tps"]["sample_sd"]), r["metrics"]["decode_tps"]["sample_sd"])
            put(f"{pref}SpeedPp", fmt_2(r["speedup_vs_model_pp7"]), r["speedup_vs_model_pp7"])
            put(f"{pref}SpeedTgt", fmt_2(r["speedup_vs_target"]), r["speedup_vs_target"])
            if ("q8", mkey, dkey) in acc40:
                put(f"{pref}AcceptMean", fmt_1(statistics.mean(acc40[("q8", mkey, dkey)])))
        for mtag, mkey in [("Pp", "pp"), ("Profile", "profile"), ("KThree", "k3"), ("Adap", "adaptive")]:
            r = p40_map[("moe", mkey, dkey)]
            pref = f"PubFortyMoe{dtag}{mtag}"
            put(f"{pref}Mean", fmt_2(r["metrics"]["decode_tps"]["mean"]), r["metrics"]["decode_tps"]["mean"])
            put(f"{pref}Sd", fmt_2(r["metrics"]["decode_tps"]["sample_sd"]), r["metrics"]["decode_tps"]["sample_sd"])
            put(f"{pref}SpeedPp", fmt_2(r["speedup_vs_model_pp7"]), r["speedup_vs_model_pp7"])
            if ("moe", mkey, dkey) in acc40:
                put(f"{pref}AcceptMean", fmt_1(statistics.mean(acc40[("moe", mkey, dkey)])))

    put("PubFortyTotalPrompts", "40", 40)
    put("PubFortySpecVerifiedPositions", fmt_comma_int(4 * 40 * 128), 4 * 40 * 128)
    put("PubFortyQEightTotalTok", fmt_comma_int(40 * 128), 40 * 128)
    p40_q8_pp_all = p40_map[("q8", "pp", "all")]["metrics"]["decode_tps"]
    put("PubFortyQEightPpCvPct", fmt_2((p40_q8_pp_all["sample_sd"] / p40_q8_pp_all["mean"]) * 100.0))

    prof_ov = g11_pub40["moe_profiling_overhead_pct"]
    put("PubFortyMoeProfLossPct", fmt_1(prof_ov["decode_throughput_loss"]))
    put("PubFortyMoeProfDecTimePct", fmt_1(prof_ov["decode_s"]))
    put("PubFortyMoeProfTtftPct", fmt_1(prof_ov["ttft_s"]))

    # Variance decomposition (8 prompts x 3 trials = 64 repeats)
    var_map = {(v["model"], v["mode"]): v["metrics"] for v in g11_pub40["within_and_across_prompt_variance"]}
    for tag, key in [("QEightKFour", ("q8", "k4")), ("QEightKFive", ("q8", "k5")), ("MoeKThree", ("moe", "k3")), ("MoeAdap", ("moe", "adaptive"))]:
        vm = var_map[key]
        put(f"VarDecomp{tag}DecCvPct", fmt_2(vm["decode_s"]["within_prompt_mean_cv_pct"]))
        put(f"VarDecomp{tag}ReqCvPct", fmt_2(vm["request_to_last_token_s"]["within_prompt_mean_cv_pct"]))
        put(f"VarDecomp{tag}DecPromptSdS", fmt_2(vm["decode_s"]["across_prompt_sd_mom_s"]))
        put(f"VarDecomp{tag}ReqPromptSdS", fmt_2(vm["request_to_last_token_s"]["across_prompt_sd_mom_s"]))
    put("VarDecompRepeatRuns", fmt_int(len(g11_pub40["repeat_output_parity"])))
    put("VarDecompRepeatExact", fmt_int(sum(1 for x in g11_pub40["repeat_output_parity"] if x["parity"]["equal"] == x["parity"]["total"])))
    put("LogitProbePairs", fmt_int(len(g11_pub40["logit_capture_paired_audit"])))
    put("LogitProbeExact", fmt_int(sum(1 for x in g11_pub40["logit_capture_paired_audit"] if x["parity"]["equal"] == x["parity"]["total"])))

    # 12E. Cross-Topology Quality & Logit Margin Audit (Pub40-128)
    cs = g11_ctq["summary"]
    put("CtqExactPrompts", fmt_int(cs["exact_prompts"]))
    put("CtqTotalPrompts", fmt_int(cs["prompts"]))
    put("CtqExactPos", fmt_comma_int(cs["exact_token_positions"]))
    put("CtqTotalPos", fmt_comma_int(cs["positions"]))
    put("CtqDivergedPrompts", fmt_int(cs["first_divergence_margins"]["pp7"]["n"]))
    put("CtqPpMarginMed", fmt_3(cs["first_divergence_margins"]["pp7"]["median"]))
    put("CtqPpMarginIqr", fmt_3(cs["first_divergence_margins"]["pp7"]["iqr"]))
    put("CtqPpMarginMax", fmt_3(cs["first_divergence_margins"]["pp7"]["max"]))
    put("CtqTpMarginMed", fmt_3(cs["first_divergence_margins"]["tp"]["median"]))
    put("CtqTpMarginIqr", fmt_3(cs["first_divergence_margins"]["tp"]["iqr"]))
    put("CtqTpMarginMax", fmt_3(cs["first_divergence_margins"]["tp"]["max"]))
    put("CtqHePassPp", fmt_int(cs["humaneval"]["pp7"]["pass"]))
    put("CtqHePassTp", fmt_int(cs["humaneval"]["tp"]["pass"]))
    put("CtqHeFailFunc", fmt_int(cs["humaneval"]["pp7"]["functional_failure"]))
    put("CtqHeFailSyn", fmt_int(cs["humaneval"]["pp7"]["syntax_error"]))
    he_ctq = [r for r in g11_ctq["results"] if r["dataset"] == "HumanEval"]
    put("CtqHeAgree", fmt_int(sum(1 for r in he_ctq if r["functional_score"]["pp7"]["status"] == r["functional_score"]["tp"]["status"])))
    put("CtqHeExactTok", fmt_int(sum(1 for r in he_ctq if r["parity"]["equal"] == r["parity"]["total"])))
    put("CtqGsmPassPp", fmt_int(cs["gsm8k"]["pp7"]["counts"]["True"]))
    put("CtqGsmCapNoEos", fmt_int(cs["gsm8k"]["pp7"]["cap_without_eos"]))
    put("CtqGsmUnresolved", fmt_int(cs["gsm8k"]["pp7"]["unresolved_at_cap"]))

    # 12F. 40-Prompt MoE Routing Histograms (per-prompt mean±sd AND 40-prompt pooled)
    m40_pool = g11_moe40["pooled"]["metrics"]
    put("PubFortyMoePoolPrefGini", fmt_3(m40_pool["prefill_gini"]))
    put("PubFortyMoePoolDecGini", fmt_3(m40_pool["decode_gini"]))
    put("PubFortyMoePoolPrefTopSixteen", fmt_1(m40_pool["prefill_top16"] * 100.0))
    put("PubFortyMoePoolDecTopSixteen", fmt_1(m40_pool["decode_top16"] * 100.0))
    put("PubFortyMoePoolDecOnPref", fmt_1(m40_pool["decode_mass_on_prefill_top16"] * 100.0))
    put("PubFortyMoePoolDecOnPrefTwo", fmt_2(m40_pool["decode_mass_on_prefill_top16"] * 100.0))
    for mk, mtag in [
        ("prefill_gini", "PrefGini"),
        ("decode_gini", "DecGini"),
        ("prefill_top16", "PrefTopSixteen"),
        ("decode_top16", "DecTopSixteen"),
        ("decode_mass_on_prefill_top16", "DecOnPref"),
    ]:
        vals = [x["metrics"][mk] for x in g11_moe40["per_prompt"]]
        scale = 100.0 if "top16" in mk else 1.0
        if scale == 1.0:
            put(f"PubFortyMoePerPrompt{mtag}Mean", fmt_3(statistics.mean(vals)))
            put(f"PubFortyMoePerPrompt{mtag}Sd", fmt_3(statistics.stdev(vals)))
        else:
            put(f"PubFortyMoePerPrompt{mtag}Mean", fmt_1(statistics.mean(vals) * scale))
            put(f"PubFortyMoePerPrompt{mtag}Sd", fmt_1(statistics.stdev(vals) * scale))
            if mk == "decode_mass_on_prefill_top16":
                put("PubFortyMoePerPromptDecOnPrefTwo", fmt_2(statistics.mean(vals) * scale))
                put("PubFortyMoePerPromptDecOnPrefSdTwo", fmt_2(statistics.stdev(vals) * scale))
    for dtag, dkey in [("He", "HumanEval"), ("Gsm", "GSM8K"), ("Mt", "MT-Bench"), ("Cnn", "CNN/DailyMail")]:
        vals = [x["metrics"]["decode_mass_on_prefill_top16"] * 100.0 for x in g11_moe40["per_prompt"] if x["dataset"] == dkey]
        put(f"PubFortyMoePerPrompt{dtag}DecOnPref", fmt_1(statistics.mean(vals)))

    # 12G. 80-Run Long-Context Multi-Trial Prefill Scaling (Fieller 95% CIs)
    lc80_map = {(c["model"], c["input_tokens"], c["microbatch_size"]): c for c in g11_lc80["configurations"]}
    put("LcEightyTotalRuns", fmt_int(sum(c["parity_trials"] for c in g11_lc80["configurations"])))
    put("LcEightyExactRuns", fmt_int(sum(c["parity_exact"] for c in g11_lc80["configurations"])))
    for tag, key in [
        ("QEightTwoK", ("q8", 2048, 32)),
        ("QEightFourK", ("q8", 4096, 32)),
        ("QEightEightK", ("q8", 8192, 32)),
        ("QEightSixteenKMbThirtyTwo", ("q8", 16384, 32)),
        ("QEightSixteenKMbOneTwentyEight", ("q8", 16384, 128)),
        ("MoeTwoK", ("moe", 2048, 32)),
        ("MoeFourK", ("moe", 4096, 32)),
        ("MoeEightK", ("moe", 8192, 32)),
        ("MoeSixteenKMbThirtyTwo", ("moe", 16384, 32)),
        ("MoeSixteenKMbOneTwentyEight", ("moe", 16384, 128)),
    ]:
        c = lc80_map[key]
        p = f"LcEighty{tag}"
        put(f"{p}GigES", fmt_2(c["ready7"]["ttft_ms"]["mean"] / 1000.0))
        put(f"{p}TbS", fmt_2(c["tb7"]["ttft_ms"]["mean"] / 1000.0))
        put(f"{p}TbPreTps", fmt_1(c["tb7"]["prefill_tps"]["mean"]))
        put(f"{p}GigEPreTps", fmt_1(c["ready7"]["prefill_tps"]["mean"]))
        put(f"{p}Ratio", fmt_3(c["tb4_over_gige"]["ratio_of_means"]))
        put(f"{p}CiLo", fmt_3(c["tb4_over_gige"]["fieller_ci95"][0]))
        put(f"{p}CiHi", fmt_3(c["tb4_over_gige"]["fieller_ci95"][1]))
    m16_32 = lc80_map[("moe", 16384, 32)]
    m16_128 = lc80_map[("moe", 16384, 128)]
    put("LcEightyMoeSixteenKMbDropPct", fmt_1((1.0 - m16_128["tb7"]["ttft_ms"]["mean"] / m16_32["tb7"]["ttft_ms"]["mean"]) * 100.0))
    lc_2_8_ratios = [c["tb4_over_gige"]["ratio_of_means"] for c in g11_lc80["configurations"] if c["input_tokens"] <= 8192]
    put("LcEightyTwoToEightKRatioMin", fmt_3(min(lc_2_8_ratios)))
    put("LcEightyTwoToEightKRatioMax", fmt_3(max(lc_2_8_ratios)))

    # 12H. 100 ms macmon DVFS Frequency-Latency Causal Sweep
    dv_cond = {(c["node"], c["rows"], c["active"], c["gap_ms"]): c for c in g11_dvfs["conditions"]}
    dv_corr = {(c["scope"], c["node"], c["rows"], c["active"]): c for c in g11_dvfs["correlations"]}
    put("DvfsFreqIntervalMinTwoMs", fmt_2(g11_dvfs["effective_interval_ms"]["mini02"]["median"]))
    put("DvfsFreqIntervalMinThreeMs", fmt_2(g11_dvfs["effective_interval_ms"]["mini03"]["median"]))
    c_t1_0 = dv_cond[("mini02", 1, False, 0)]
    c_t1_7 = dv_cond[("mini02", 1, False, 7)]
    c_t1_7_kw = dv_cond[("mini02", 1, True, 7)]
    c_t5_0 = dv_cond[("mini02", 5, False, 0)]
    c_t5_6 = dv_cond[("mini02", 5, False, 6)]
    c_t5_7 = dv_cond[("mini02", 5, False, 7)]
    put("DvfsFreqTOneZeroMHz", fmt_comma_int(c_t1_0["cycle_metrics"]["active_mhz"]))
    put("DvfsFreqTOneZeroMs", fmt_2(c_t1_0["total_ms"]["median"]))
    put("DvfsFreqTOneSevenOffMHz", fmt_int(c_t1_7["cycle_metrics"]["active_mhz"]))
    put("DvfsFreqTOneSevenOffMs", fmt_2(c_t1_7["total_ms"]["median"]))
    put("DvfsFreqTOneSevenWarmMs", fmt_2(c_t1_7_kw["total_ms"]["median"]))
    put("DvfsFreqTFiveZeroMHz", fmt_comma_int(c_t5_0["cycle_metrics"]["active_mhz"]))
    put("DvfsFreqTFiveSixOffMHz", fmt_int(c_t5_6["cycle_metrics"]["active_mhz"]))
    put("DvfsFreqTFiveSevenOffMHz", fmt_int(c_t5_7["cycle_metrics"]["active_mhz"]))
    put("DvfsFreqTOneOffRMinTwo", fmt_3(dv_corr[("forward_window_metrics", "mini02", 1, False)]["pearson"]))
    put("DvfsFreqTOneOffRMinThree", fmt_3(dv_corr[("forward_window_metrics", "mini03", 1, False)]["pearson"]))
    put("DvfsFreqTOneWarmRMinTwo", fmt_3(dv_corr[("forward_window_metrics", "mini02", 1, True)]["pearson"]))
    put("DvfsFreqTOneWarmRMinThree", fmt_3(dv_corr[("forward_window_metrics", "mini03", 1, True)]["pearson"]))
    put("DvfsFreqTFiveOffRMinTwo", fmt_3(dv_corr[("forward_window_metrics", "mini02", 5, False)]["pearson"]))
    put("DvfsFreqTFiveOffRMinThree", fmt_3(dv_corr[("forward_window_metrics", "mini03", 5, False)]["pearson"]))

    # ------------------------------------------------------------------
    # Write paper/generated_metrics.tex & paper/generated_metrics.json
    # ------------------------------------------------------------------
    OUT_TEX.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "% AUTO-GENERATED by scripts/export_macros.py from SHA-256-verified bundle_raw/, bundle_v1_1/, bundle_v1_2/",
        f"% Manifest verified: {verified_ok}/{verified_total} files OK | Git tag: {manifest_v12['tag']} ({manifest_v12['commit'][:7]})",
        "% DO NOT EDIT MANUALLY. Re-run scripts/export_macros.py to regenerate.",
        "",
    ]
    for name in sorted(macros.keys()):
        lines.append(f"\\newcommand{{\\{name}}}{{{macros[name]}}}")
    lines.append("")
    OUT_TEX.write_text("\n".join(lines), encoding="utf-8")
    OUT_JSON.write_text(json.dumps(raw, indent=2, sort_keys=True), encoding="utf-8")

    # ------------------------------------------------------------------
    # Verification Printout against Gate Reports
    # ------------------------------------------------------------------
    checks = [
        ("Manifest SHA-256 (v1.0+v1.1+v1.2)", f"{verified_ok}/{verified_total}", "285/285"),
        ("Pytest MLX suite", f"{macros['PytestPassed']}/{macros['PytestFailed']}/{macros['PytestSkipped']}", "296/0/0"),
        ("TB4 1-hop 4 MiB BW (Gbps)", macros["TbOneHopBwFourMGbps"], "11.01"),
        ("TB4 2-hop / 3-hop 4 MiB BW (Mbps)", f"{macros['TbTwoHopBwFourMMbps']} / {macros['TbThreeHopBwFourMMbps']}", "424 / 186"),
        ("DVFS 100ms T=1 0ms->7ms (MHz / ms)", f"{macros['DvfsFreqTOneZeroMHz']}->{macros['DvfsFreqTOneSevenOffMHz']} MHz / {macros['DvfsFreqTOneZeroMs']}->{macros['DvfsFreqTOneSevenOffMs']} ms", "1,577->799 MHz / 66.55->142.60 ms"),
        ("DVFS T=1 fwd Pearson r (mini02 / mini03)", f"{macros['DvfsFreqTOneOffRMinTwo']} / {macros['DvfsFreqTOneOffRMinThree']}", "0.982 / 0.925"),
        ("v1.2 10-trial q8 K4 dec (tok/s, J/tok, W)", f"{macros['HtenQEightKFourDecTpsThree']}±{macros['HtenQEightKFourDecTpsSdThree']} | {macros['HtenQEightKFourDecJTokThree']} J/tok | {macros['HtenQEightKFourDecClusterW']} W", "9.352±0.111 | 5.561 J/tok | 52.01 W"),
        ("v1.2 10-trial q8 K4 SD collapse / Energy drop", f"{macros['HtenQEightKFourSdCollapse']}x | {macros['HtenQEightSpecEnergySavingsPct']}%", "5.85x | 41.6%"),
        ("v1.2 5-trial Stock TB4 / GigE (tok/s)", f"{macros['StockFiveQEightTbTpsThree']}±{macros['StockFiveQEightTbTpsSdThree']} / {macros['StockFiveQEightGigETpsThree']}±{macros['StockFiveQEightGigETpsSdThree']}", "3.548±0.003 / 3.517±0.001"),
        ("v1.2 Relay TB4 boot / steady bytes / CPU%", f"{macros['RelayTbBootBytes']} B / {macros['RelayTbSteadyBytes']} B / {macros['RelayTbCpuPct']}%", "0 B / 49,305,600 B / 0.17%"),
        ("v1.2 10-trial 35B PP7 / K3 / Adap (tok/s)", f"{macros['HtenMoePpTpsThree']} / {macros['HtenMoeKThreeTpsThree']} ({macros['HtenMoeKThreeSpeedupPp']}x) / {macros['HtenMoeAdapTpsThree']}", "15.268 / 23.632 (1.55x) / 20.156"),
        ("v1.2 Matched K4 R#2 off vs warm (ms, ratio)", f"{macros['TraceMatchKFourRTwoOffMs']} vs {macros['TraceMatchKFourRTwoWarmMs']} ms ({macros['TraceMatchKFourRTwoRatio']}x; full {macros['TraceMatchKFourFullReqRatio']}x)", "1,430.4 vs 281.5 ms (5.08x; full 3.18x)"),
        ("v1.2 Pub40 q8 K5 / 35B PP7 / 35B Adap", f"{macros['PubFortyQEightAllKFiveMean']}±{macros['PubFortyQEightAllKFiveSd']} ({macros['PubFortyQEightAllKFiveSpeedPp']}x) / {macros['PubFortyMoeAllPpMean']} / {macros['PubFortyMoeAllAdapMean']} ({macros['PubFortyMoeAllAdapSpeedPp']}x)", "11.61±3.42 (3.38x) / 15.13 / 22.31 (1.39x)"),
        ("v1.2 Pub40 35B HE Adap / Prof loss%", f"{macros['PubFortyMoeHeAdapMean']} ({macros['PubFortyMoeHeAdapSpeedPp']}x) / -{macros['PubFortyMoeProfLossPct']}%", "27.30 (1.71x) / -46.5%"),
        ("v1.2 Pub40 MoE Dec-on-Pref (per-prompt / pool)", f"{macros['PubFortyMoePerPromptDecOnPrefTwo']}±{macros['PubFortyMoePerPromptDecOnPrefSdTwo']}% / {macros['PubFortyMoePoolDecOnPrefTwo']}%", "28.61±4.53% / 12.48%"),
        ("v1.2 Cross-Topo Exact / HE pass / agree", f"{macros['CtqExactPrompts']}/{macros['CtqTotalPrompts']} ({macros['CtqExactPos']}/{macros['CtqTotalPos']}) | HE {macros['CtqHePassPp']}/10 & {macros['CtqHePassTp']}/10 ({macros['CtqHeAgree']}/10)", "21/40 (4,118/5,120) | HE 7/10 & 7/10 (10/10)"),
        ("v1.2 VarDecomp decode_s CV% (K4/K5/K3/Ad)", f"{macros['VarDecompQEightKFourDecCvPct']} / {macros['VarDecompQEightKFiveDecCvPct']} / {macros['VarDecompMoeKThreeDecCvPct']} / {macros['VarDecompMoeAdapDecCvPct']}%", "0.40 / 0.95 / 0.73 / 0.73%"),
        ("v1.2 80-run LC 16K 35B mb32->128 TB4 (s, CI)", f"{macros['LcEightyMoeSixteenKMbThirtyTwoTbS']}->{macros['LcEightyMoeSixteenKMbOneTwentyEightTbS']} s | CI [{macros['LcEightyMoeSixteenKMbOneTwentyEightCiLo']}, {macros['LcEightyMoeSixteenKMbOneTwentyEightCiHi']}]", "15.87->11.41 s | [1.001, 1.003]"),
    ]
    print(f"Exported {len(macros)} macros -> {OUT_TEX}")
    print("-" * 105)
    print(f"{'Metric':<48} | {'Extracted Macro':<30} | {'Gate Report Expected'}")
    print("-" * 105)
    for label, got, exp in checks:
        print(f"{label:<48} | {got:<30} | {exp}")
    print("-" * 105)


def _cli() -> None:
    global BUNDLE_ROOT, BUNDLE, BUNDLE_V11, BUNDLE_V12, DATA, DATA_V11, DATA_V12, TRACES, TRACES_V12, OUT_DIR, OUT_TEX, OUT_JSON
    parser = argparse.ArgumentParser(description="Export verified MiniMesh LaTeX macros and JSON metrics.")
    parser.add_argument("--bundle-root", type=pathlib.Path, default=BUNDLE_ROOT, help="Directory containing bundle_raw/, bundle_v1_1/, bundle_v1_2/.")
    parser.add_argument("--out-dir", type=pathlib.Path, default=OUT_DIR, help="Output directory for generated_metrics.{tex,json}.")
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
    OUT_DIR = args.out_dir.resolve()
    OUT_TEX = OUT_DIR / "generated_metrics.tex"
    OUT_JSON = OUT_DIR / "generated_metrics.json"
    main()


if __name__ == "__main__":
    _cli()
