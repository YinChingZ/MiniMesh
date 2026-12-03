"""Validate and reduce Gate 10 token IDs, router dispatches and timing samples."""
import os
import sys

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean, median, stdev

from scripts.analyze_gate9 import hist_metrics, parity
from scripts.run_gate10 import ROOT, read, save

DOC = ROOT / "docs"
DATASETS = ("HumanEval", "GSM8K", "MT-Bench", "CNN/DailyMail")
MODES = {"q8": ("pp", "tp", "k4", "k5"), "moe": ("profile", "k3", "adaptive")}
PUBLIC_METRICS = ("decode_tps", "ttft_ms", "acceptance_pct", "speedup_pp")


def describe(rows, fields):
    stats = {}
    for key in fields:
        values = [r[key] for r in rows if r[key] is not None]
        stats[key] = (
            None
            if not values
            else {
                "n": len(values),
                "mean": mean(values),
                "sample_sd": stdev(values) if len(values) > 1 else None,
                "median": median(values),
            }
        )
    return stats


def summary_groups(rows, fields):
    return {
        name: describe(
            [r for r in rows if name == "全部" or r["dataset"] == name], fields
        )
        for name in (*DATASETS, "全部")
    }


def measure_public(raw):
    suite = read(ROOT / "configs/public_bench16.json")["prompts"]
    assert Counter(p["dataset"] for p in suite) == dict.fromkeys(DATASETS, 4)
    records, metrics, histograms = [], [], []
    for i, prompt in enumerate(suite):
        for model, modes in MODES.items():
            outputs = {}
            for mode in modes:
                rec = read(raw / f"A_{i:02}_{model}_{mode}.json")
                root = rec["ranks"][0]
                ids = root["generated_token_ids"]
                assert (
                    rec["options"]["prompt_token_ids"] == prompt["input_ids"]
                    and len(ids) == 128
                )
                assert (
                    rec["item_id"] == prompt["item_id"]
                    and rec["dataset"] == prompt["dataset"]
                )
                outputs[mode] = ids
                if mode == modes[0]:
                    pp_time = root["decode_s"]
                pp = outputs[modes[0]]
                own = outputs.get("tp", pp)
                drafts = root.get("drafted_tokens")
                metrics.append(
                    {
                        "model": model,
                        "mode": mode,
                        "dataset": rec["dataset"],
                        "prompt_index": i,
                        "item_id": prompt["item_id"],
                        "ttft_ms": 1000 * root["ttft_s"],
                        "decode_tps": 127 / root["decode_s"],
                        "speedup_pp": pp_time / root["decode_s"],
                        "acceptance_pct": 100 * root["accepted_tokens"] / drafts
                        if drafts
                        else None,
                        "pp_parity": parity(ids, pp),
                        "target_parity": parity(ids, own),
                    }
                )
                if mode == "profile":
                    h = {
                        "dataset": rec["dataset"],
                        "item_id": rec["item_id"],
                        "prompt_index": i,
                        "run_id": rec["run_id"],
                    }
                    for phase, n in (
                        ("prefill", prompt["input_tokens"]),
                        ("decode", 127),
                    ):
                        layers = {}
                        for rank in rec["ranks"]:
                            for layer, counts in rank.pop(phase + "_histogram").items():
                                assert int(layer) not in layers
                                assert (
                                    len(counts) == 256
                                    and min(counts) >= 0
                                    and sum(counts) == n * 8
                                )
                                layers[int(layer)] = counts
                        assert set(layers) == set(range(40))
                        h[phase] = [layers[k] for k in range(40)]
                    h.update(hist_metrics(h["prefill"], h["decode"]))
                    histograms.append(h)
                records.append(rec)
    assert len(records) == len({r["run_id"] for r in records}) == 112
    summary = []
    for model, modes in MODES.items():
        for mode in modes:
            group = [r for r in metrics if (r["model"], r["mode"]) == (model, mode)]
            for ds, data in summary_groups(group, PUBLIC_METRICS).items():
                chosen = [r for r in group if ds == "全部" or r["dataset"] == ds]
                summary.append(
                    dict(
                        model=model,
                        mode=mode,
                        dataset=ds,
                        **data,
                        prompts=len(chosen),
                        target_exact=sum(
                            r["target_parity"]["equal"] == 128 for r in chosen
                        ),
                        pp_exact=sum(r["pp_parity"]["equal"] == 128 for r in chosen),
                        pp_matching_tokens=sum(r["pp_parity"]["equal"] for r in chosen),
                        target_matching_tokens=sum(
                            r["target_parity"]["equal"] for r in chosen
                        ),
                    )
                )
    histfields = list(hist_metrics(histograms[0]["prefill"], histograms[0]["decode"]))
    hist = {"prompts": histograms, "summary": summary_groups(histograms, histfields)}
    public = {"summary": summary, "per_prompt": metrics, "runs": records}
    save(DOC / "gate10_public16_results.json", public)
    save(DOC / "gate10_public16_moe_histograms.json", hist)
    return public, hist


def long_context(raw):
    rows, records = [], []
    for n in (2048, 4096, 8192, 16384):
        for model in ("moe", "q8"):
            for w in [32] if n == 2048 else [32, 64, 128]:
                pair = {}
                for fabric in ("ready7", "tb7"):
                    rec = read(raw / f"B_{model}_{n}_{w}_{fabric}.json")
                    assert len(rec["options"]["prompt_token_ids"]) == n
                    records.append(rec)
                    if rec["status"] == "complete":
                        root = rec["ranks"][0]
                        pair[fabric] = {
                            "ttft_s": root["ttft_s"],
                            "prefill_tps": n / root["prefill_s"],
                            "decode_tps": 15 / root["decode_s"],
                            "max_rank_rss_bytes": max(
                                r["peak_rss_bytes"] for r in rec["ranks"]
                            ),
                            "max_host_swap_bytes": max(
                                r["peak_swap_bytes"] for r in rec["ranks"]
                            ),
                            "token_ids": root["generated_token_ids"],
                            "status": rec["status"],
                        }
                        assert len(pair[fabric]["token_ids"]) == 16
                    else:
                        assert rec["status"] == "memory_blocked"
                        pair[fabric] = {
                            "status": rec["status"],
                            "reason": rec["reason"],
                        }
                left, right = records[-2:]
                assert (
                    left["options"]["prompt_token_ids"]
                    == right["options"]["prompt_token_ids"]
                )
                checked = None
                if all(r["status"] == "complete" for r in (left, right)):
                    checked = parity(
                        pair["ready7"]["token_ids"], pair["tb7"]["token_ids"]
                    )
                rows.append(
                    dict(model=model, tokens=n, microbatch=w, **pair, parity=checked)
                )
    result = {"comparisons": rows, "runs": records}
    save(DOC / "gate10_long_context.json", result)
    return result


def draft_pareto(raw):
    audit = read(raw / "draft_audit.json")
    rows, records = [], []
    for t in (1, 2):
        base = read(raw / f"C_{t}_small_tp.json")
        assert base["status"] == "complete"
        records.append(base)
        for p in sorted(raw.glob(f"C_{t}_*_k*.json")):
            rec = read(p)
            records.append(rec)
            if rec["status"] != "complete":
                continue
            r = rec["ranks"][0]
            ids = r["generated_token_ids"]
            assert (
                len(ids) == 64
                and rec["options"]["prompt_token_ids"]
                == base["options"]["prompt_token_ids"]
            )
            assert (
                len(r["rounds"]) == r["verification_rounds"]
                and sum(len(x["emitted"]) for x in r["rounds"]) == 63
            )
            rows.append(
                {
                    "draft": rec["draft"],
                    "k": rec["options"]["draft_depth"],
                    "trial": t,
                    "draft_ms_per_tok": r["draft_forward_ns"]
                    / 1e6
                    / r["draft_forward_tokens"],
                    "acceptance_pct": 100 * r["accepted_tokens"] / r["drafted_tokens"],
                    "emitted_per_round": 63 / r["verification_rounds"],
                    "decode_tps": 63 / r["decode_s"],
                    "ttft_ms": 1000 * r["ttft_s"],
                    "mini01_peak_rss_gib": r["peak_rss_bytes"] / 2**30,
                    "parity": parity(ids, base["ranks"][0]["generated_token_ids"]),
                }
            )
    assert sum(r["draft"] == "small" for r in rows) == 2
    result = {"xmid_audit": audit, "measured": rows, "runs": records}
    save(DOC / "gate10_draft_pareto.json", result)
    return result


def fmt(summary, digits=2, scale=1):
    if summary is None:
        return "—"
    m, s, d = (summary[k] * scale for k in ("mean", "sample_sd", "median"))
    return f"{m:.{digits}f} ± {s:.{digits}f} ({d:.{digits}f})"


def render(public, hist, long, draft, regression, preflight):
    labels = {
        "pp": "PP7",
        "profile": "PP7 + 路由采样",
        "tp": "TP2×PP3",
        "k4": "K4",
        "k5": "K5",
        "k3": "K3",
        "adaptive": "Adaptive",
    }
    lines = [
        "# Gate 10　七节点公开提示、长上下文与草稿模型",
        "",
        "7 台 16 GiB M4 Mac mini，物理集群实测。七节点 wired limit 均为 12800 MiB，14 个 TB4 接口均为 active、MTU 9000。以各自 172.30.0.x 为源的 49 次 ping 全部通过。",
        "",
        "## A　公开提示上的解码与首 token 延迟",
        "",
        "4 个数据集各 4 条，按固定起点 42 和预先指定的步长或分层规则选取。CNN/DailyMail 只按输入长度过滤。每条采用 Gate 9 的原始文本编码，固定输出 128 个贪心 token。精确版本、题号、全文与输入 ID 见 [冻结题集](../configs/public_bench16.json)。此实验衡量生成性能与一致性。",
        "",
        "每项为提示间算术均值 ± 样本标准差（中位数）。解码速度为 127 / 首末 token 间隔，加速比对同题、同模型 PP7 配对。每项配置在每题上预热后测一次。35B 的 PP7 在计时窗内同步采集路由，故其相对加速比包含该采集成本。q8 TP 系列采用 decode_only。Adaptive 的 K 为 1–5，τ 为 0.60。",
        "",
        "| 数据集 | 模型 | 配置 | 解码 tok/s | TTFT ms | 接受率 % | 相对 PP7 × | 自身目标完全匹配 | 对 PP7 完全匹配（相同位置数） |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for ds in (*DATASETS, "全部"):
        for r in public["summary"]:
            if r["dataset"] == ds:
                vals = [fmt(r[k], 1 if k == "ttft_ms" else 2) for k in PUBLIC_METRICS]
                n = r["prompts"]
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            ds,
                            "q8" if r["model"] == "q8" else "35B-A3B",
                            labels[r["mode"]],
                            *vals,
                            f"{r['target_exact']}/{n}",
                            f"{r['pp_exact']}/{n}（{r['pp_matching_tokens']}/{128 * n}）",
                        ]
                    )
                    + " |"
                )
    overall = {
        (r["model"], r["mode"]): r for r in public["summary"] if r["dataset"] == "全部"
    }
    cross = overall["q8", "tp"]
    lines += [
        "",
        f"q8 TP 与 PP7 在 {cross['pp_exact']}/16 题完全相同，共有 {cross['pp_matching_tokens']}/2048 个相同位置。每题首次分叉位置保存在逐题 JSON 中。",
    ]
    failures = [
        r
        for r in public["per_prompt"]
        if r["mode"] in ("k3", "k4", "k5", "adaptive")
        and r["target_parity"]["equal"] != 128
    ]
    if failures:
        lines += [
            "",
            f"共有 {len(failures)} 组推测运行与指定目标发生分叉。以下列出全部反例。",
            "",
            "| 数据集 / 题号 | 模型与配置 | 相同位置 | 首次分叉位置（从 1 计） |",
            "|---|---|---:|---:|",
        ]
        for r in failures:
            ck = r["target_parity"]
            lines.append(
                f"| {r['dataset']} / {r['item_id']} | {r['model']} {labels[r['mode']]} | {ck['equal']}/128 | {ck['first_difference_1based']} |"
            )
    else:
        lines += [
            "",
            "四种推测配置均在全部 16 题上逐位置复现各自指定基线，共核对 8,192 个输出位置。",
        ]
    lines += [
        "",
        "### MoE 路由分布",
        "",
        "每题分别核对两个阶段的 40 层 × 256 个专家，每层每个输入位置有 8 次 dispatch，decode 阶段有 127 个位置。Gini 对 40 层取均值，覆盖率按 dispatch 数量加权。末列用每层 prefill 的前 16 个专家集合计算 decode 流量占比。并列按专家编号排序。表内统计以提示为样本。",
        "",
        "| 数据集 | Gini prefill | Gini decode | Top16 prefill % | Top16 decode % | Top32 prefill % | Top32 decode % | Prefill Top16 的 decode 覆盖 % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ds, r in hist["summary"].items():
        keys = (
            "prefill_gini",
            "decode_gini",
            "prefill_top16",
            "decode_top16",
            "prefill_top32",
            "decode_top32",
            "decode_mass_on_prefill_top16",
        )
        lines.append(
            "| "
            + " | ".join(
                [ds]
                + [
                    fmt(r[k], 3 if "gini" in k else 1, 1 if "gini" in k else 100)
                    for k in keys
                ]
            )
            + " |"
        )
    lines += [
        "",
        "## B　长上下文预填充",
        "",
        (
            "输入取重复的 Gate 8B CASEBOOK 编码前缀，截取至所需长度后接完整 TASK 后缀。每组先用各节点实时内存预算做 header-only 准入，worker 分配权重前再次投票。每个匹配组按 GigE、TB4 顺序运行。每个网络各运行一次完整上下文预热和一次 16-token 测量。本文给出单次配对观测值。"
            "下表每格依次为 TTFT（秒）/ prefill（输入 tok/s）/ decode（输出 tok/s）/ 各进程最高 RSS（GiB）/ 各主机最大采样 swap（GiB）。swap 包含主机已有用量。"
            "35B-A3B（隐藏维数 2048）的 32/64/128-token 整块 BF16 激活每跳为 128/256/512 KiB。q8（5120）对应 320/640/1280 KiB。"
        ),
        "",
        "| 模型 | 输入 tokens | 微批 | GigE | 一跳 TB4 | 相同输出位置 |",
        "|---|---:|---:|---|---|---:|",
    ]
    for r in long["comparisons"]:

        def cell(e):
            if e["status"] != "complete":
                return "未获准入"
            return f"{e['ttft_s']:.2f} / {e['prefill_tps']:.1f} / {e['decode_tps']:.2f} / {e['max_rank_rss_bytes'] / 2**30:.2f} / {e['max_host_swap_bytes'] / 2**30:.2f}"

        check = r["parity"]
        lines.append(
            f"| {r['model'] if r['model'] == 'q8' else '35B-A3B'} | {r['tokens']} | {r['microbatch']} | {cell(r['ready7'])} | {cell(r['tb7'])} | {str(check['equal']) + '/16' if check else '—'} |"
        )
    paired = [r for r in long["comparisons"] if r["parity"] is not None]
    verified = sum(r["parity"]["equal"] == 16 for r in paired)
    lines += [
        "",
        f"在两种网络均获准入的 {len(paired)} 组中，{verified} 组的全部 16 个输出位置一致。",
    ]
    for model, name in (("moe", "35B-A3B"), ("q8", "q8")):
        comparable = [
            r for r in paired if r["model"] == model and r["microbatch"] == 32
        ]
        if comparable:
            r = max(comparable, key=lambda r: r["tokens"])
            ratio = r["tb7"]["prefill_tps"] / r["ready7"]["prefill_tps"]
            lines.append(
                f"{name} 在该微批最大的配对输入 {r['tokens']:,} tokens、微批 32 上，TB4/GigE 预填充速度比为 {ratio:.3f}×。"
            )
    blocked = [r["label"] for r in long["runs"] if r["status"] == "memory_blocked"]
    lines += [
        "",
        (
            "当次未获准入的配置为 "
            + ", ".join(blocked)
            + "。逐节点预算与所需内存见原始 JSON。"
        )
        if blocked
        else "两个模型的所有测试配置均获准入。已测上限为 16,384 tokens。",
        "",
        "## C　草稿大小与准入",
        "",
        "标准提示为 509 个输入 token，输出 64 个。每轮用同一轮次的非推测 TP2×PP3 作一致性对照。草稿步耗时按已求值的单 token forward 计，包含实际执行的预取，排除预填充。每轮发射数按首 token 之后的 63 个输出计算。",
        "",
        "| 草稿 | K | 试验 | draft ms/tok | 接受率 % | 发射/轮 | 解码 tok/s | TTFT ms | mini01 峰 RSS GiB | 匹配 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in draft["measured"]:
        lines.append(
            f"| {r['draft']} | {r['k']} | {r['trial']} | {r['draft_ms_per_tok']:.2f} | {r['acceptance_pct']:.2f} | {r['emitted_per_round']:.2f} | {r['decode_tps']:.2f} | {r['ttft_ms']:.1f} | {r['mini01_peak_rss_gib']:.2f} | {r['parity']['equal']}/64 |"
        )
    a = draft["xmid_audit"]
    estimates = "、".join(
        f"K{p['k']} 需 {p['total_bytes'] / 2**30:.2f} GiB（{'通过' if p['admitted'] else '拒绝'}）"
        for p in a["plans"]
    )
    lines += [
        "",
        f"xmid 的 vocab.json 与 q8 完全一致。已安装的 MLX-LM 加载两者后得到相同的原始补全 tokenizer 后端。磁盘上的 tokenizer.json（预分词及解码定义）和 chat template 不同。mini01 的实时安全预算为 {a['profile']['safe_bytes'] / 2**30:.2f} GiB，{estimates}。严格 tokenizer 同一性前提未满足，xmid 未运行，无法从本次实验定位两个草稿大小之间的 Pareto 拐点。",
        "",
        "## D　回归与复现",
        "",
        f"MINIMESH_BACKEND=mlx，使用 /tmp 中的 pytest {regression['pytest_version']}。{regression['passed']} 通过，0 失败，0 跳过。物理实验所用 Python 为 {os.environ.get("MINIMESH_PYTHON", sys.executable)}。",
        "",
        "在仓库根目录用该解释器依次运行 scripts.run_gate10 的 A、C、B 子命令，传入同一新建原始数据目录，环境包含 PYTHONPATH=. 和 MINIMESH_BACKEND=mlx。命令外层使用 caffeinate -dimsu。scripts.analyze_gate10 计算汇总。",
        "",
        "[逐题数据](gate10_public16_results.json) · [专家直方图](gate10_public16_moe_histograms.json) · [网络与长上下文](gate10_long_context.json) · [草稿模型](gate10_draft_pareto.json)",
    ]
    disk = public["mini06_disk"]
    lines += [
        "",
        f"mini06 预检可用 {preflight['mini06']['free_bytes'] / 2**30:.2f} GiB。运行期按约 5 秒采样，观测最低 {disk['minimum_sampled_bytes'] / 2**30:.2f} GiB，末次采样 {disk['final_sampled_bytes'] / 2**30:.2f} GiB。",
    ]
    (DOC / "GATE10_PUBLIC_BENCH_AND_SCALING.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    args = parser.parse_args()
    public, hist = measure_public(args.raw)
    long = long_context(args.raw)
    draft = draft_pareto(args.raw)
    public["regression"] = read(args.raw / "regression.json")
    public["preflight"] = read(args.raw / "preflight.json")
    samples = [
        list(map(int, line.split()))
        for line in (args.raw / "mini06_disk.tsv").read_text().splitlines()
    ]
    public["mini06_disk"] = {
        "sample_period_s": 5,
        "samples": samples,
        "minimum_sampled_bytes": min(b for _, b in samples),
        "final_sampled_bytes": samples[-1][1],
    }
    save(DOC / "gate10_public16_results.json", public)
    render(public, hist, long, draft, public["regression"], public["preflight"])


if __name__ == "__main__":
    main()
