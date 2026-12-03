"""Render the checked measurement summaries as the Gate 11 Markdown report."""
LABELS = {
    ("q8", "pp"): "q8 PP7", ("q8", "tp"): "q8 TP2×PP3",
    ("q8", "k4"): "q8 1+TP K4", ("q8", "k5"): "q8 1+TP K5",
    ("moe", "pp"): "35B-A3B PP7 无探针", ("moe", "profile"): "35B-A3B PP7 路由探针",
    ("moe", "k3"): "35B-A3B 1+6 K3", ("moe", "adaptive"): "35B-A3B 1+6 Adaptive-K",
}


def label(r):
    return LABELS[r["model"], r.get("mode", "pp")]


def stats(x, digits=3, interval=True):
    s = f'{x["mean"]:.{digits}f} ± {x["sample_sd"]:.{digits}f}'
    if interval and x.get("ci95"):
        a, b = x["ci95"]
        s += f" [{a:.{digits}f}, {b:.{digits}f}]"
    return s


def table(header, rows):
    def line(row):
        return "| " + " | ".join(map(str, row)) + " |"
    return "\n".join([line(header), line(["---"] * len(header)), *(line(row) for row in rows)])


def report(data, regression, disk):
    head, stock, traces, public, moe, quality, long, dvfs = data
    q = quality["summary"]
    k4 = traces["pairs"][0]["first_full_width_round"]
    speed = {r["mode"]: r["speedup_vs_model_pp7"] for r in public["per_dataset_and_mode"]
             if r["dataset"] == "all" and r["model"] == "moe"}
    mp = moe["pooled"]["metrics"]
    ov = public["moe_profiling_overhead_pct"]
    lines = []
    from statistics import median
    selected = next((x for x in dvfs["observer_calibration"]["candidates"] if x["stable"]), None)
    if selected:
        shifts = [abs(x["relative_delta"]) for x in selected["differences"]]
        observer_note = f'采样对照的绝对中位数偏移为 {100*median(shifts):.2f}%，各点最大偏移为 {100*max(shifts):.2f}%。'
    else:
        observer_note = "采样旁路比较未达到预定等效阈值。"

    initial = regression.get("initial_default_order")
    regression_note = ("默认顺序和使用前一冻结顺序的第一次重跑都在六目标测试上超时。"
                       "最终重跑沿用前一冻结顺序，将该测试置首，保留全量测试。" if initial else "")

    def add(*paragraphs):
        lines.extend(paragraphs)

    add(
        "# Gate 11 · MiniMesh 统计复核与论文冻结",
        "2026-11-26 · mini01–mini07 · Apple M4 / 16 GiB",
        "## 摘要",
        f'匹配 K=4 的首个满宽轮次从 {k4["off"]["wall_ms"]:.3f} ms 缩至 {k4["warm"]["wall_ms"]:.3f} ms，'
        f'墙钟压缩比 {k4["compression"]:.6f}×。Pub40-128 上，35B-A3B K3 及 Adaptive-K 相对无探针 PP7 '
        f'的解码速度分别为 {speed["k3"]:.3f}× 和 {speed["adaptive"]:.3f}×。q8 跨拓扑在 '
        f'{q["exact_prompts"]}/{q["prompts"]} 条提示上完全一致，逐位置相同数为 '
        f'{q["exact_token_positions"]:,}/{q["positions"]:,}。',
        "## A　旗舰重复试验与原生 MLX",
        "509 个输入 token，64 个 greedy 输出。每个 MiniMesh 样本独立启动各 rank，以同一模式预热完整提示和"
        "一个解码或验证短轮并清空 KV，然后计时。每块包含全部九种配置，块内按固定种子打散。"
        "解码吞吐分母为首末 token 间的 63 个续算 token。GPU 功率为七台 GPU 的解码窗总功率，J/tok 来自同窗积分。"
        "表内为均值 ± 样本 SD，方括号为双侧 t 95% CI。JSON 同时保留中位数、四分位数、极值和逐试次数据。",
        table(["配置", "保温", "TTFT ms", "解码 tok/s", "七机 GPU W", "GPU J/tok", "64/64 次数"],
              [[label(r), r["keepwarm"], stats(m["ttft_ms"],1), stats(m["decode_tps"]),
                stats(m["cluster_gpu_w"],2) if "cluster_gpu_w" in m else "—",
                stats(m["cluster_gpu_j_per_token"]) if "cluster_gpu_j_per_token" in m else "—",
                f'{r["exact_trials"]}/{r["trials"]}'] for r in head["configurations"] for m in [r["metrics"]]]),
        "MLX 0.32.2 / MLX-LM 0.32.0 在每种配置上用原版 ring、pipeline sharded_load 和 generate_step，"
        "一次 64-token 预热后计时五次。首末 token 由 rank 0 计时。RSS 为进程累计高水位，swap 为主机"
        "约 500 ms 间隔采样的最大值。末列为各轮与 MiniMesh 参考相同的 token 数。",
        table(["模型", "网络", "TTFT ms", "解码 tok/s", "RSS MiB", "swap MiB", "对 MiniMesh /64"],
              [[r["model"], r["fabric"], stats(m["ttft_ms"],1), stats(m["decode_tps"]),
                stats(m["peak_rss_to_date_mib"],1), stats(m["peak_host_swap_mib"],1),
                "、".join(str(x["parity_vs_minimesh"]) for x in r["timed_trials"])]
               for r in stock["configurations"] for m in [r["timed_stats"]]]),
    )
    relay = []
    for r in stock["configurations"]:
        if "relay" in r:
            i, s = r["relay"]["phases"]["bootstrap"], r["relay"]["timed_steady_total"]
            relay.append([r["fabric"], i["bytes_loopback_to_physical"], i["bytes_physical_to_loopback"],
                          s["bytes_loopback_to_physical"], s["bytes_physical_to_loopback"],
                          f'{i["tx_packets"]:,} / {i["rx_packets"]:,}', f'{s["tx_packets"]:,} / {s["rx_packets"]:,}'])
    add(
        "应用字节为成功转发的 TCP 载荷。包数为 mini03 的 Darwin TCP_CONNECTION_INFO 传输计数。初始化从物理连接建立"
        "到 rank 2 的原生 ring 初始化返回。稳态是五次从 rank 2 预填充前到生成流同步后的合计。首 token 的分界使用原版"
        "生成器首次 yield，库可能已提交下一步计算。预填充、解码、warmup、fence、重传、两侧进程 CPU 时间和峰 RSS 见原始记录。",
        table(["网络", "init 03→04 B", "init 04→03 B", "稳态 03→04 B", "稳态 04→03 B",
               "init TX/RX 包", "稳态 TX/RX 包"], relay),
        "[Darwin 计数器](https://github.com/apple-oss-distributions/xnu/blob/main/bsd/netinet/tcp_usrreq.c)"
        " · [旗舰数据](gate11_headline_10trials.json) · [原生 MLX 与中继](gate11_stock_5trials_relay.json)",
        "## B　同 K 的七 rank 对齐 trace",
        "墙钟从 rank 0 的 draft_propose 到 draft_commit 结束。主结果取首个满宽且候选、预测及交付 token 相同的协议步。"
        "验证包络使用六个目标 rank 的对齐事件。全请求解码吞吐比单列。",
        table(["K", "协议步", "off ms", "decode_only ms", "同轮压缩倍数", "解码吞吐比", "输出一致"],
              [[r["mode"], t["step"], f'{t["off"]["wall_ms"]:.6f}', f'{t["warm"]["wall_ms"]:.6f}',
                f'{t["compression"]:.9f}×', f'{r["decode_rate_ratio"]:.3f}×', f'{r["greedy_parity"]["equal"]}/64']
               for r in traces["pairs"] for t in [r["first_full_width_round"]]]),
        "[轮次对照与校时元数据](gate11_matched_trace_summary.json)",
        "## C　Pub40-128",
        "每类保留原四条，从固定上游版本用种子 42 选六条。MT-Bench 按写作、推理、抽取、STEM 和代码分层。"
        "CNN/DailyMail 在固定测试行段中筛选 500–900 token 的完整文章。每条均生成 128 个 token。"
        "q8 PP7 与 TP2×PP3 的性能表使用相邻的无 top-2 探针请求。带探针请求只在尾 rank 保存两个 ID 和 FP32 差值。"
        "解码加速比基于同一批提示的合计时间。",
    )
    for ds in [*public["dataset_sizes"], "all"]:
        r = [x for x in public["per_dataset_and_mode"] if x["dataset"] == ds]
        add(f'### {ds if ds != "all" else "40 条合计"}',
            table(["配置", "N", "TTFT ms", "解码 tok/s", "对同模型 PP7", "对非推测目标"],
                  [[label(x), x["n"], stats(x["metrics"]["ttft_ms"],1,False),
                    stats(x["metrics"]["decode_tps"],3,False),
                    f'{x["speedup_vs_model_pp7"]:.3f}×', f'{x["speedup_vs_target"]:.3f}×'] for x in r]))
    base = {}
    for r in public["raw_runs"]:
        if r["trial"] == 1 and (not r.get("record_top2") or r["mode"] not in ("pp", "tp")):
            base.setdefault(r["prompt_index"], {})[r["model"], r["mode"]] = r
    add(
        "### 40 条提示逐项数据",
        "下表各单元格依次为 TTFT（ms）和解码吞吐（tok/s）。完整试次和原始输出见 JSON。",
        table(["数据集", "提示 ID", "q8 PP7", "q8 TP", "q8 K4", "q8 K5", "35B PP7", "35B PP7 探针",
               "35B K3", "35B Adaptive-K"],
              [[modes["q8","pp"]["dataset"], modes["q8","pp"]["item_id"], *(
                  f'{modes[key]["metrics"]["ttft_ms"]:.1f} / {modes[key]["metrics"]["decode_tps"]:.3f}'
                  for key in LABELS)] for _, modes in sorted(base.items())]),
        "### 精确一致性与 MoE 路由",
        table(["测量", "128/128 的提示", "提示数"],
              [[label(x), x["exact_prompts"], x["compared_prompts"]] for x in public["within_target_parity"]]),
        f'35B-A3B 路由探针使 TTFT、解码时间和整段运行时间分别增加 {ov["ttft_s"]:.4f}%、{ov["decode_s"]:.4f}% '
        f'和 {ov["elapsed_s"]:.4f}%，解码吞吐下降 {ov["decode_throughput_loss"]:.4f}%。'
        '探针计数实际传入 switch_mlp 的 Top‑8 索引，并原样传递这些索引。'
        f'40 条按同层、同专家汇总后，预填充与解码 Gini 为 {mp["prefill_gini"]:.4f} / {mp["decode_gini"]:.4f}，'
        f'各自 Top‑16 覆盖为 {100*mp["prefill_top16"]:.2f}% / {100*mp["decode_top16"]:.2f}%。'
        f'预填充 Top‑16 在解码分派中的覆盖为 {100*mp["decode_mass_on_prefill_top16"]:.2f}%。',
        "### 提示内与提示间变异",
        "按每类前两条构成八条重复集，每提示三轮。请求运行时间为 TTFT 加解码时间。先求每提示样本 CV 再等权平均。"
        "调整 SD 从八条的三轮均值方差中扣除三分之一的平均提示内方差。"
        f'补测的 64 轮中有 {sum(r["parity"]["equal"] == 128 for r in public["repeat_output_parity"])} 轮'
        "和同提示、同配置的首轮输出完全一致。",
        table(["模式", "8 条三轮平均 CV", "40 条首轮 SD s", "8 条三轮均值 SD s", "8 条调整 SD s"],
              [[label(x), f'{m["within_prompt_mean_cv_pct"]:.3f}%',
                f'{m["across_prompt_sample_sd_first_trial_s"]:.4f}',
                f'{m["across_prompt_sample_sd_3trial_means_s"]:.4f}', f'{m["across_prompt_sd_mom_s"]:.4f}']
               for x in public["within_and_across_prompt_variance"] for m in [x["metrics"]["request_to_last_token_s"]]]),
        "### 跨拓扑首次分叉与任务质量",
        "首次分叉两侧共享同一前缀。逐位置相同数包含分叉后偶然相同的位置。任务评分仅使用首 EOS 前或 128-token "
        "窗口内的原文。GSM8K 仅从可辨识的最终答案格式取数。HumanEval 使用禁网络、禁写入、禁建子进程、"
        "限制执行时间的 macOS Seatbelt 沙箱运行上游测试。",
        table(["拓扑", "首次分叉 margin 中位数 / IQR / 最大值", "GSM8K 正确", "GSM8K 达上限无 EOS", "GSM8K 上限内无可提取终答", "HumanEval 功能通过"],
              [[m, " / ".join(f'{q["first_divergence_margins"][m].get(k,0):.6g}' for k in ("median","iqr","max"))
                if m in q["first_divergence_margins"] else "—",
                f'{q["gsm8k"][m]["counts"].get("True",0)}/10', f'{q["gsm8k"][m]["cap_without_eos"]}/10',
                f'{q["gsm8k"][m]["unresolved_at_cap"]}/10', f'{q["humaneval"][m].get("pass",0)}/10']
               for m in ("pp7","tp")]),
        f'探针开关配对 ID 的完全一致数为 {sum(x["parity"]["equal"]==128 for x in public["logit_capture_paired_audit"])}/'
        f'{len(public["logit_capture_paired_audit"])}。',
        "[Pub40 结果](gate11_public40_results.json) · [MoE 直方图](gate11_public40_moe_histograms.json)"
        " · [任务质量与分叉](gate11_cross_topology_quality.json)",
        "## D　2K–16K 长上下文",
        "相同提示和 microbatch 下相邻测量 GigE/TB4，每对交替顺序。比值为 TB4/GigE 算术均值之比，"
        "配对 Fieller 95% 区间纳入同对协方差。JSON 同时给出配对 log-t 区间和预填充、解码吞吐。",
        table(["模型", "输入", "MB", "N/fabric", "GigE TTFT ms", "TB4 TTFT ms", "TB4/GigE [95% CI]", "16/16 次数"],
              [[label(x), f'{x["input_tokens"]:,}', x["microbatch_size"], x["n"],
                stats(x["ready7"]["ttft_ms"],1,False), stats(x["tb7"]["ttft_ms"],1,False),
                f'{r["ratio_of_means"]:.5f} [{r["fieller_ci95"][0]:.5f}, {r["fieller_ci95"][1]:.5f}]'
                if r["fieller_ci95"] else f'{r["ratio_of_means"]:.5f} [无有限闭区间]',
                f'{x["parity_exact"]}/{x["parity_trials"]}'] for x in long["configurations"] for r in [x["tb4_over_gige"]]]),
        "[长上下文逐试次](gate11_long_context_multitrial.json)",
        "## E　M4 DVFS",
        f'macmon 配置 {dvfs["raw_runs"]["interval_ms"]} ms，mini02 / mini03 的实测采样间隔中位数为 '
        f'{dvfs["effective_interval_ms"]["mini02"]["median"]:.2f} / {dvfs["effective_interval_ms"]["mini03"]["median"]:.2f} ms。'
        f"{observer_note}设 1 ms 或 50 ms 的试探也产生约 100 ms 的采样周期。"
        "Cable #2 上的两机运行 q8 前 22 层、seq=512。每点每 lane 三次预热、30 次计时。频率用估计 GPU 活跃时间加权。"
        "样本窗跨越计算边界，实际瞬时 P-state 转折仍受采样分辨率约束。相关系数以 12 个标称空窗点的中位数计算。",
        table(["节点", "T", "保温", "零空窗 MHz", "零空窗 ms", "Pearson r", "Spearman ρ"],
              [[x["node"],x["rows"],"on" if x["active"] else "off", f'{x["frequency_baseline_mhz"]:.1f}',
                f'{x["latency_baseline_ms"]:.3f}', f'{x["pearson"]:.5f}' if x["pearson"] is not None else "—",
                f'{x["spearman"]:.5f}' if x["spearman"] is not None else "—"] for x in dvfs["correlations"]
               if x["scope"] == "forward_window_metrics"]),
        "JSON 保留所有点的总延迟中位数、p95、实际 idle、频率、GPU active residency、功率及旁路控制试验。"
        " [macmon](https://github.com/vladkens/macmon) · [DVFS 原始记录](gate11_dvfs_freq_sweep.json)",
        "## F　预检、回归与归档",
        "七台 wired limit 均为 12,800 MB。14 个 TB4 接口均 active、MTU 9000，49/49 个源地址绑定的 9000 字节 DF"
        " 探测成功。使用现有模型文件。公网下载为基准文本。",
        f'mini06 开始可用 {disk["start_bytes"]/2**30:.3f} GiB，观测最低 {disk["observed_min_bytes"]/2**30:.3f} GiB，'
        f'封版前 {disk["last_bytes"]/2**30:.3f} GiB。',
        f'MLX 全量 pytest -v 由 /tmp 中 pytest {regression["pytest_version"]} 执行，{regression["passed"]} 通过、'
        f'{regression["failed"]} 失败、{regression["skipped"]} 跳过。{regression_note}'
        "数据包清单记录冻结提交、标签对象和逐文件 SHA‑256。",
    )
    return "\n\n".join(lines) + "\n"
