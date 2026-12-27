# -*- coding: UTF-8 -*-
"""Render measured results in summary/robustness/user_significance as RESULTS.md."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
summary = json.loads((RES / "summary.json").read_text(encoding="utf-8"))
rob = json.loads((RES / "robustness.json").read_text(encoding="utf-8"))
user_sig = json.loads((RES / "user_significance.json").read_text(encoding="utf-8"))
by_name = {row["name"]: row for row in summary}
METRICS = ["RECALL@10", "RECALL@20", "NDCG@10", "NDCG@20"]


def p(value):
    return f"{100 * value:.2f}%"


def pf(value):
    return "<0.0001" if value < 0.0001 else f"{value:.4f}"


def model_label(name):
    return {
        "bprmf": "BPR-MF",
        "lightgcn": "LightGCN",
        "pop": "MostPop",
        "diffrec": "DiffRec",
    }[name.split("_")[0]]


lines = [
    "# DiffRec × ReChorus 复现结果",
    "",
    "本文件由 `scripts/build_results_md.py` 从 `results/summary.json`、`robustness.json`、",
    "`user_significance.json` 生成，是 [README.md](README.md) 与作业报告的机器可复核结果索引。",
    "所有模型使用同一 ReChorus 全排序协议，论文原始预处理/采样评测不同，因此不能逐项对齐论文主表。",
    "",
    "## 1. 主结果（随机种子 42）",
    "",
    "| 数据集 | 模型 | R@10 | R@20 | N@10 | N@20 | 最佳轮次 |",
    "|---|---|---:|---:|---:|---:|---:|",
]
for dataset, key in (("MovieLens-1M", "ml1m"), ("Grocery & Gourmet Food", "grocery")):
    names = [
        ("DiffRec", "diffrec_" + key + "_t5"),
        ("BPR-MF", "bprmf_" + key),
        ("LightGCN", "lightgcn_" + key),
        ("MostPop", "pop_" + key),
    ]
    for label, name in names:
        rec = by_name[name]
        lines.append(
            f"| {dataset} | {label} | "
            + " | ".join(p(rec["test"][m]) for m in METRICS)
            + f" | {rec['best_epoch'] if rec['best_epoch'] is not None else '—'} |"
        )

lines += [
    "",
    "注：最佳轮次按验证集 Recall@20 选择；表中不报告墙钟时间。LightGCN 的 MovieLens-1M 配置",
    "仅依据验证集调整为 `lr=0.001, l2=1e-8, batch=2048, epoch≤200, early_stop=30`；初始较弱配置的",
    "验证分数偏低，调参记录和最终值均保留。Grocery 的 LightGCN 配置未变。",
    "",
    "## 2. 三种子重复性（DiffRec）",
    "",
    "种子 42/43/44 使用完全相同的数据、结构和训练预算，只改变随机种子。标准差为样本标准差（分母 n−1）。",
    "",
    "| 数据集 | 指标 | 种子42 | 种子43 | 种子44 | 均值 | 标准差 |",
    "|---|---|---:|---:|---:|---:|---:|",
]
for dataset, label in (("ml1m", "MovieLens-1M"), ("grocery", "Grocery")):
    stats = rob["seeds"][dataset]["metrics"]
    for metric in ("RECALL@20", "NDCG@20"):
        item = stats[metric]
        vals = " | ".join(p(v) for v in item["values"])
        lines.append(
            f"| {label} | {metric} | {vals} | {p(item['mean'])} | {100 * item['std']:.2f} pp |"
        )

lines += [
    "",
    "## 3. 强基线同预算种子复核",
    "",
    "BPR-MF 在两个数据集上均补跑种子 43/44；Grocery 的 LightGCN 也补跑至三个种子。",
    "调参后的 MovieLens-1M LightGCN 单次约 158 分钟；另做热启动续训检查，见第 6 节。",
    "",
    "| 数据集 | 模型 | 种子 | R@20 | N@20 |",
    "|---|---|---:|---:|---:|",
]
for key, label in (("ml1m", "MovieLens-1M"), ("grocery", "Grocery")):
    for model, label_model in (("bprmf", "BPR-MF"), ("lightgcn", "LightGCN")):
        group = rob["baselines"][key][model]
        if not group["complete"]:
            continue
        for seed, run in zip((42, 43, 44), group["present"]):
            rec = by_name[run]
            lines.append(
                f"| {label} | {label_model} | {seed} | {p(rec['test']['RECALL@20'])} | {p(rec['test']['NDCG@20'])} |"
            )

lines += [
    "",
    "完整三种子组的均值、样本标准差，以及相对 DiffRec 的均值差（DiffRec 减基线；正数表示 DiffRec 更高）：",
    "",
    "| 数据集 | 对照 | R@20 均值±标准差 | N@20 均值±标准差 | ΔR@20/pp | ΔN@20/pp |",
    "|---|---|---:|---:|---:|---:|",
]
for key, label in (("ml1m", "MovieLens-1M"), ("grocery", "Grocery")):
    for model, label_model in (("bprmf", "BPR-MF"), ("lightgcn", "LightGCN")):
        group = rob["baselines"][key][model]
        if not group["complete"]:
            continue
        r = group["metrics"]["RECALL@20"]
        n = group["metrics"]["NDCG@20"]
        delta = group["mean_difference_pp_vs_diffrec"]
        lines.append(
            f"| {label} | {label_model} | {p(r['mean'])} ± {100*r['std']:.2f} pp | "
            f"{p(n['mean'])} ± {100*n['std']:.2f} pp | {delta['RECALL@20']:+.2f} | {delta['NDCG@20']:+.2f} |"
        )

lines += [
    "",
    "注：n=3 的三种子标准差只描述训练波动，**不再用 n=3 计算 p 值**。显著性证据来自下节的用户级配对检验。",
    "",
    "## 4. 用户级配对检验（主种子 42）",
    "",
    "Recall@20 在此二值留出协议下等价于逐用户 Hit@20（每个用户只有一个测试目标）。",
    "对其用精确双侧 McNemar 检验；NDCG@20 是连续分数，用双侧 Wilcoxon 符号秩检验。",
    "主分析预先指定种子 42；种子 43/44 仅作重复证据，不把三个种子池化为更多独立用户。",
    "Holm 校正覆盖三个对照×两个指标的六个主种子检验。",
    "",
    "| 数据集 | 对照 | 用户数 | ΔR/pp(42) | McNemar p | Holm p | ΔN/pp(42) | Wilcoxon p | Holm p |",
    "|---|---|---:|---:|---:|---:|---:|---:|---:|",
]
for key, label in (("ml1m", "MovieLens-1M"), ("grocery", "Grocery")):
    for model, label_model in (("bprmf", "BPR-MF"), ("lightgcn", "LightGCN")):
        comp = user_sig["comparisons"].get(key, {}).get(model)
        if not comp:
            continue
        r = comp["seeds"]["42"]["RECALL@20"]
        n = comp["seeds"]["42"]["NDCG@20"]
        lines.append(
            f"| {label} | {label_model} | {r['n_users']} | {r['mean_difference_pp']:+.2f} | "
            f"{pf(r['p_two_sided'])} | {pf(r['p_holm_six_primary'])} | {n['mean_difference_pp']:+.2f} | "
            f"{pf(n['p_two_sided'])} | {pf(n['p_holm_six_primary'])} |"
        )

lines += [
    "",
    "逐种子原始结果（未作多重校正的探索性重复）：",
    "",
    "| 数据集 | 对照 | 种子 | ΔR/pp | McNemar p | ΔN/pp | Wilcoxon p | 方向一致 |",
    "|---|---|---:|---:|---:|---:|---:|---|",
]
for key, label in (("ml1m", "MovieLens-1M"), ("grocery", "Grocery")):
    for model, label_model in (("bprmf", "BPR-MF"), ("lightgcn", "LightGCN")):
        comp = user_sig["comparisons"].get(key, {}).get(model)
        if not comp:
            continue
        for seed in ("42", "43", "44"):
            r = comp["seeds"][seed]["RECALL@20"]
            n = comp["seeds"][seed]["NDCG@20"]
            direction = "同号" if ((r["mean_difference"] >= 0) == (n["mean_difference"] >= 0)) else "异号"
            lines.append(
                f"| {label} | {label_model} | {seed} | {r['mean_difference_pp']:+.2f} | {pf(r['p_two_sided'])} | "
                f"{n['mean_difference_pp']:+.2f} | {pf(n['p_two_sided'])} | {direction} |"
            )

lines += [
    "",
    "## 5. 单因素消融与噪声尺度敏感性（种子 42）",
    "",
    "每个变体只改变主配置的一个因素；`reweight=0` 关闭信噪比重加权，仍保留 x₀ 预测与损失重要性采样；",
    "噪声行只改变 `noise_scale`。差值相对同数据集主结果，正数表示优于主配置。",
    "",
    "| 数据集 | 设定 | 最佳轮次 | R@20 | N@20 | ΔR@20/pp | ΔN@20/pp |",
    "|---|---|---:|---:|---:|---:|---:|",
]
for key, label in (("ml1m", "MovieLens-1M"), ("grocery", "Grocery")):
    group = rob["ablations"][key]
    main = by_name[group["main"]]
    lines.append(
        f"| {label} | 主配置 | {main['best_epoch']} | {p(main['test']['RECALL@20'])} | "
        f"{p(main['test']['NDCG@20'])} | — | — |"
    )
    for item in group["variants"]:
        if not item.get("complete", True):
            continue
        delta = item["delta_pp_vs_main"]
        lines.append(
            f"| {label} | {item['label']} | {item['best_epoch']} | {p(item['test']['RECALL@20'])} | "
            f"{p(item['test']['NDCG@20'])} | {delta['RECALL@20']:+.2f} | {delta['NDCG@20']:+.2f} |"
        )

lines += ["", "## 6. T 与 T′ 小扫描、LightGCN 续训", ""]
sens = rob.get("sensitivity", {}).get("items", [])
if sens:
    lines += [
        "T 改变前向加噪步数，需重新训练；T′ 只改变确定性逆向链的暖启动，复用 T=5 种子 42 检查点。",
        "两项目标均只做小范围检查，不是完整网格搜索，也不事后替换主配置。",
        "",
        "| 因素 | 取值 | 运行 | 类型 | 最佳轮次 | Dev R@20 | Test R@20 | Test N@20 | ΔR/pp | ΔN/pp |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for item in sens:
        lines.append(
            f"| {item['factor']} | {item['value']} | `{item['run']}` | "
            f"{'重训' if item['train'] else '只推理'} | {item['best_epoch'] if item['best_epoch'] is not None else '—'} | "
            f"{p(item['dev']['RECALL@20'])} | {p(item['test']['RECALL@20'])} | {p(item['test']['NDCG@20'])} | "
            f"{item['delta_pp_vs_main']['RECALL@20']:+.2f} | {item['delta_pp_vs_main']['NDCG@20']:+.2f} |"
        )
    lines.append("")
ext = rob.get("lightgcn_extension")
if ext:
    o, e = ext["original"], ext["extension"]
    lines += [
        "MovieLens-1M 调参 LightGCN：从第 200 轮的最佳验证检查点（第 199 轮）热启动、重建优化器后再训练 100 轮。",
        "这是收敛预算检查，不是第四种子的主比较。",
        "",
        f"- 原 200 轮：Dev R@20 {p(o['dev']['RECALL@20'])}，Test R@20/N@20 {p(o['test']['RECALL@20'])}/{p(o['test']['NDCG@20'])}。",
        f"- 热启动续训阶段：Dev R@20 {p(e['dev']['RECALL@20'])}，Test R@20/N@20 {p(e['test']['RECALL@20'])}/{p(e['test']['NDCG@20'])}。",
        f"- 测试变化：ΔR@20 {ext['delta_pp_vs_original']['RECALL@20']:+.2f} pp，ΔN@20 {ext['delta_pp_vs_original']['NDCG@20']:+.2f} pp。",
        "",
    ]

lines += [
    "## 7. 怎样读这些数字",
    "",
    "- 种子标准差描述的是重新初始化、重新抽噪声时的波动；用户级 p 值描述的是同一批评测用户上两模型配对差异的稳定性。两者回答不同问题，不能互相替代。",
    "- 用户级 p 值很大程度由 n=6040/14681 驱动，显著不等于实际差距大；应同时看 Δpp、置信区间、命中变化方向和三种子重复性。",
    "- 消融与 T/T′ 为子种子单因素检查，不等价于完整超参数网格；T/T′ 的小范围点估计不作普遍最优声明。",
    "- `robustness.json`、`user_significance.json` 与 `per_user/*.npz` 保留原始值或逐用户结果；报告 DOCX/PDF、图表和本文件由同一批日志生成。",
    "",
    "## 8. 复算",
    "",
    "```powershell",
    ".\\.venv\\Scripts\\python.exe scripts\\run_experiments.py --suite ablations",
    ".\\.venv\\Scripts\\python.exe scripts\\run_experiments.py --suite sensitivity",
    ".\\.venv\\Scripts\\python.exe scripts\\summarize_results.py",
    ".\\.venv\\Scripts\\python.exe scripts\\analyze_robustness.py",
    ".\\.venv\\Scripts\\python.exe scripts\\export_per_user_metrics.py",
    ".\\.venv\\Scripts\\python.exe scripts\\analyze_user_significance.py",
    ".\\.venv\\Scripts\\python.exe scripts\\make_figures.py",
    ".\\.venv\\Scripts\\python.exe scripts\\build_results_md.py",
    "```",
    "",
]
(ROOT / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
print("Wrote", ROOT / "RESULTS.md")
