# -*- coding: UTF-8 -*-
"""Render the measured results in summary.json / robustness.json as RESULTS.md."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
summary = json.loads((RES / "summary.json").read_text(encoding="utf-8"))
rob = json.loads((RES / "robustness.json").read_text(encoding="utf-8"))
by_name = {row["name"]: row for row in summary}
METRICS = ["RECALL@10", "RECALL@20", "NDCG@10", "NDCG@20"]


def p(value):
    return f"{100 * value:.2f}%"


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
    "本文件由 `scripts/build_results_md.py` 从 `results/summary.json` 与 `results/robustness.json` 生成，",
    "是 [README.md](README.md) 与作业报告的机器可复核结果索引。所有数值的单位均为百分数；`pp` 表示百分点。",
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
    "## 3. 单因素消融与噪声尺度敏感性（种子 42）",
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
        delta = item["delta_pp_vs_main"]
        lines.append(
            f"| {label} | {item['label']} | {item['best_epoch']} | {p(item['test']['RECALL@20'])} | "
            f"{p(item['test']['NDCG@20'])} | {delta['RECALL@20']:+.2f} | {delta['NDCG@20']:+.2f} |"
        )

lines += [
    "",
    "## 4. 怎样读这些数字",
    "",
    "- 单种子比较只能回答“在这个固定划分与初始化下谁更好”；三种子行给出 DiffRec 自身的经验波动，",
    "  但对照基线每个数据集仍只运行种子 42，不能据此宣称统计显著。",
    "- 消融是单因素、单种子的因果方向检查，不等价于多种子显著性检验或完整超参数网格。",
    "- `robustness.json` 保留全部种子原始值与差值；报告 DOCX/PDF、`summary.json`、CSV 和本文件由同一批",
    "  日志生成，若手改过报告需重新运行报告脚本而非直接改表格。",
    "",
    "## 5. 复算",
    "",
    "```powershell",
    ".\\.venv\\Scripts\\python.exe scripts\\run_experiments.py --suite ablations",
    ".\\.venv\\Scripts\\python.exe scripts\\summarize_results.py",
    ".\\.venv\\Scripts\\python.exe scripts\\analyze_robustness.py",
    ".\\.venv\\Scripts\\python.exe scripts\\make_figures.py",
    ".\\.venv\\Scripts\\python.exe scripts\\build_results_md.py",
    "```",
    "",
]
(ROOT / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
print("Wrote", ROOT / "RESULTS.md")
