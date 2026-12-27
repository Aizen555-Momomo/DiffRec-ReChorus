# -*- coding: utf-8 -*-
"""Generate report figures from actual logs and the implemented noise schedule."""
import json
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.labelsize": 10.5,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
})
NAVY, ORANGE, GREEN, GREY, RED = "#1F4E79", "#D9732B", "#2E8B57", "#7F8C8D", "#B03A2E"
COLORS = {"DiffRec": NAVY, "BPR-MF": ORANGE, "LightGCN": GREEN, "MostPop": GREY}
LABELS = {"DiffRec": "DiffRec（本文）", "BPR-MF": "BPR-MF", "LightGCN": "LightGCN", "MostPop": "MostPop"}

summary = json.loads((RES / "summary.json").read_text(encoding="utf-8"))
curves = json.loads((RES / "curves.json").read_text(encoding="utf-8"))
by_name = {r["name"]: r for r in summary}
DATASETS = {"ml1m": "MovieLens-1M", "grocery": "Grocery and Gourmet Food"}
MODEL_KEYS = [
    ("DiffRec", "diffrec_{d}_t5"),
    ("BPR-MF", "bprmf_{d}"),
    ("LightGCN", "lightgcn_{d}"),
    ("MostPop", "pop_{d}"),
]

# 1. Validation trajectories on MovieLens-1M.
fig, ax = plt.subplots(figsize=(9.4, 4.65))
for label, template in MODEL_KEYS:
    key = template.format(d="ml1m")
    if key not in curves:
        continue
    rows = curves[key]
    xs = [r["epoch"] for r in rows]
    ys = [100 * r["dev"]["RECALL@20"] for r in rows]
    lw = 2.7 if label == "DiffRec" else 1.9
    ax.plot(xs, ys, label=LABELS[label], color=COLORS[label], linewidth=lw, marker="o" if label == "DiffRec" else None,
            markersize=3.2, markevery=3, zorder=4 if label == "DiffRec" else 2)
    if key in by_name and by_name[key].get("best_epoch"):
        be = by_name[key]["best_epoch"]
        if be in xs:
            ax.scatter([be], [ys[xs.index(be)]], s=45, facecolors="white", edgecolors=COLORS[label], linewidths=1.8, zorder=6)
            ax.annotate(f"最佳轮次 {be}\n{ys[xs.index(be)]:.2f}%", (be, ys[xs.index(be)]),
                        xytext=(7, -19 if label in ("DiffRec", "BPR-MF") else 8), textcoords="offset points",
                        fontsize=8, color=COLORS[label],
                        arrowprops=dict(arrowstyle="-", color=COLORS[label], lw=0.7, alpha=.65))
ax.set_xlabel("训练轮次（epoch）")
ax.set_ylabel("验证集 Recall@20（%）")
ax.set_title("MovieLens-1M：验证集 Recall@20 收敛轨迹", loc="left", fontweight="bold", color="#17365D", pad=9)
ax.grid(axis="y", alpha=.25, linewidth=.7)
ax.legend(frameon=False, loc="lower right", ncol=2, fontsize=9.4)
ax.set_xlim(left=0.5)
ax.set_ylim(bottom=0)
fig.tight_layout()
fig.savefig(OUT / "fig_training_curves.png", dpi=230, bbox_inches="tight")
plt.close(fig)

# 2. Test results: one panel per dataset × metric.
fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.4))
for ridx, (suffix, dataset_title) in enumerate(DATASETS.items()):
    for cidx, metric_name in enumerate(["RECALL@20", "NDCG@20"]):
        ax = axes[ridx, cidx]
        present = []
        for label, template in MODEL_KEYS:
            key = template.format(d=suffix)
            if key in by_name:
                present.append((label, 100 * by_name[key]["test"][metric_name]))
        labels = [p[0] for p in present]
        vals = [p[1] for p in present]
        bars = ax.bar(range(len(vals)), vals, color=[COLORS[x] for x in labels], width=.62, edgecolor="none", zorder=3)
        for bar, value in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, value + max(vals or [1]) * .025, f"{value:.2f}", ha="center", va="bottom", fontsize=9.2)
        ax.set_xticks(range(len(vals)), labels, rotation=0, fontsize=9)
        ax.set_ylim(0, max(vals or [1]) * 1.24)
        ax.set_title(f"{dataset_title}｜{metric_name}", loc="left", fontsize=11, fontweight="bold", color="#17365D")
        ax.set_ylabel("测试集得分（%）")
        ax.grid(axis="y", alpha=.22, linewidth=.7, zorder=0)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0f}"))
axes[0, 0].text(-.15, 1.14, "(a)" if False else "", transform=axes[0, 0].transAxes)
fig.suptitle("统一全排序协议下的测试集表现", x=.02, ha="left", fontsize=14, fontweight="bold", color="#17365D")
fig.tight_layout(rect=(0, 0, 1, .96), h_pad=1.8)
fig.savefig(OUT / "fig_test_bars.png", dpi=230, bbox_inches="tight")
plt.close(fig)

# 3. Implemented T=5 linear-variance schedules (mirrors DiffRec.py).
def schedule_for(noise_scale, noise_min=.0005, noise_max=.005, steps=5):
    variance = np.linspace(noise_scale * noise_min, noise_scale * noise_max, steps, dtype=np.float64)
    alpha_bar = 1.0 - variance
    betas = [1.0 - alpha_bar[0]]
    for i in range(1, steps):
        betas.append(min(1.0 - alpha_bar[i] / alpha_bar[i - 1], .999))
    betas = np.asarray(betas, dtype=np.float64)
    betas[0] = 1e-5  # beta_fixed=True, first step fixed as in the official implementation
    alpha = 1.0 - betas
    alpha_bar_c = np.cumprod(alpha)
    snr = alpha_bar_c / (1.0 - alpha_bar_c)
    snr_prev = np.concatenate([[np.inf], snr[:-1]])
    weights = np.concatenate([[1.0], snr_prev[1:] - snr[1:]])
    return betas, alpha_bar_c, weights

fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.15))
ts = np.arange(0, 6)
for ax, (scale, title) in zip(axes, [(.01, "MovieLens-1M（noise_scale=0.01）"), (.0001, "Grocery（noise_scale=0.0001）")]):
    betas, abar, weights = schedule_for(scale)
    abar_plot = np.concatenate([[1.0], abar])
    ax.plot(ts, abar_plot, marker="o", color=NAVY, lw=2.1, label="累计保留系数 ᾱₜ")
    ax.set_xticks(ts, ["0", "1", "2", "3", "4", "5"])
    ax.set_xlabel("扩散时间步 t")
    ax.set_ylabel("ᾱₜ", color=NAVY)
    ax.tick_params(axis="y", colors=NAVY)
    ax.set_ylim(min(abar_plot) - 3e-4, 1.00005)
    ax.grid(alpha=.22)
    ax2 = ax.twinx()
    ax2.plot(ts[:-1], weights, marker="s", ms=4.5, color=ORANGE, lw=1.7, label="信噪比权重 wₜ")
    ax2.set_yscale("log")
    ax2.set_ylabel("wₜ（对数轴）", color=ORANGE)
    ax2.tick_params(axis="y", colors=ORANGE)
    ax2.spines["top"].set_visible(False)
    ax.set_title(title, fontsize=10.7, fontweight="bold", color="#17365D", pad=9)
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [x.get_label() for x in lines], loc="center right", frameon=True, framealpha=.9, fontsize=8.4)
fig.suptitle("T=5：线性方差调度及重加权系数（按实际实现计算）", x=.02, ha="left", fontsize=13, fontweight="bold", color="#17365D")
fig.tight_layout(rect=(0, 0, 1, .95), w_pad=3.0)
fig.savefig(OUT / "fig_schedules.png", dpi=230, bbox_inches="tight")
plt.close(fig)

# 4. Seed variability and one-factor ablations (only when all runs are available).
rob_path = RES / "robustness.json"
if rob_path.exists():
    rob = json.loads(rob_path.read_text(encoding="utf-8"))
    seeds_ok = all(group.get("complete") for group in rob.get("seeds", {}).values())
    ablation_items = [
        (dataset, item)
        for dataset, group in rob.get("ablations", {}).items()
        for item in group["variants"]
        if item.get("complete", True)
    ]
    if seeds_ok and ablation_items:
        fig, axes = plt.subplots(1, 2, figsize=(10.7, 4.5), gridspec_kw={"width_ratios": [1, 1.32]})
        ax = axes[0]
        x = np.arange(2)
        width = .34
        for offset, metric, color, label in (
            (-width / 2, "RECALL@20", NAVY, "Recall@20"),
            (width / 2, "NDCG@20", ORANGE, "NDCG@20"),
        ):
            stats = [rob["seeds"][d]["metrics"][metric] for d in ("ml1m", "grocery")]
            means = [100 * s["mean"] for s in stats]
            stds = [100 * s["std"] for s in stats]
            ax.bar(x + offset, means, width, label=label, color=color, zorder=3)
            ax.errorbar(x + offset, means, yerr=stds, fmt="none", ecolor="#333333", capsize=3.2, lw=1.1, zorder=4)
            for xpos, mean, std in zip(x + offset, means, stds):
                ax.text(xpos, mean + std + 0.25, f"{mean:.2f}±{std:.2f}", ha="center", va="bottom", fontsize=8.2)
        ax.set_xticks(x, ["MovieLens-1M", "Grocery"])
        ax.set_ylim(0, max(100 * rob["seeds"][d]["metrics"]["RECALL@20"]["mean"] for d in ("ml1m", "grocery")) * 1.3)
        ax.set_ylabel("测试集得分（%，均值±样本标准差）")
        ax.set_title("(a) 三种子重复性（42/43/44）", loc="left", fontweight="bold", color="#17365D")
        ax.legend(frameon=False, fontsize=8.8, ncol=2, loc="upper right")
        ax.grid(axis="y", alpha=.22, linewidth=.7, zorder=0)

        ax = axes[1]
        labels, deltas, colors = [], [], []
        for dataset, item in ablation_items:
            dname = "ML-1M" if dataset == "ml1m" else "Grocery"
            labels.append(f"{dname} · {item['label']}")
            delta = item["delta_pp_vs_main"]["RECALL@20"]
            deltas.append(delta)
            colors.append(GREEN if delta >= 0 else RED)
        y = np.arange(len(labels))
        ax.barh(y, deltas, color=colors, height=.56, zorder=3)
        ax.axvline(0, color="#333333", lw=.9)
        ax.set_yticks(y, labels, fontsize=8.7)
        ax.invert_yaxis()
        span = max(1.0, max(abs(v) for v in deltas))
        ax.set_xlim(-span * 1.35, span * 1.35)
        for ypos, delta in zip(y, deltas):
            ax.text(delta + (span * .04 if delta >= 0 else -span * .04), ypos, f"{delta:+.2f}",
                    ha="left" if delta >= 0 else "right", va="center", fontsize=8.6)
        ax.set_xlabel("相对种子 42 主配置的测试 Recall@20 变化（百分点）")
        ax.set_title("(b) 单因素消融与噪声尺度敏感性", loc="left", fontweight="bold", color="#17365D")
        ax.grid(axis="x", alpha=.22, linewidth=.7, zorder=0)
        fig.suptitle("稳健性检验：多种子波动、重加权消融与噪声尺度", x=.02, ha="left", fontsize=13.5, fontweight="bold", color="#17365D")
        fig.tight_layout(rect=(0, 0, 1, .94), w_pad=3.0)
        fig.savefig(OUT / "fig_robustness.png", dpi=230, bbox_inches="tight")
        plt.close(fig)
    else:
        print("Robustness figure skipped: runs incomplete")

# 5. Reviewer-requested T and T-prime small sweep on MovieLens-1M (seed 42).
if rob_path.exists():
    sens = rob.get("sensitivity", {}).get("items", [])
    t_items = sorted((x for x in sens if x["factor"] == "T"), key=lambda x: x["value"])
    tp_items = sorted((x for x in sens if x["factor"] == "T_prime"), key=lambda x: x["value"])
    if t_items and tp_items:
        fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.15))
        for ax, items, xlabel, title in (
            (axes[0], t_items, "扩散总步数 T", "(a) 重新训练：T ∈ {2, 5, 10}"),
            (axes[1], tp_items, "暖启动前向步数 T′", "(b) 只改变推理：T′ ∈ {0, 1, 2}"),
        ):
            xs = [x["value"] for x in items]
            rs = [100 * x["test"]["RECALL@20"] for x in items]
            ns = [100 * x["test"]["NDCG@20"] for x in items]
            ax.plot(xs, rs, marker="o", color=NAVY, lw=2.0, label="Recall@20")
            ax.plot(xs, ns, marker="s", color=ORANGE, lw=2.0, label="NDCG@20")
            for x, r, n in zip(xs, rs, ns):
                ax.annotate(f"{r:.2f}", (x, r), xytext=(0, 7), textcoords="offset points",
                            ha="center", fontsize=8.3, color=NAVY)
                ax.annotate(f"{n:.2f}", (x, n), xytext=(0, -14), textcoords="offset points",
                            ha="center", fontsize=8.3, color=ORANGE)
            ax.set_xticks(xs, [str(x) for x in xs])
            ax.set_xlabel(xlabel)
            ax.set_ylabel("测试集得分（%）")
            ax.set_title(title, loc="left", fontsize=10.8, fontweight="bold", color="#17365D")
            ax.grid(axis="y", alpha=.22, linewidth=.7)
            ax.legend(frameon=False, fontsize=8.8, loc="best")
            lo = min(min(rs), min(ns))
            hi = max(max(rs), max(ns))
            ax.set_ylim(max(0, lo - 1.2), hi + 1.1)
        fig.suptitle("MovieLens-1M：T 与 T′ 的小范围敏感性（种子 42）", x=.02, ha="left",
                     fontsize=13, fontweight="bold", color="#17365D")
        fig.tight_layout(rect=(0, 0, 1, .94), w_pad=3.0)
        fig.savefig(OUT / "fig_sensitivity.png", dpi=230, bbox_inches="tight")
        plt.close(fig)

print("Created figures:", *(p.name for p in sorted(OUT.glob("*.png"))))
