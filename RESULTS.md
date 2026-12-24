# DiffRec × ReChorus 复现结果

本文件由 `scripts/build_results_md.py` 从 `results/summary.json` 与 `results/robustness.json` 生成，
是 [README.md](README.md) 与作业报告的机器可复核结果索引。所有数值的单位均为百分数；`pp` 表示百分点。
所有模型使用同一 ReChorus 全排序协议，论文原始预处理/采样评测不同，因此不能逐项对齐论文主表。

## 1. 主结果（随机种子 42）

| 数据集 | 模型 | R@10 | R@20 | N@10 | N@20 | 最佳轮次 |
|---|---|---:|---:|---:|---:|---:|
| MovieLens-1M | DiffRec | 8.99% | 15.36% | 4.41% | 6.01% | 32 |
| MovieLens-1M | BPR-MF | 7.83% | 14.42% | 3.90% | 5.55% | 56 |
| MovieLens-1M | LightGCN | 7.98% | 14.32% | 4.10% | 5.68% | 199 |
| MovieLens-1M | MostPop | 3.69% | 6.80% | 1.80% | 2.58% | — |
| Grocery & Gourmet Food | DiffRec | 3.54% | 5.29% | 1.96% | 2.40% | 7 |
| Grocery & Gourmet Food | BPR-MF | 3.77% | 6.01% | 2.02% | 2.58% | 52 |
| Grocery & Gourmet Food | LightGCN | 3.73% | 5.86% | 1.75% | 2.28% | 15 |
| Grocery & Gourmet Food | MostPop | 0.76% | 1.39% | 0.39% | 0.55% | — |

注：最佳轮次按验证集 Recall@20 选择；表中不报告墙钟时间。LightGCN 的 MovieLens-1M 配置
仅依据验证集调整为 `lr=0.001, l2=1e-8, batch=2048, epoch≤200, early_stop=30`；初始较弱配置的
验证分数偏低，调参记录和最终值均保留。Grocery 的 LightGCN 配置未变。

## 2. 三种子重复性（DiffRec）

种子 42/43/44 使用完全相同的数据、结构和训练预算，只改变随机种子。标准差为样本标准差（分母 n−1）。

| 数据集 | 指标 | 种子42 | 种子43 | 种子44 | 均值 | 标准差 |
|---|---|---:|---:|---:|---:|---:|
| MovieLens-1M | RECALL@20 | 15.36% | 15.55% | 14.88% | 15.26% | 0.35 pp |
| MovieLens-1M | NDCG@20 | 6.01% | 6.01% | 6.05% | 6.02% | 0.02 pp |
| Grocery | RECALL@20 | 5.29% | 5.45% | 5.20% | 5.31% | 0.13 pp |
| Grocery | NDCG@20 | 2.40% | 2.42% | 2.29% | 2.37% | 0.07 pp |

## 3. 单因素消融与噪声尺度敏感性（种子 42）

每个变体只改变主配置的一个因素；`reweight=0` 关闭信噪比重加权，仍保留 x₀ 预测与损失重要性采样；
噪声行只改变 `noise_scale`。差值相对同数据集主结果，正数表示优于主配置。

| 数据集 | 设定 | 最佳轮次 | R@20 | N@20 | ΔR@20/pp | ΔN@20/pp |
|---|---|---:|---:|---:|---:|---:|
| MovieLens-1M | 主配置 | 32 | 15.36% | 6.01% | — | — |
| MovieLens-1M | reweight=0 | 30 | 15.36% | 6.06% | +0.00 | +0.05 |
| MovieLens-1M | noise_scale=0.001 | 32 | 15.68% | 6.22% | +0.32 | +0.21 |
| MovieLens-1M | noise_scale=0.1 | 24 | 14.64% | 5.75% | -0.72 | -0.26 |
| Grocery | 主配置 | 7 | 5.29% | 2.40% | — | — |
| Grocery | reweight=0 | 6 | 5.27% | 2.36% | -0.02 | -0.04 |
| Grocery | noise_scale=0.001 | 7 | 5.35% | 2.40% | +0.06 | +0.00 |
| Grocery | noise_scale=0.01 | 8 | 5.54% | 2.39% | +0.25 | -0.01 |

## 4. 怎样读这些数字

- 单种子比较只能回答“在这个固定划分与初始化下谁更好”；三种子行给出 DiffRec 自身的经验波动，
  但对照基线每个数据集仍只运行种子 42，不能据此宣称统计显著。
- 消融是单因素、单种子的因果方向检查，不等价于多种子显著性检验或完整超参数网格。
- `robustness.json` 保留全部种子原始值与差值；报告 DOCX/PDF、`summary.json`、CSV 和本文件由同一批
  日志生成，若手改过报告需重新运行报告脚本而非直接改表格。

## 5. 复算

```powershell
.\.venv\Scripts\python.exe scripts\run_experiments.py --suite ablations
.\.venv\Scripts\python.exe scripts\summarize_results.py
.\.venv\Scripts\python.exe scripts\analyze_robustness.py
.\.venv\Scripts\python.exe scripts\make_figures.py
.\.venv\Scripts\python.exe scripts\build_results_md.py
```
