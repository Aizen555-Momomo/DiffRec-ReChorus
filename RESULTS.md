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

## 3. 强基线同预算种子复核

BPR-MF 在两个数据集上均补跑种子 43/44；Grocery 的 LightGCN 也补跑至三个种子。
调参后的 MovieLens-1M LightGCN 单次约 2.6 小时，仍只有一个种子，未用缩短预算的版本冒充重复性证据。

| 数据集 | 模型 | 种子 | R@20 | N@20 |
|---|---|---:|---:|---:|
| MovieLens-1M | BPR-MF | 42 | 14.42% | 5.55% |
| MovieLens-1M | BPR-MF | 43 | 13.61% | 5.33% |
| MovieLens-1M | BPR-MF | 44 | 13.69% | 5.32% |
| Grocery | BPR-MF | 42 | 6.01% | 2.58% |
| Grocery | BPR-MF | 43 | 5.99% | 2.55% |
| Grocery | BPR-MF | 44 | 5.86% | 2.51% |
| Grocery | LightGCN | 42 | 5.86% | 2.28% |
| Grocery | LightGCN | 43 | 6.10% | 2.36% |
| Grocery | LightGCN | 44 | 5.93% | 2.33% |

完整三种子组的均值、样本标准差，以及相对 DiffRec 的同种子差值（DiffRec 减基线；正数表示 DiffRec 更高）：

| 数据集 | 对照 | R@20 均值±标准差 | N@20 均值±标准差 | ΔR@20/pp | 名义 p(R) | ΔN@20/pp | 名义 p(N) |
|---|---|---:|---:|---:|---:|---:|---:|
| MovieLens-1M | BPR-MF | 13.91% ± 0.45 pp | 5.40% ± 0.13 pp | +1.36 | 0.04571 | +0.62 | 0.01724 |
| Grocery | BPR-MF | 5.95% ± 0.08 pp | 2.55% ± 0.04 pp | -0.64 | 0.006767 | -0.18 | 0.02103 |
| Grocery | LightGCN | 5.96% ± 0.12 pp | 2.32% ± 0.04 pp | -0.65 | 0.005011 | +0.05 | 0.4226 |

注：表中 p 值为未做多重比较校正的双侧配对 t 检验（n=3、df=2），只作探索性描述，不能据此宣布显著；MovieLens-1M LightGCN 未完成三种子，故不列入配对检验。

## 4. 单因素消融与噪声尺度敏感性（种子 42）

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

## 5. 怎样读这些数字

- 三种子表同时给出 DiffRec 与三组可承受基线的经验波动。MovieLens-1M 上 DiffRec 的重复均值高于 BPR-MF；Grocery 上 BPR-MF 的 Recall/NDCG 均值及 LightGCN 的 Recall 均值反超；LightGCN 的 NDCG 均值差缩小为 +0.05 pp，名义 p=0.423，差异不稳。
- MovieLens-1M 的调参 LightGCN 仍只运行一次；各配对检验仅 n=3、未校正且功效很低，不能据此宣布统计显著。但复核结果已足以否定“DiffRec 在 Grocery 全面占优”，报告与 README 据此修订。
- 消融是单因素、单种子的因果方向检查，不等价于多种子显著性检验或完整超参数网格。
- `robustness.json` 保留全部种子原始值与差值；报告 DOCX/PDF、`summary.json`、CSV 和本文件由同一批
  日志生成，若手改过报告需重新运行报告脚本而非直接改表格。

## 6. 复算

```powershell
.\.venv\Scripts\python.exe scripts\run_experiments.py --suite ablations
.\.venv\Scripts\python.exe scripts\summarize_results.py
.\.venv\Scripts\python.exe scripts\analyze_robustness.py
.\.venv\Scripts\python.exe scripts\make_figures.py
.\.venv\Scripts\python.exe scripts\build_results_md.py
```
