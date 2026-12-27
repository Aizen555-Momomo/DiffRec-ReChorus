# DiffRec × ReChorus 复现结果

本文件由 `scripts/build_results_md.py` 从 `results/summary.json`、`robustness.json`、
`user_significance.json` 生成，是 [README.md](README.md) 与作业报告的机器可复核结果索引。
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
调参后的 MovieLens-1M LightGCN 单次约 158 分钟；另做热启动续训检查，见第 6 节。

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

完整三种子组的均值、样本标准差，以及相对 DiffRec 的均值差（DiffRec 减基线；正数表示 DiffRec 更高）：

| 数据集 | 对照 | R@20 均值±标准差 | N@20 均值±标准差 | ΔR@20/pp | ΔN@20/pp |
|---|---|---:|---:|---:|---:|
| MovieLens-1M | BPR-MF | 13.91% ± 0.45 pp | 5.40% ± 0.13 pp | +1.36 | +0.62 |
| Grocery | BPR-MF | 5.95% ± 0.08 pp | 2.55% ± 0.04 pp | -0.64 | -0.18 |
| Grocery | LightGCN | 5.96% ± 0.12 pp | 2.32% ± 0.04 pp | -0.65 | +0.05 |

注：n=3 的三种子标准差只描述训练波动，**不再用 n=3 计算 p 值**。显著性证据来自下节的用户级配对检验。

## 4. 用户级配对检验（主种子 42）

Recall@20 在此二值留出协议下等价于逐用户 Hit@20（每个用户只有一个测试目标）。
对其用精确双侧 McNemar 检验；NDCG@20 是连续分数，用双侧 Wilcoxon 符号秩检验。
主分析预先指定种子 42；种子 43/44 仅作重复证据，不把三个种子池化为更多独立用户。
Holm 校正覆盖三个对照×两个指标的六个主种子检验。

| 数据集 | 对照 | 用户数 | ΔR/pp(42) | McNemar p | Holm p | ΔN/pp(42) | Wilcoxon p | Holm p |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| MovieLens-1M | BPR-MF | 6040 | +0.94 | 0.0269 | 0.0807 | +0.46 | 0.0069 | 0.0295 |
| Grocery | BPR-MF | 14681 | -0.72 | 0.0002 | 0.0014 | -0.18 | 0.0588 | 0.1177 |
| Grocery | LightGCN | 14681 | -0.57 | 0.0059 | 0.0295 | +0.11 | 0.5917 | 0.5917 |

逐种子原始结果（未作多重校正的探索性重复）：

| 数据集 | 对照 | 种子 | ΔR/pp | McNemar p | ΔN/pp | Wilcoxon p | 方向一致 |
|---|---|---:|---:|---:|---:|---:|---|
| MovieLens-1M | BPR-MF | 42 | +0.94 | 0.0269 | +0.46 | 0.0069 | 同号 |
| MovieLens-1M | BPR-MF | 43 | +1.94 | <0.0001 | +0.68 | <0.0001 | 同号 |
| MovieLens-1M | BPR-MF | 44 | +1.19 | 0.0039 | +0.73 | <0.0001 | 同号 |
| Grocery | BPR-MF | 42 | -0.72 | 0.0002 | -0.18 | 0.0588 | 同号 |
| Grocery | BPR-MF | 43 | -0.54 | 0.0081 | -0.13 | 0.1165 | 同号 |
| Grocery | BPR-MF | 44 | -0.67 | 0.0007 | -0.23 | 0.0847 | 同号 |
| Grocery | LightGCN | 42 | -0.57 | 0.0059 | +0.11 | 0.5917 | 异号 |
| Grocery | LightGCN | 43 | -0.65 | 0.0021 | +0.05 | 0.8779 | 异号 |
| Grocery | LightGCN | 44 | -0.74 | 0.0003 | -0.04 | 0.4262 | 同号 |

## 5. 单因素消融与噪声尺度敏感性（种子 42）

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

## 6. T 与 T′ 小扫描、LightGCN 续训

T 改变前向加噪步数，需重新训练；T′ 只改变确定性逆向链的暖启动，复用 T=5 种子 42 检查点。
两项目标均只做小范围检查，不是完整网格搜索，也不事后替换主配置。

| 因素 | 取值 | 运行 | 类型 | 最佳轮次 | Dev R@20 | Test R@20 | Test N@20 | ΔR/pp | ΔN/pp |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| T | 2 | `diffrec_ml1m_t2` | 重训 | 24 | 16.90% | 15.41% | 6.08% | +0.05 | +0.07 |
| T | 5 | `diffrec_ml1m_t5` | 只推理 | 32 | 16.74% | 15.36% | 6.01% | +0.00 | +0.00 |
| T | 10 | `diffrec_ml1m_t10` | 重训 | 26 | 16.66% | 14.69% | 5.82% | -0.67 | -0.19 |
| T_prime | 0 | `diffrec_ml1m_t5` | 只推理 | 32 | 16.74% | 15.36% | 6.01% | +0.00 | +0.00 |
| T_prime | 1 | `diffrec_ml1m_t5_sampling1` | 只推理 | — | 16.72% | 15.40% | 6.02% | +0.04 | +0.01 |
| T_prime | 2 | `diffrec_ml1m_t5_sampling2` | 只推理 | — | 16.67% | 15.38% | 6.01% | +0.02 | +0.00 |

MovieLens-1M 调参 LightGCN：从第 200 轮的最佳验证检查点（第 199 轮）热启动、重建优化器后再训练 100 轮。
这是收敛预算检查，不是第四种子的主比较。

- 原 200 轮：Dev R@20 15.45%，Test R@20/N@20 14.32%/5.68%。
- 热启动续训阶段：Dev R@20 15.91%，Test R@20/N@20 15.07%/5.87%。
- 测试变化：ΔR@20 +0.75 pp，ΔN@20 +0.19 pp。

## 7. 怎样读这些数字

- 种子标准差描述的是重新初始化、重新抽噪声时的波动；用户级 p 值描述的是同一批评测用户上两模型配对差异的稳定性。两者回答不同问题，不能互相替代。
- 用户级 p 值很大程度由 n=6040/14681 驱动，显著不等于实际差距大；应同时看 Δpp、置信区间、命中变化方向和三种子重复性。
- 消融与 T/T′ 为子种子单因素检查，不等价于完整超参数网格；T/T′ 的小范围点估计不作普遍最优声明。
- `robustness.json`、`user_significance.json` 与 `per_user/*.npz` 保留原始值或逐用户结果；报告 DOCX/PDF、图表和本文件由同一批日志生成。

## 8. 复算

```powershell
.\.venv\Scripts\python.exe scripts\run_experiments.py --suite ablations
.\.venv\Scripts\python.exe scripts\run_experiments.py --suite sensitivity
.\.venv\Scripts\python.exe scripts\summarize_results.py
.\.venv\Scripts\python.exe scripts\analyze_robustness.py
.\.venv\Scripts\python.exe scripts\export_per_user_metrics.py
.\.venv\Scripts\python.exe scripts\analyze_user_significance.py
.\.venv\Scripts\python.exe scripts\make_figures.py
.\.venv\Scripts\python.exe scripts\build_results_md.py
```
