# DiffRec × ReChorus：课程大作业算法复现

本仓库在 **ReChorus 2.0** 的通用 top-k 推荐框架中复现了 SIGIR 2023 论文
**Diffusion Recommender Model** 的主模型 **DiffRec**。仓库包含可训练源码、两份数据的统一
全排序评测、BPRMF / LightGCN / POP 基线、逐模块数值等价验证、原始日志、汇总结果与作业报告。

> 课程：机器学习理论；小组成员：24334077 梁嘉俊、24334147 杨皓程。
> 论文：Wenjie Wang, Yiyan Xu, Fuli Feng, Xinyu Lin, Xiangnan He, Tat-Seng Chua.
> *Diffusion Recommender Model*. SIGIR 2023.

## 1. 实现范围

- `src/models/general/DiffRec.py`：组合 `GaussianDiffusion` 与条件去噪网络 `DNN`，实现用户交互加噪、x₀ 预测、多重 embedding dropout、信噪比重加权与按损失重要性采样时间步。
- `src/models/general/LightGCN.py`：复用框架的 LightGCN 基线，将稀疏归一化邻接矩阵迁移到 CUDA。
- `src/helpers/DiffRecRunner.py`：稠密交互批次训练、AdamW 优化、验证选模、确定性逆向推理与统一的全排序测试。
- `src/helpers/KGReader.py`：从交互 CSV 补齐 0/1 用户—物品矩阵并缓存，不改数据划分。
- `src/helpers/BaseRunner.py`：对框架通用评测的 Recall 别名解析与 MostPop 预测 dtype 作了兼容修复。
- `scripts/`：批量实验登记与调度、日志汇总、稳健性统计、绘图、报告生成、打包校验与原论文代码的数值对照。

本次复现以 **DiffRec** 为对象，不包含论文中 L-DiffRec / T-DiffRec 等变体；主要设定为
`steps=5, mean_type=x0, noise_schedule=linear-var, reweight=True, sampling_steps=0, sampling_noise=False`。
除主种子 42 外，对 DiffRec 在两份数据上各补种子 43/44，并对 BPR-MF（两数据集）及
Grocery LightGCN 补种子 43/44；另做单因素重加权、噪声尺度、T 与 T′ 检查、逐用户配对检验，
并对 MovieLens-1M 调参 LightGCN 的热启动续训作收敛性检查。配置分别登记在
`results/configs.json` 的 `diffrec`、`baselines`、`ablations` 与 `sensitivity` 套件中。
“数值等价”仅指固定随机种子后的高斯扩散/
训练损失张量，不是论文报告指标或端到端训练曲线的等同。完整协议、公式与限制见
[作业报告](作业报告_DiffRec复现.docx)，升级后的结果见 [复现结果](RESULTS.md)。

## 2. 环境与复现

在 Windows 11 + Python 3.13 + PyTorch 2.11.0（CUDA 12.8 wheel）+ NVIDIA GeForce RTX 4070 上完成正式实验。
运行代码需要的依赖见 `requirements.txt`；若需 GPU，请先从
<https://download.pytorch.org/whl/cu128> 安装对应 PyTorch，再安装其余依赖。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 运行全部已登记实验（串行，避免全排序评测同时占用内存；耗时较长）
# 如需复跑升级阶段，可分别用 --suite ablations 和 --suite sensitivity
.\.venv\Scripts\python.exe scripts\run_experiments.py --suite all

# 只运行某一个实验；可逗号分隔多个名称
.\.venv\Scripts\python.exe scripts\run_experiments.py --suite all --only diffrec_ml1m_t5,pop_ml1m

# 只补多随机种子/消融（其余主实验已完成时）
.\.venv\Scripts\python.exe scripts\run_experiments.py --suite ablations

# 从（可追加的）日志读取每个实验最后一段正式运行，生成 results.csv / summary.json
.\.venv\Scripts\python.exe scripts\summarize_results.py

# 汇总多种子的均值/样本标准差、消融与 T/T′ 检查，生成 results/robustness.json
.\.venv\Scripts\python.exe scripts\analyze_robustness.py

# 导出种子 42 的逐用户 Recall/NDCG（用于配对检验），再生成 results/user_significance.json
.\.venv\Scripts\python.exe scripts\export_per_user_metrics.py
.\.venv\Scripts\python.exe scripts\analyze_user_significance.py

# 重新生成全部曲线、稳健性与敏感性图（先完成上面的汇总）
.\.venv\Scripts\python.exe scripts\make_figures.py

# 从汇总自动生成 RESULTS.md（便于核对表格与原始数字）
.\.venv\Scripts\python.exe scripts\build_results_md.py

# 与原版 GaussianDiffusion 做逐张量 float32 数值对照
.\.venv\Scripts\python.exe scripts\verify_equivalence.py
```

实验名称、命令行参数、数据集与套件登记在 `results/configs.json`。命令均使用相对路径，
因此 `run_experiments.py` 会从 `src/` 启动 ReChorus 的 `main.py`。正式日志放在
`results/logs/`，标准输出/错误在 `results/console/`。日志在重跑时追加，汇总器只解析最后一
个 `BEGIN` 段，防止早期调试结果混入；清理后用 `--only` 重跑也会重新汇总已有日志。

报告生成依赖 `python-docx` 与 `Pillow`，读取 `summary.json`、`robustness.json` 与
`user_significance.json` 后写入 DOCX。9 个编号公式由 `report/render_equations.py` 用
matplotlib 的 STIX 字体以 360 DPI 渲染成图，构建时按正文宽度居中插入；仓库已包含渲染好的
PNG，通常无需重跑。PDF 由 Word/LibreOffice 从 DOCX 导出。在解压后的仓库根目录运行：

```powershell
python report\render_equations.py   # 仅修改公式或重建公式图时需要 matplotlib
python report\build_report.py
```

如需重建提交压缩包，运行 `python scripts\package_submission.py`。脚本会在作业根目录生成
`理论课期末作业-20-梁嘉俊-24334077-杨皓程-24334147.zip`，并检查必须项、损坏成员、
禁止入包的大文件与数据集目录；它还会生成 SHA-256 校验值。本复现的公开仓库为
<https://github.com/Aizen555-Momomo/DiffRec-ReChorus>，报告封面已写入并超链接到该地址。

## 3. 数据与评测

`data/MovieLens_1M/` 和 `data/Grocery_and_Gourmet_Food/` 来自大作业提供的 ReChorus 数据包
（按要求不放入提交 ZIP；复现前请从课程数据包恢复到同名目录）：
MovieLens-1M 为 6040 用户、3707 物品、988129 条训练交互；Grocery 的统计由 `summary.json`
自动计算并写入报告。CSV 是数据权威来源；`BaseReader.pkl` 是可由 `KGReader` 重建的缓存，源码
压缩包未携带它。

对两种数据集、全部模型统一：

1. 以 ReChorus `BaseRunner` 的训练/验证负采样目标训练，模型选择使用 `dev RECALL@20`。
2. 最终测试使用 ReChorus 的 **target-first 全排序协议**：列 0 保留当前 query 目标分数，
   其余列覆盖全物品目录；屏蔽训练历史以及该用户除当前目标外的全部留出正例（`residual_clicked_set`），
   并静音列 0 对应的原始目标列以防重复计分。DiffRec 与 BPR-MF/LightGCN 因此观察到同样的候选掩码。
   这是本作业跨模型的统一协议，与论文或原仓库的采样评测及原始预处理并不逐项一致，故不能把
   表中的差异直接解释为论文指标的精确复刻。
3. 报告 Recall@K、NDCG@K（K=10,20），表格主列为测试 Recall@20 / NDCG@20。
4. 主表为随机种子 42；DiffRec、BPR-MF（两数据集）与 Grocery LightGCN 另运行种子 43/44，并报告
   均值与样本标准差；MovieLens-1M 调参 LightGCN 仍为单个种子。使用验证集主指标早停并选择最优
   checkpoint；正式日志输出最佳 epoch 后的 test 指标。POP 不训练。

正式汇总在 `results/results.csv`、`results/summary.json`，稳健性、消融、敏感性与续训聚合在
`results/robustness.json`，逐用户检验在 `results/user_significance.json`，曲线在
`results/curves.json`。可读的结果表与解读见 [RESULTS.md](RESULTS.md)。
原始训练日志是 `results/logs/*.log`；种子 42 的逐用户指标导出在 `results/per_user/*.npz`
（可由 `scripts/export_per_user_metrics.py` 从官方 checkpoint 重建）。`results/verification.json` 记录 232 个张量/标量检查
（最大绝对误差应显示为 0.0，float32、容差 1e-6）。`reference/` 下保留了未经修改的参考
`gaussian_diffusion.py`（仅用于对照，不是本实现的运行依赖），来源为本作业提供的
DiffRec-main 压缩包，校验值见 `reference/README.md`。

为控制提交包体积并遵守作业要求，压缩包保留源码、报告、配置、汇总 JSON/CSV、验证结果、逐轮
小日志、控制台输出与绘图脚本，但不含课程数据集 `data/MovieLens_1M/`、
`data/Grocery_and_Gourmet_Food/` 与 `data/MIND_Large/`（包括 train/dev/test CSV、物品元数据
和缓存），也不含 `results/checkpoints/`（训练所得权重）、`results/logs/*/rec-*.csv`
（全量逐用户重采样输出）和调试目录 `work_test/`、`__pycache__/`。训练所得权重及逐用户重采样
输出可由上述命令重新生成；复现前请从课程提供的 ReChorus 数据包恢复相应数据目录。

## 4. 主要实测结果

以下均为**测试集**分数（%），四位小数与全部指标见 [RESULTS.md](RESULTS.md) 或报告。
所有方法使用同一全排序评测口径；DiffRec 使用 T=5、信噪比重加权，并以验证集 RECALL@20 选模。

| 数据集 | 模型 | R@10 | R@20 | N@10 | N@20 | 最佳轮次 |
|---|---|---:|---:|---:|---:|---:|
| MovieLens-1M | **DiffRec（本文）** | **8.99** | **15.36** | **4.41** | **6.01** | 32 |
| MovieLens-1M | BPR-MF | 7.83 | 14.42 | 3.90 | 5.55 | 56 |
| MovieLens-1M | LightGCN（验证集调参） | 7.98 | 14.32 | 4.10 | 5.68 | 199 |
| MovieLens-1M | MostPop | 3.69 | 6.80 | 1.80 | 2.58 | — |
| Grocery & Gourmet Food | DiffRec（本文） | 3.54 | 5.29 | 1.96 | 2.40 | 7 |
| Grocery & Gourmet Food | **BPR-MF** | **3.77** | **6.01** | **2.02** | **2.58** | 52 |
| Grocery & Gourmet Food | LightGCN | 3.73 | 5.86 | 1.75 | 2.28 | 15 |
| Grocery & Gourmet Food | MostPop | 0.76 | 1.39 | 0.39 | 0.55 | — |

在较稠密的 MovieLens-1M 主种子下，DiffRec 四项指标均为最高。更强的 LightGCN 配置仅依验证集
将验证 Recall@20 从 0.0733 提高到 0.1545，测试 Recall@20 仍低于 DiffRec；该配置只运行一个种子，
记录保留于 `results/logs/lightgcn_ml1m.log`。在更稀疏的 Grocery 主种子下，BPR-MF 四项最高，
DiffRec 的 Recall@20 低于 BPR-MF 与 LightGCN，NDCG@20 高于 LightGCN。

为检查该强基线是否只是训练不足，我们从 LightGCN 原最佳轮次热启动，再训练 100 轮（种子 42，
验证集重新选轮次为续训第 47 轮）。验证 Recall@20 从 15.45% 提高到 15.91%，测试
Recall@20/NDCG@20 从 14.32%/5.68% 提高到 **15.07%/5.87%**（+0.75/+0.19 个百分点）。
续训缩小了差距，但测试两项仍略低于同表 DiffRec 的 15.36%/6.01%。这是**多花预算的单轨迹检查**，
不能并入三种子均值或当作第四种子；它说明基线的强度依赖预算，主表结论应明确限定在各自登记的预算下。

**三种子复核限定了上述结论。** MovieLens-1M 上 DiffRec 的 R@20/N@20 重复均值高于 BPR-MF；
但 Grocery 上 BPR-MF 的 R@20/N@20 均值及 LightGCN 的 R@20 均值均反超 DiffRec，LightGCN 的
NDCG@20 均值则略低、差异不稳。因此结果不支持“扩散模型普遍优于判别模型”，也不能称 DiffRec
在稀疏集上有稳定优势。这些数值不是原论文表格的逐项复制，限制见报告第 4、5 节。

### 4.1 重复性与单因素消融

种子 42/43/44 只改变随机种子，数据划分、结构与预算不变；标准差为样本标准差（分母 n−1）。

| 数据集 | Recall@20 | NDCG@20 |
|---|---:|---:|
| MovieLens-1M | 15.26 ± 0.35 pp | 6.02 ± 0.02 pp |
| Grocery & Gourmet Food | 5.31 ± 0.13 pp | 2.37 ± 0.07 pp |

强基线也按同预算补至种子 42/43/44（MovieLens-1M 调参 LightGCN 单次约 2.6 小时，另做 1.3 小时续训，
仍只有一种子）。
下表为测试均值±样本标准差；Δ=DiffRec−对照（正数表示 DiffRec 更高），名义 p 为未校正双侧配对 t
检验（n=3、df=2），只作探索，不能据此宣布显著。逐种子分数与计算说明见 [RESULTS.md](RESULTS.md) 第 3 节。

| 数据集 | 对照 | R@20 | N@20 | ΔR@20/pp | p(R) | ΔN@20/pp | p(N) |
|---|---|---:|---:|---:|---:|---:|---:|
| MovieLens-1M | BPR-MF | 13.91% ± 0.45 pp | 5.40% ± 0.13 pp | +1.36 | 0.04571 | +0.62 | 0.01724 |
| Grocery & Gourmet Food | BPR-MF | 5.95% ± 0.08 pp | 2.55% ± 0.04 pp | −0.64 | 0.00677 | −0.18 | 0.02103 |
| Grocery & Gourmet Food | LightGCN | 5.96% ± 0.12 pp | 2.32% ± 0.04 pp | −0.65 | 0.00501 | +0.05 | 0.4226 |

下表是种子 42 的单因素消融，差值相对同数据集主配置（正数表示优于主配置）：

| 数据集 | 设定 | R@20 | ΔR/pp | N@20 | ΔN/pp |
|---|---|---:|---:|---:|---:|
| MovieLens-1M | 主配置 | 15.36% | — | 6.01% | — |
| MovieLens-1M | 关闭重加权 | 15.36% | +0.00 | 6.06% | +0.05 |
| MovieLens-1M | noise_scale=0.001 | 15.68% | +0.32 | 6.22% | +0.21 |
| MovieLens-1M | noise_scale=0.1 | 14.64% | −0.72 | 5.75% | −0.26 |
| Grocery & Gourmet Food | 主配置 | 5.29% | — | 2.40% | — |
| Grocery & Gourmet Food | 关闭重加权 | 5.27% | −0.02 | 2.36% | −0.04 |
| Grocery & Gourmet Food | noise_scale=0.001 | 5.35% | +0.06 | 2.40% | +0.00 |
| Grocery & Gourmet Food | noise_scale=0.01 | 5.54% | +0.25 | 2.39% | −0.01 |

重加权在固定种子/预算下没有可测收益；MovieLens-1M 的噪声尺度呈非单调关系，0.001 的
弱噪声最好，增大到 0.1 会明显降分，而 Grocery 在两个较小尺度上 Recall@20 略增。
这些是**单种子单因素**检查，不据此事后替换主配置，也不宣称统计显著。基线复核表明，MovieLens-1M
上 DiffRec 的重复均值高于 BPR-MF，但 Grocery 上 BPR-MF 两项指标及 LightGCN 的 Recall 均值反超；
因此不再保留“稀疏集全面占优”的表述。三对配对样本只提供探索性名义 p，不能替代足够重复或校正后的
显著性检验；证据边界见报告第 4、5 节。

## 5. 目录

```text
DiffRec-ReChorus/
├─ src/                  # ReChorus 源码 + DiffRec / GaussianDiffusion / Runner
├─ data/                 # 两份数据的 train/dev/test CSV（其他数据目录为上游示例）
├─ scripts/              # 实验、汇总、绘图、报告、数值验证脚本
├─ report/build_report.py# 从正式结果生成 DOCX 的脚本（含版式与编号公式）
├─ report/render_equations.py # 渲染 360 DPI STIX 公式图
├─ reference/            # 原版 GaussianDiffusion（数值对照）
├─ results/              # configs、日志、汇总、曲线、验证与 checkpoint
├─ 作业报告_DiffRec复现.docx
├─ 作业报告_DiffRec复现.pdf
└─ requirements.txt
```

建议先读报告第 2 节的模型与推导、第 3 节的结果讨论，再按本文件复现。如报告数值与
`results/results.csv` 有差异，以本仓库最终的 CSV/日志为准并重新运行 `report/build_report.py`。

## 6. 上游与引用

- 上游推荐框架：[THUwangcy/ReChorus](https://github.com/THUwangcy/ReChorus)，本仓库保留其 MIT `LICENSE`，原说明存档为 `README_RECHORUS.md`。
- 论文与参考实现：[Diffusion Recommender Model (SIGIR 2023)](https://arxiv.org/abs/2304.04971)，作者公开代码 DiffRec-main（本作业提供）。
