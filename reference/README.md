# 原版参考模块（仅用于数值对照）

`gaussian_diffusion.py` 是作业提供的 `DiffRec-main.zip` 中
`DiffRec/models/gaussian_diffusion.py` 的**逐字节未修改副本**。它由
`scripts/verify_equivalence.py` 动态加载，与本仓库重新实现的
`src/models/gaussian_diffusion.py` 做 float32 逐张量对照；不参与正式训练和推理。

- 来源：SIGIR 2023 *Diffusion Recommender Model* 作者公开实现 `DiffRec-main`
- 原始位置：`DiffRec/models/gaussian_diffusion.py`
- SHA-256：`1EABA3A5F38577699759CFEAF1B6A458710F83DD7A3B6AA23F6DA9BD15F49C09`
- 未对原文件做任何改写；原实现的 `reweight=False` 边界缺陷仅作为鲁棒性测试记录，
  正式复现采用论文的 `reweight=True`。
