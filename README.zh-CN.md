# S3-X + D2 缺失模态多标签情绪识别

本仓库包含三个底座 CARAT、LDDU、TAILOR 的实验代码。主实验使用 CMU-MOSEI 未对齐和对齐的 768 维文本特征，以及 M³ED 逐句七类数据。

## 最新冻结版本：OrigM1 + SharedRaw B10 M2 + Native-K N2

当前冻结主方法保持 M1（`OrigM1`）不变，升级并行上下文模块并简化 M3 解码器：

- **M1（`OrigM1`）**：48 维正则化 MCCA 跨组 Top-16 检索、Ridge 初始化线性重建、复用下游分类头及 kNN 标签投票。
- **M2（`SharedRaw B10`）**：基于原始模态特征与严格过去非重叠历史的并行上下文分支（`UnifiedCtxHeadMultiDim`），训练损失为 `BCE + 0.1 * MultiRank + 0.1 * PairCount`（[`m2_sharedraw_phase2/m2_models.py`](m2_sharedraw_phase2/m2_models.py)、[`m2_sharedraw_phase3/phase3_losses.py`](m2_sharedraw_phase3/phase3_losses.py)）。
- **M3（`Native-K N2`）**：移除 D1 数量匹配，保留原生每句标签数 `K_i = count(p_i > 0.25)`，仅用 1 个验证集标量 `alpha` 做保基数先验重排 `TopK(logit(p_i) - alpha * logit(pi), K_i)`（[`b10_native_calibration/`](b10_native_calibration/)）。

在官方九组设置（3 底座 × 3 协议、3 种子、6 种缺失模式）上，**`OrigM1 + B10 + N2`** 取得 **Micro 53.599 / Macro 35.314 / mAP 37.406 / Multi-F1 51.578 / TruePairs 584.2 / FalsePairs 3784.3**，相对历史正式版本 `P0+D2` 六项指标全部显著改善（`Micro +0.602*`、`Macro +1.637*`、`mAP +1.112*`、`Multi +0.901*`、`TruePairs +20.0*`、`FalsePairs -159.4*`）。

主要代码与锁档结果目录：
- 官方 2×2×2 模块消融、损失 2×2、历史 H0–H4 消融与 Holm 校正：[`b10_n2_final_ablation/`](b10_n2_final_ablation/) · [`results/b10_n2_final_ablation/`](results/b10_n2_final_ablation/)
- 外部六组迁移（`MERP-U2`、`RAMer-inspired`）与 B1/B4/B10 统一对照：[`b10_n2_transfer_audit/`](b10_n2_transfer_audit/) · [`results/b10_n2_transfer_audit/`](results/b10_n2_transfer_audit/)
- 等误报预算与 RTX 5090 端到端真实推理效率审计：[`b10_operating_point_audit/`](b10_operating_point_audit/) · [`results/b10_operating_point_audit/`](results/b10_operating_point_audit/)
- 20,000 次精确并列 Bootstrap + Holm 校正、M1 匹配训练对照、M3 阈值基线与缺文本交互检验：[`final_pre_submission_closure/`](final_pre_submission_closure/) · [`results/final_pre_submission_closure/`](results/final_pre_submission_closure/)
- 两套完整重训五折分组外层交叉验证（M³ED × TAILOR、MOSEI-U × CARAT）：[`outer_m3ed_tailor_20261225/`](outer_m3ed_tailor_20261225/) · [`outer_moseiu_carat_20261225/`](outer_moseiu_carat_20261225/) · [`results/outer_m3ed_tailor_20261225/`](results/outer_m3ed_tailor_20261225/) · [`results/outer_moseiu_carat_20261225/`](results/outer_moseiu_carat_20261225/)

## 实验结果

[九组主表与消融实验](results/) · [Gemini 四组可视化](results/paper_figures/visualizations/) · [D2 中文图册](results/visual_study_d2/D2_zh.pdf) · [全部文件清单](results/FILES.csv)

主表采用统一前端和 D2 解码。历史配置、负结果和 300 维实验单独归档。各组指标和置信区间见[原始汇总表](results/s3x_all_matrix_audit/cross_review/unified_nine.csv)。

![缺失模态下的九组对照](results/visual_study_d2/zh/01_masks.png)

## 快速运行

建议使用 Python 3.10。以下命令可在 CPU 上运行，不需要真实数据或模型权重。

```bash
python -m pip install -r requirements.txt
python evaluate.py --demo
python -m unittest discover -s tests -v
```

示例只验证计算流程，输出分数来自合成数据。已有模型输出时，可按 [输入格式](README.md#evaluate-your-own-probabilities) 组织 train、valid 和 test 三个 NPZ 文件，再运行以下命令。

```bash
python evaluate.py --train data/train.npz --valid data/valid.npz --test data/test.npz --out outputs/run-01
```

## 方法

1. 跨样本检索与重建。在训练集拟合 48 维 CCA，依据可见模态的相似度选取 16 条候选，使用 Ridge 初始化的线性层重建缺失特征，并复用邻居做标签投票。
2. 同源历史上下文。最多选取两条符合时间要求的过去句，与当前句使用相同的缺失掩码，经过均值聚合和逐标签门控修正预测。
3. 基数约束解码。D1 依据验证集拟合条件阈值。D2 在每句预测数量保持不变的条件下，按训练集类别先验调整排序，选取前 K 个标签。代码中 D1 和 D2 分别对应 Q0B 与 Q0C。

六种可用模态顺序固定为 TA、TV、AV、T、A、V。评估使用 2,000 次按视频或剧集分组的配对重采样。逐句保数量约束只针对 D2 相对 D1，无法保证重排后每个样本都更准确。

## 代码使用范围

[核心实现](s3x_all_matrix/core.py) 包含训练、检索、上下文和校准。[D2 解码器](decoder_slim_nine/decoder.py) 可单独调用。[研究目录说明](WORKSPACE.md) 列出缓存、外部底座和各实验入口。旧脚本中的 M1 和 M2 合并对应第一模块，M3 对应历史上下文，M4 对应解码。

仓库包含代码、实验汇总、可视化与两例匿名示例。完整训练需要另行准备数据集、外部底座实现、初始权重与缓存。可视化和历史复核脚本还需要对应实验产物。请在单独的工作副本中运行，避免覆盖已有实验。
