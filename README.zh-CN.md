# S3-X + D2 缺失模态多标签情绪识别

本仓库包含三个底座 CARAT、LDDU、TAILOR 的实验代码。主实验使用 CMU-MOSEI 未对齐和对齐的 768 维文本特征，以及 M³ED 逐句七类数据。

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
