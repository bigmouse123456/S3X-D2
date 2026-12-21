# Gemini 可视化实验

[返回九组结果](../../README.md) · [另一组 D2 中英文诊断](../../visual_study_d2/REPORT.md)

四幅原图同时提供 PNG 和 PDF。下方链接对应绘图所用的汇总数值。图中 M1 表示检索与线性重建，M2 表示同源历史，M3 表示解码。历史训练代码使用四模块编号。

## 六种缺失条件与完整模态

[绘图数据](viz1_conditions.csv) 来自 MOSEI 未对齐三底座。TAV 只画完整系统，单独列出。

[PDF](viz1_missing_conditions.pdf) · [PNG](viz1_missing_conditions.png)

![六种缺失条件与完整模态](viz1_missing_conditions.png)

## 缺失文本时的决策空间

[分类与投影指标](viz2_scores.csv) 来自 MOSEI 未对齐 LDDU。三幅图分别对 687 个单标签样本的输出 logits 进行 t-SNE，坐标不能跨图直接比较。Macro-F1 使用全部测试样本和 0.25 阈值。分类提高不代表二维聚类更清晰。

[PDF](viz2_tsne_reconstruction.pdf) · [PNG](viz2_tsne_reconstruction.png)

![缺失文本时的决策空间](viz2_tsne_reconstruction.png)

## 各情绪 F1 与共现召回

[类别表](../../s3x_all_matrix_audit/cross_review/classes.csv) 与 [情绪对表](viz3_pairs.csv) 对应未对齐 LDDU。共现矩阵以真实共现次数为分母，数值为 Q0C 与 C0 的召回率百分点差。类别名下的百分数为原图近似标注，精确训练占比见 [标签表](../../decoder_slim_nine/labels.csv)。

[PDF](viz3_per_class_and_cooccurrence.pdf) · [PNG](viz3_per_class_and_cooccurrence.png)

![各情绪 F1 与共现召回](viz3_per_class_and_cooccurrence.png)

## 解码权衡与历史门控

左图结合[九组 Macro 与 MOSEI 假对变化](../../decoder_slim_nine/summary.csv)，横纵轴的汇总范围不同。右图为 [CARAT 三种子的门控参数绝对值均值与标准差](viz4_gate_magnitudes.csv)，不能直接推断单个情绪的因果贡献。

[PDF](viz4_decoder_pareto_and_context_gates.pdf) · [PNG](viz4_decoder_pareto_and_context_gates.png)

![解码权衡与历史门控](viz4_decoder_pareto_and_context_gates.png)
