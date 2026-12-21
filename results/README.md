# S3-X + D2 实验结果

[九组主表与置信区间](s3x_all_matrix_audit/cross_review/unified_nine.csv) · [消融实验](#消融与对照) · [Gemini 四组可视化](paper_figures/visualizations/) · [D2 中文图册](visual_study_d2/D2_zh.pdf) · [English figures](visual_study_d2/D2_en.pdf) · [完整文件清单](FILES.csv)

## 九组主实验

使用统一前端与 D2 解码。MOSEI 使用 768 维文本，U、A 分别表示未对齐、对齐。M³ED 采用逐句七类与严格历史规则。按三种子、六种可见模态组合 TA、TV、AV、T、A、V 等权平均。下表的差值为 D2 减同底座 C0，单位为百分点。

|协议|底座|Micro-F1|ΔMicro [95% CI]|Macro-F1|ΔMacro [95% CI]|Multi-F1|mAP|
|---|---|---:|---:|---:|---:|---:|---:|
|MOSEI U|CARAT|55.229|+3.525 [+2.332, +4.815]|36.492|+10.271 [+9.111, +11.363]|55.386|40.554|
|MOSEI U|LDDU|54.497|+3.155 [+1.872, +4.372]|36.787|+10.698 [+9.583, +11.702]|54.422|39.147|
|MOSEI U|TAILOR|53.261|+1.494 [+0.638, +2.308]|34.566|+5.042 [+4.293, +5.772]|52.640|37.328|
|MOSEI A|CARAT|53.467|+1.712 [+1.128, +2.246]|33.877|+6.281 [+5.604, +6.898]|52.966|37.181|
|MOSEI A|LDDU|53.140|+0.679 [+0.354, +0.989]|35.731|+3.456 [+2.935, +3.939]|52.649|37.201|
|MOSEI A|TAILOR|53.270|+1.519 [+1.030, +2.003]|32.423|+4.678 [+3.964, +5.342]|51.943|36.756|
|M³ED|CARAT|51.162|+3.067 [+1.400, +4.803]|30.493|+8.227 [+7.606, +8.844]|44.738|32.501|
|M³ED|LDDU|51.424|+2.209 [+1.211, +3.185]|31.363|+8.940 [+8.287, +9.514]|45.933|33.117|
|M³ED|TAILOR|51.526|+0.684 [+0.336, +0.970]|31.362|+0.770 [+0.638, +0.910]|45.408|32.861|

- 逐项 95% 区间来自 2,000 次按视频或剧集配对重采样，种子 126。没有校正多重比较，未覆盖重训与反复选参的不确定性。M³ED 仅 11 个测试剧，九格共享部分样本和底座。
- 相对 C0，九组的 Micro、Macro 和 mAP 均提高，同时七组假情绪对增加。相对 D1，D2 逐句保持预测数量，九组 Macro 均上升，M³ED 三组 Micro 均有下降。[配对区间文件](decoder_slim_nine/paired.csv) 中以 D2 为参照的差值方向为其他方法减 D2。
- 统一版未对齐 CARAT 使用 B_standard，Micro 为 55.229。早期 55.358 和旧版完整模态 59.002 仅供追溯。对应的[统一版完整模态](s3x_all_matrix_audit/cross_review/TAV.csv)为 58.866，TAV 不计入六缺失条件均值。[复核报告](s3x_all_matrix_audit/cross_review/REPORT.md) 说明硬件、计时范围和历史版本差异。

## 消融与对照

|问题|结果入口|
|---|---|
|各阶段、各模态与各类情绪|[分阶段](s3x_all_matrix_audit/cross_review/stages.csv) · [缺失条件](s3x_all_matrix_audit/cross_review/conditions.csv) · [各类 F1](s3x_all_matrix_audit/cross_review/classes.csv) · [长尾](s3x_all_matrix_audit/cross_review/tail.csv)|
|跨源检索、随机供体、同源历史|[补充实验](s3x_all_matrix_audit/nine/supplement/REPORT.md) · [全部明细](s3x_all_matrix_audit/nine/supplement/) · [统一前端配对](s3x_all_matrix_audit/nine/supplement/B_bridge_paired.csv) · [同构三臂](proximity_test/proximity_summary.csv)|
|D0–D5 解码|[均值](decoder_slim_nine/summary.csv) · [D0–D4](decoder_slim_nine/test.csv) · [D5](decoder_slim_nine/shared_test.csv) · [D5 配对区间](decoder_slim_nine/shared_paired.csv) · [Gemini 复核](decoder_slim_nine_gemini_audit/REPORT.md)|
|固定 K 与误报预算|[Fixed-K](s3x_all_matrix_audit/cross_review/mechanism.csv) · [等 FP](equal_fp_budget_eval/equal_fp_results.csv) · [等假对](equal_fp_budget_eval/equal_fpair_results.csv) · [验证集预算与测试偏移](equal_fp_budget_audit/REPORT.md)|
|损失与结构取舍|[自适应损失](adaptive_weights_carat_u/REPORT.md) · [第四流](s3x_donor_attn/eval.md) · [加回模块](s3x_addback/REPORT.md) · [Slim S1/S2](slim_dual/REPORT.md) · [NoHMG](nohmg_768/audit/REPORT.md) · [S3 系列](slim_v2/TABLES.md) · [下降诊断](slim_v2_decline/REPORT.md)|
|早期重型版与上下文消融|[M1/M2](full_ablation/m1m2_ablation_summary.csv) · [未对齐](ablations/) · [对齐](ablations_aligned/) · [轻量头](final_clean/) · [微调](context_backbone_v2/) · [窗口与偏斜](supp_experiments/) · [Macro](final_audit/macro/)|
|扩展底座和完整模态|[MERP-U2、RAMer-inspired 与公平性](external_check_6/REPORT.md) · [复算](external_check_6/) · [TAV 历史表](paper_final_9cell/tav_locked/) · [TAILOR](tailor_dual/REPORT.md)|
|效率与一致性|[统一版计时](s3x_all_matrix_audit/cross_review/timing.json) · [实时复核](s3x_all_matrix_audit/cross_review/stream.json) · [早期完整模型](final_eval/) · [自适应权重曲线](adaptive_weights_carat_u/weights.png)|
|历史探索与负结果|[早期多标签](multilabel/) · [选择性预测](selective/) · [Gemini 历史检索实验](gemini_legacy/) · [早期矩阵](s3x_all_matrix/) · [原始审计与 300 维局限](s3x_all_matrix_audit/REPORT.md)|

## 图表

[Gemini 四图与数值](paper_figures/visualizations/) · [D2 十图解读与统计口径](visual_study_d2/REPORT.md) · [中文单图](visual_study_d2/zh/) · [英文单图](visual_study_d2/en/) · [中文框架图](figure_overview_cn/merged_cn/S3X_Q0C_merged.pdf)

![D2 相对 D1 的九组变化](visual_study_d2/zh/04_decoder.png)

## 归档说明

本目录保存当前项目的汇总结果和历史实验记录。各阶段的配置、基线与分组可能不同，历史报告按当时结论归档。300 维实验与初版 M³ED 上下文只用于追溯。早期报告引用的权重、锁、脚本及中间文件可能仅存在于研究工作区。报告和 JSON 已清理本机路径、硬件标识及样本定位信息。单独保留两例匿名诊断图，未发布原始语料、视频、特征缓存、逐句预测文件或权重。

[FILES.csv](FILES.csv) 列出文件路径、大小和 SHA-256。[SHA256SUMS](SHA256SUMS) 只用于检查这份发布快照，与训练时的预测试锁分开。可在 results 目录运行以下命令。

~~~bash
sha256sum -c SHA256SUMS
~~~
