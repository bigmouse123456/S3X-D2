# B10 Operating-Point Necessity and Real Inference Audit

本目录包含对冻结候选 **`B10+N2`** 的工作点必要性审计（以 `B10` 自身为预算对照 `B1/B4`、固定逐样本 $K$ 排序诊断、对称误报预算曲线与 Pareto 分析）以及对 `MOSEI_U / MOSEI_A / M3ED` LDDU 的**真实完整系统预测重放、精确存储核验与 RTX 5090 端到端效率审计**。所有分析均标记为 **retrospective exploratory analysis**，零模型重训，未修改历史归档与正式方法 `P0+D2`。

## 关键交付清单（25 项）
- **计划、协议与版本化锁档**：`PLAN.md`, `PROTOCOL.json`, `LOCK.json` (`v3_stageC_prob_return` + 历史备份 `LOCK_v1_pretest.json`, `LOCK_v2_stageC_fix.json`), `asset_manifest.csv` (254 项), `reproduction_check.json`
- **Stage 0–3 工作点、固定 $K$ 与预算曲线**：`metric_consistency_audit.csv`, `operating_point_validation.csv`, `operating_point_test.csv`, `operating_point_paired.csv`, `fixed_k_ranking.csv`, `fixed_k_paired.csv`, `falsepair_budget_curve.csv`, `fp_budget_curve.csv`, `pareto_summary.csv`, `holm_correction.csv`
- **Stage 4–7 真实重放与端到端效率**：`real_prediction_replay.csv`, `parameter_breakdown_corrected.csv`, `retrieval_storage_corrected.csv`, `latency_online.csv`, `latency_precomputed.csv`, `latency_end_to_end.csv`, `memory_corrected.csv`, `EFFICIENCY_AUDIT.md`
- **完整中文报告**：`REPORT.md`, `README.md`
