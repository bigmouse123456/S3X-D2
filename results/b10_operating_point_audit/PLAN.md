# B10 Operating-Point Necessity and Real Inference Audit — 实验计划 (PLAN.md)

> **研究性质声明**：本轮实验属于已有九组基准上的 **retrospective exploratory analysis**。保持正式方法 `P0+D2` 与最终候选 `B10+N2` 不变，以 `B1`、`B4` 为核心对照。全程**零模型重训**，禁止修改任何历史文件、锁档或权重，禁止根据测试集结果选择工作点或修改候选。

## 一、两大审计支柱
1. **支柱一：B10 工作点必要性与排序/预算解耦（Stage 0–3, 10）**
   - **Stage 0**：建立全覆盖 `asset_manifest.csv`（补齐 Stage B/C 动态依赖、全部 9 组 `C0` 输入、LDDU 骨干检查点、CCA/历史特征）；输出 `metric_consistency_audit.csv` 明确拆解 `PairPrec_ratio`（`mean(TP)/(mean(TP)+mean(FP))`）与 `PairPrec_mean_sc`（`mean(TP/(TP+FP))`）两种口径。
   - **Stage 1（以 `B10+N2 @0.25` 为目标预算）**：在验证集上固定 `w, lam, alpha`，仅调整原生 `K` 阈值，拟合 `T0..T10`（`T0: B10 Native`, `T1: B1 Native`, `T2: B4 Native`, `T3/T4: B1/B4 Match B10 FalsePairs`, `T5/T6: Match B10 FP`, `T7/T8: Match B10 Total Count`, `T9/T10: 每组单一共享阈值匹配 B10 平均 FalsePairs`），严格使用重排后 `fit_postrerank_budget_threshold_2d`。预设 Holm-Bonferroni 主检验族：`T3 vs T0`、`T4 vs T0`、`T9 vs T0`、`T10 vs T0`（5 项指标 = 20 检验）。
   - **Stage 2（固定逐样本 $K$ 排序诊断）**：分别固定 `K_B1`, `K_B4`, `K_B10`（自然预测，零测试标签泄漏），比较原始概率排序、各自 `N2` 先验重排及固定相同 `alpha=0.20` 先验重排，逐样本断言 `K` 守恒与 `ΔTP = −ΔFP`。
   - **Stage 3（对称误报预算曲线）**：以 B10 验证集原生 FalsePairs（及 FP）预算的 `{0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20}` 倍在验证集拟合锁定阈值，测试集以实际预算为横坐标绘制与评估 Pareto 非支配性。
2. **支柱二：真实完整系统预测重放、存储与 GPU 端到端效率审计（Stage 4–7）**
   - 完整恢复 `core.py` 的真实 `build_m1_bank_and_donors`、`BaseS3XAdapter._reconstruct`、`LdduS3X._decode`、`p_base=(1-lam)*p_core+lam*p_knn`、`p_fused=(1-w)*p_base+w*p_m2` 及 `Native-K N2` 解码；加载真实 `MOSEI_U LDDU`、`MOSEI_A LDDU`、`M3ED LDDU` 骨干检查点与真实归档数据。
   - 测速前严格完成 `real_prediction_replay.csv` 一致性核对（`p_core, p_knn, p_m2, p_fused, K_native, final_prediction`）；精确统计真实 `[N, 3, L, D]` FP16 供体库与参数归属；在统一 RTX 5090 环境下按 6 缺失条件 × B1/B64 × 50 预热 / 200 CUDA Event + 墙钟计时分别实测在线检索版、预计算 lookup 版与真实完整系统延迟及隔离显存。
