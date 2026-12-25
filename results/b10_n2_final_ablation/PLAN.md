# B10+N2 Final Candidate Ablation and Mechanism Verification — 实验计划 (PLAN.md)

> **研究性质声明**：本轮实验属于已有九组基准上的 **retrospective exploratory analysis**。冻结 `B10+N2` 为最终候选研究对象（`N5` 仅保留为全局共享 `alpha` 对照，历史正式方法 `P0+D2` 保持不动）。不重训任何 Backbone 或 M1，不修改 B10 损失，不新增 M3 方法，不编写论文，不自动升级正式方法。

## 一、实验范围与目录隔离
- 独立工作目录：`/home/lyz/CARAT_research_20261213/b10_n2_final_ablation/`
- 统一协议：3 协议（MOSEI Unaligned 768-d、MOSEI Aligned 768-d、M³ED 7 类）× 3 底座（CARAT、LDDU、TAILOR）= 9 组；3 随机种子（1, 2, 3）；Fix6 固定缺失条件等权平均；2,000 次同步分组配对 Bootstrap（`seed=126`，strict `[1:]`）。

## 二、分阶段执行计划
1. **Stage 0（资产审计与复现）**：生成 `experiment_inventory.csv` 核查所有已有权重/预测缓存复用情况；精确复现 `B10+N2` 六项核心测试参考值与逐组 `N2 alpha`。
2. **Stage 1（M1/M2/M3 完整 2×2×2 模块消融）**：
   - 矩阵：`A0 (C0)`, `A1 (M1)`, `A2 (C0+B10)`, `A3 (M1+B10=N0)`, `A4 (C0+N2)`, `A5 (M1+N2)`, `A6 (C0+B10+N2)`, `A7 (M1+B10+N2)`，附历史参照 `P0+D2, B10+D2, B10+N1, B10+N5`。
   - `A6` 彻底移除 M1/kNN，独立在验证集拟合 `C0` 与 `B10` 融合权重 `w` 及原生 `N2 alpha`，绝不复用 `C0+B10+R3`。
   - 计算条件贡献（`A7-A6`, `A7-A5`, `A7-A3`, `A7-A0`）、平均边际贡献及二阶/三阶交互（配对 Bootstrap）。
3. **Stage 2（M2 损失函数 2×2 验证集机制分析）**：
   - 复用已有权重 `B1 (BCE)`, `B4 (+MultiRank)`, `B9 (+PairCount)`, `B10 (+MultiRank+PairCount)`（零重训；遵循历史协议，**`B9` 严格保持验证集分析身份，不追加测试集评估**）。
   - 在 4 种输出口径（Raw M2、Fused N0、Fused N2、Fixed-B10 融合与 `alpha` 敏感性）下验证主效应与 `B10 - B4 - B9 + B1` 交互项（含 Overprediction、Multi Zero-Hit Rate、Second-True-Label Recall）。
4. **Stage 3（历史内容与显式差分 2×2 + 合法随机历史消融）**：
   - 复用 `H0 (Full B10)`，仅在 GPU 0 按 Phase 3 原协议轻量重训 `H1 (Legacy ZeroHistory)`, `H2 (ZeroContent+Diff)`, `H3 (RealHistory+NoDiff)`, `H4 (RandomPast+Diff)` 各 3 协议 × 3 种子 = 36 份 M2 权重（同协议三底座共享 M2）。
   - `H4` 严格在同一划分、同一视频/对话、严格过去且无时间重叠的合法候选池内无放回重采样，保持原 `k_i` 与 `has_ctx`，完整审计邻居改变率、重合率、候选池不足率与可有效随机化比例（`history_randomization_audit.csv`）。
   - 执行缺失模态扰动（`0.0` 容差）与时间因果泄漏审计（`leakage_audit.json`）；评估 Raw M2、N0、N2、固定 H0 配置及六类子群（有/无/短/长历史、单/多情绪）。
5. **Stage 4（公平误报预算同步配对 Bootstrap 补齐）**：
   - 复用 `b10_native_calibration/postrerank_budget_configs.json` 并补充真正的 `C0+B10+N2` 重排后验证集预算阈值（测试期零重拟合）。
   - 补齐 `B10+N2 vs {C0, P0, C0+B10+N2, B10+N0}` 在 Equal-FP 与 Equal-FalsePairs 下的 2,000 次同步配对 Bootstrap 及测试集实际预算偏差 95% CI。
6. **Stage 5（严格先锁后测与多重比较）**：
   - 在任何新增测试评估前封存 `LOCK.json`（覆盖本目录源码、所有动态导入本地依赖、配置文件、全部新训权重及复用资产路径+SHA256）。
   - 预设 4 个统计检验族分别执行 Holm-Bonferroni 校正（`holm_correction.csv`），补充 M³ED 11 剧 LODO（`m3ed_lodo.csv`）及独立纯 NumPy Bootstrap 交叉校验。
