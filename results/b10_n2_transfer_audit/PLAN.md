# B10+N2 Loss Attribution, External Transfer and Efficiency Audit — 实验计划 (PLAN.md)

> **研究性质声明**：本轮实验属于已有基准上的 **retrospective exploratory analysis**。冻结 `M1 + SharedRaw B10 M2 + Native-K N2` 为最终候选（`H0` 为完整历史结构，`H3` 仅保留为已完成结构消融，`N5` 仅保留为简化对照，历史正式方法 `P0+D2` 保持不动）。全程**零新模型训练**、不修改任何历史文件/锁档/权重、不修改 N2 规则、不编写论文。

## 一、五阶段执行计划
1. **Stage 0（实验资产与完整性审计）**：逐数据集校验样本 ID、顺序、标签矩阵、类别顺序、特征维度、历史邻居索引、缺失条件顺序、种子、归一化统计与校准配置；生成覆盖全部源码、配置、权重、输入与预测文件 SHA256 的 `asset_manifest.csv`。
2. **Stage 1（统一 N2 下损失直接比较 — 最高优先级）**：
   - 在全部九组主实验上比较 `L0 (P0+D2)`, `L1 (B1+BCE+N2)`, `L2 (B4+BCE+MultiRank+N2)`, `L3 (B10+BCE+MultiRank+PairCount+N2)`（`B9` 严格保持验证集专属身份，绝不追加测试评估）。
   - 四种口径（`raw_m2`, `fused_n0`, `fused_n2`, `fixed_b10_cfg`），全 16 项指标 + 逐组相对 `TruePairs` 变化百分比；显式拆解 `SharedRaw (B1 vs P0)`、`MultiRank (B4 vs B1)`、`PairCount (B10 vs B4)` 与联合净收益 (`B10 vs B1`)。
3. **Stage 2（统一损失的对称公平预算实验）**：
   - 对 `C0, P0, B1+N2, B4+N2, B10+N2` 执行严格重排后 `Equal-FP` 与 `Equal-FalsePairs` 预算校准（目标预算 `C0@0.25`，使用已验证的 `fit_postrerank_budget_threshold_2d`，测试集零重拟合）。
   - 明确报告验证目标、实测预算、偏差、离散不可达数，以及测试集实际预算、相对 `C0` 偏差和两两预算差值（不可用区间严格记为 `NA`，绝不写 `0.0`）。
4. **Stage 3（外部底座跨架构迁移 — 6 组独立汇总，不混入主 9 组）**：
   - 复用已有 `MERP-U2`（3 协议）与 `RAMer-inspired`（3 协议，明确标注自行实现身份）及对应协议 `SharedRaw B10 M2`（零重训），比较 `E0 (C0@0.25)`, `E1 (M1)`, `E2 (C0+B10+N2)`, `E3 (M1+B10+N0)`, `E4 (M1+B10+N2)`、历史归档对照及固定全局 `alpha=0.16` 迁移敏感性。
5. **Stage 4 & 5（统一 GPU 效率与资源审计 + 四检验族 Holm 校正 + 历史结论复审）**：
   - 同一 RTX 5090 环境（50 轮预热 + 200 轮 CUDA Event 测速，B1 & B64）拆分测量 Backbone（可重放组实测，不可重放组如实标注）、M1（检索 vs 神经前向）、M2（历史收集 vs 前向）、M3（N2 解码）及完整新增模块/在线端到端开销。
   - 2,000 次同步分组配对 Bootstrap（`seed=126`, `[1:]`），按 4 个预设检验族（`F1` 损失直接对照、`F2` 公平预算、`F3` MERP-U2 迁移、`F4` RAMer-inspired 补充）执行 Holm-Bonferroni 校正，补齐 M³ED 11 剧 LODO 与 `historical_claim_audit.md`。

## 二、先锁后测与锁版本记录规则
- 验证集校准、资产清单与全部执行脚本完成后封存 `LOCK.json`，测试评估前零跳过校验。若锁后出现代码报错，保留原始锁快照并记录报错阶段、是否已读取测试指标、修复内容与新锁哈希。
