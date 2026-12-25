# M2 SharedRaw Phase 2 实验计划 (`m2_sharedraw_phase2`)

## 研究边界
- 当前正式方法保持 `P0+D2`，候选 `S3+D2` 保留冻结。
- 冻结全部大骨干、M1 与 M3 解码逻辑，**本轮仅允许训练 M2**。
- 不修改任何历史代码、权重、配置或正式归档；不编写论文；不启动 M1 重训。
- 所有测试集结果明确标记为**已有基准上的回顾性验证**；测试前对全部静态源码、本地统计依赖、输入审计、验证配置与新增 M2 权重完成 SHA256 锁定（零跳过校验，不含动态日志）。

## 六大执行模块
1. **Part A：跨底座原始特征审计与 `P1_SharedRaw` 全九组泛化验证**
   - 审计 MOSEI Unaligned 768-d、MOSEI Aligned 768-d、M³ED 的原始 `T/A/V` 特征来源、维度、样本编号顺序、原始/标准化 SHA256 与严格过去历史图。
   - 仅对输入与训练协议完全一致的协议训练一次共享 3 种子 M2（MOSEI Unaligned 1 套、MOSEI Aligned 1 套、M³ED 复用 Phase 1 1 套），再分别与各底座 M1 做验证集融合与 `D0/D1/D2` 校准。
   - 对照：`A0`（归档 `P0`）、`A1`（匹配重训 `P0`）、`A2`（完整 `P1_SharedRaw`）。
2. **Part B：`P1_SharedRaw` 在 M³ED 上 `Multi-F1` 下降的验证集归因诊断**
   - 按 `K_true ∈ {0, 1, 2, >=3}` 分组，统计真实多情绪样本的 0 命中 / 1 命中 / ≥2 命中数、平均 TP、平均预测 `K`、逐样本 F1、真实正标签均排、第 2 个真实情绪召回率、最低正标签得分与最高负标签得分。
   - 拆分 `M2 原始输出 → M1/M2 融合 D0 → 基数控制 D1 → 先验排序 D2` 及验证集选模偏差，定位 `Multi-F1` 下降的直接成因。
3. **Part C & D：多情绪修复候选（`B0`–`B6`）快筛与严格验证集选型**
   - 在 4 个代表性设置（`mosei768_unaligned_lddu`, `mosei768_aligned_tailor`, `m3ed_carat`, `m3ed_tailor`）上固定 3 种子 × Fix6 快筛 `B0`（P0）、`B1`（P1_SharedRaw）、`B2`（Multi-Sample Weighted BCE, `w_i=1+0.5*I(K>=2)`）、`B3`（Pair Aux BCE, `+0.1*PairBCE`）、`B4`（Multi-Positive Ranking, `+0.1*MultiRank`）、`B5`（Weighted BCE + Multi-Positive Ranking）、`B6`（Checkpoint Selection Control，仅替换验证选模目标）。
   - 严格按预设验证规则选择至多 2 个候选并扩展至全九组（仅训练尚未训练的协议，锁定后统一单次测试评估）。
4. **Part E：`P1_SharedRaw` 单因素结构消融（U-LDDU 与 M³ED-TAILOR）**
   - `E1` 隐藏维度 64 vs 128；`E2` 去除训练集类别先验 `prior_logit`；`E3` 去除显式历史 logits 差值 `(s_past - s_curr)`；`E4` 仅用单标签 BCE 验证选模；`E5` 去除真实历史信息（`Zero-History` 等结构重训）；`E6` 匹配原始 `P0` 训练批次（128）与 U2 缺失采样协议。
5. **Part F：统计与审计交付**
   - MOSEI 视频分组 / M³ED 剧集分组 2,000 次配对 Bootstrap（`seed=126`）+ M³ED 11 剧 LODO 敏感性 + 不可见模态扰动零泄漏核验 + 效率（参数量、训练耗时、B1/B64 推理延迟、显存）。
