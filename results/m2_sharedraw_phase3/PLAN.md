# M2 SharedRaw Phase 3 实验计划 (`m2_sharedraw_phase3`)

## 研究定位与边界
- 本轮是针对当前共享原始特征并行 M2（`FlexibleParallelM2`）的**最后一轮系统性优化**，聚焦多情绪排序、预测基数二阶分布与虚假情绪对控制。
- **当前正式方法仍保持 `P0+D2`**；冻结全部大骨干、M1（检索库/CCA/kNN/重建/权重）与 M3（`D0/D1/D2` 解码逻辑）。
- **本轮仅训练 M2**（5 个新增候选 `B7`–`B11` × 3 协议 × 3 种子 = 45 份新权重）；禁止修改任何历史归档/主方法源码，禁止启动 M1 重训或串行联合训练，禁止编写论文，禁止自动升级正式方法。

## 六大执行阶段
1. **Part A：验证集预测基数二阶统计诊断**
   - 仅使用已有训练集与验证集归档，分析 `P0, B1, B3, B4, B5` 在 `D0/D1/D2` 下的 `MeanPredK, VarPredK, E[K²], E[C(K,2)], P(K=0/1/2/>=3), TruePairs, FalsePairs, PairPrec/Rec, K_MAE, Over/Underpred`。
   - 逐种子、逐缺失条件严格验证恒等式 $\mathbb{E}[\binom{K}{2}] = \frac{\mathrm{Var}(K) + \mathbb{E}[K]^2 - \mathbb{E}[K]}{2}$ 与 $\Delta \text{FalsePairs} = 0.5\Delta\mathrm{Var}(K) + 0.5\Delta(\mathbb{E}[K]^2) - 0.5\Delta\mathbb{E}[K] - \Delta\text{TruePairs}$。
2. **损失实现与数值/梯度审计（训练前）**
   - 在正式训练前对 `B7`–`B11` 执行 8 项单元测试：逐项数值、非负有限性、反向传播、零正/零负边界、`K_true=0/1/2/>=3` 边界、显式枚举 vs 高效 PairCount 公式一致性、相对 BCE 梯度范数比、MultiRank 正负方向性，输出 `loss_gradient_audit.csv`。
3. **Part B & C：统一训练 5 个新增候选（45 份新权重）**
   - 严格复用 `m2_sharedraw_phase2/cache_tv/` 独立 train/valid 缓存（避免反序列化含测试集 pickle），固定所有超参、批次顺序、缺失掩码序列与选模规则，仅改变明确指定的损失函数：`B7`（轻度加权 MultiRank）、`B8`（单模态加权 MultiRank）、`B9`（情绪对数量 SmoothL1 代理监督）、`B10`（MultiRank + PairCount）、`B11`（MultiRank + 单侧超额惩罚）。
   - 全部 45 份权重完成 3 种子 × 6 缺失条件不可见模态扰动零泄漏校验（`max_diff = 0.0`）。
4. **Part D：全九组验证集筛选与预锁规则选型**
   - 直接在全九组上对比 `P0, B1, B3, B4, B5, B7, B8, B9, B10, B11`（含标准重拟合校准 + 固定 `B4` 校准敏感性对照）。
   - 严格按 Section VIII 预锁规则筛选至多 2 个新增候选进入测试；若无候选满足相对 `B4` 基本约束，如实报告失败并停止新增候选测试，不强行选赢家。
5. **Part E：SHA256 零跳过封锁与锁后测试评估**
   - 锁定全部训练/评估脚本、本地依赖、输入审计、验证预测、校准配置、45 份权重与选型结果（不含动态日志），零跳过校验后仅对锁定候选执行一次统一测试。
   - 报告 2,000 次分组配对 Bootstrap（`seed=126`）、**跨底座同步重采样 Bootstrap（`dataset_grouped_bootstrap.csv`）** 及 M³ED 11 剧 LODO 敏感性。
6. **Part F：机制分析与完整中文交付**
   - 输出全部 15+ 份 CSV 与 `REPORT.md`，明确回答 Part A 6 问、Part F 10 问与最终决策 8 问。
