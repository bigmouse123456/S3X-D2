# B10 Native Cardinality Calibration and Decoder Simplification (`b10_native_calibration`)

## 性质与边界声明
- **研究性质**：`retrospective exploratory analysis`（已有测试结果已被观察，全部新增分析按回顾性探索分析处理）。
- **严格边界**：仅离线复算与统计分析；禁止重训 backbone / M1 / M2；禁止修改 B10 损失、预测概率、融合权重 `w` 及 M1 参数；禁止新增神经网络；禁止使用测试集搜索超参或选型；禁止按底座/数据集定制规则；正式方法保持 `P0+D2`，第一候选保持 `B10+R3`；不编写论文；不自动升级正式方法。
- **先锁后测**：在读取任何测试集预测前完成 `PLAN.md`、`PROTOCOL.json`、全部静态源码（含 `stageB_locked_test.py`）、实际导入的本地依赖、输入清单哈希与验证集配置封存至 `LOCK.json`（零跳过校验，不含动态日志）。

## 六阶段执行结构
1. **Stage 0（复现与依赖审计）**：复现 `P0+D2, B10+D0, B10+D2, B10+R3, C0+B10+R3`；显式审计 `M1 参考数量 -> D1 cuts -> D1 K -> alpha -> R3` 间接依赖及原始 `alpha` 在原生 `K` 下的验证集 Micro 降幅，输出 `dependency_audit.md`。
2. **Stage 1（原生基数独立校准 `N0`–`N5`）**：完全不读取 `D1 cuts / D1 K / D2 alpha`，仅用 `K_native = sum(p > 0.25)` 在验证集拟合 `N2`（`Micro >= N0 - 0.10`）、`N3`（`Micro >= N0`，允许退化为 0）、`N4`（`Micro >= N0 - 0.05`）、`N5`（全局单一 `alpha`：`ALL-9 >= N0 - 0.05` 且单组 `>= N0 - 0.10`），并做 Leave-One-Cell-Out、Leave-One-Backbone-Out、Leave-One-Protocol-Out 跨配置敏感性分析。
3. **Stage 2（固定 `alpha` 敏感性）**：仅验证集扫描 `alpha ∈ {0.00, 0.05, ..., 0.30}`，输出 `alpha_sensitivity.csv`。
4. **Stage 3（预锁验证集选型）**：按三层规则（Layer 1 vs `P0+D2`，Layer 2 vs `B10+R3`，Layer 3 简洁/无 D1/跨底座稳定）从 `{N3, N4, N5}` 预选至多 1 个简化候选，锁定 `N0, N1, N2` + 该候选（去重后）进入测试。
5. **Stage 4 & Stage 5（数学一致性、标签替换分解与重排后严格等误报预算）**：
   - 全样本断言 `K(N0)==...==K(N5)` 与固定 $K$ 情绪对恒等式；分解真/假标签替换、稀有/高频类召回与单/多情绪样本变化。
   - 先审计原重排前预算偏差（`equal_budget_valid_audit.csv`），再在验证集上**将先验重排纳入预算循环内部**拟合严格重排后 `Equal-FP` 与 `Equal-FalsePairs` 阈值并锁后测试。
6. **Stage 6（统计复核与真实 Holm-Bonferroni 校正）**：2,000 次同步分组配对 Bootstrap（`seed=126`，严格 `[1:]`）、独立纯 NumPy 交叉复核，以及预先定义主要检验族的真实双向 Bootstrap p 值与 Holm-Bonferroni 校正（`holm_correction.csv`）。
