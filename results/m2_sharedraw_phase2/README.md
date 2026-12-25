# M2 SharedRaw Phase 2 (`m2_sharedraw_phase2`)

本目录为 **CARAT 研究 `P1_SharedRaw` 全九组泛化验证、M³ED `Multi-F1` 下降归因、多情绪辅助监督修复与单因素结构消融** 的独立产出目录。

- **当前正式方法仍保持 `P0+D2`，候选 `S3+D2` 冻结**；本轮仅训练 M2，冻结全部大骨干、M1 与 M3 解码逻辑；
- **零修改** 历史代码、权重、配置与正式归档；未编写论文；未启动 M1 重训；
- **严格锁后测试与回顾性声明**：全部 208 个静态文件（源码、协议、本地统计依赖、输入审计、验证配置、验证选型结果、全部新增权重与验证预测，不含动态日志）已于测试前封存至 [LOCK.json](file:///home/lyz/CARAT_research_20261213/m2_sharedraw_phase2/LOCK.json)，Stage 2 评估前通过 **208/208 零跳过 SHA256 校验**。历史测试集已参与多轮基准研究，所有测试结果明确标记为**已有基准上的回顾性验证**；共享同一 M2 与测试样本的多底座结果不视为完全独立的统计重复实验。

---

## 目录索引

| 文件 | 说明 |
|---|---|
| `REPORT.md` | **完整中文实验报告**（含 Part A–F 全部核心对照表与最终 7 问明确回答） |
| `PLAN.md` | 本轮实验计划与执行边界 |
| `PROTOCOL.json` | 统一实验范围、候选损失、消融设置、验证选型规则与统计协议 |
| `LOCK.json` | 测试前 208 文件 SHA256 锁（208/208 零跳过校验通过） |
| `partA_input_audit.json` | MOSEI Unaligned / MOSEI Aligned / M³ED 原始与标准化特征及历史图 SHA256 审计 |
| `selected_candidates.json` | 仅基于 4 组验证集快筛锁定的 Top-2 多情绪修复候选（`['B5', 'B4']`） |
| `validation_screen.csv` | `B1`–`B6` 验证集全量快筛结果 |
| `nine_cell_summary.csv` | 全九组 × `{A0_P0, A1_P0Retrain, B1, B5, B4}` × `{D0, D1, D2}` 全指标汇总 |
| `paired_bootstrap.csv` | 2,000 次视频/剧集分组配对 Bootstrap 95% CI（`seed=126`） |
| `m3ed_lodo.csv` | M³ED 11 部测试剧逐剧留一（LODO）敏感性分析 |
| `per_seed.csv` | 逐种子测试指标 |
| `per_condition.csv` | 逐缺失模式（`TA, TV, AV, T, A, V`）测试指标 |
| `per_class.csv` | 逐情绪类别 F1 / AP |
| `per_pair.csv` | 逐情绪对 TruePairs / FalsePairs |
| `multi_error_decomposition.csv` | Part B M³ED 真实多情绪样本验证集 + 测试集逐阶段拆解 |
| `m2_component_ablation.csv` | Part E `E1`–`E6` 单因素结构消融与配对 Bootstrap |
| `efficiency.csv` | 参数量、3 种子训练耗时、B1/B64 推理延迟与峰值显存 |
| `models/` | 全部新增 M2 权重（`.pt`）、标准化统计与逐样本验证/测试预测（`.npz`） |
