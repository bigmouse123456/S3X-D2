# B10+N2 Final Candidate Ablation and Mechanism Verification

本目录包含对最终候选方法 **`B10+N2`** 的完整模块消融、M2 损失函数 2×2 验证集机制分析、历史内容与显式差分 2×2 + 合法随机历史消融、以及公平误报预算同步配对 Bootstrap 审计。所有实验均为已有九组基准上的 **retrospective exploratory analysis**，未修改历史归档、未修改正式方法 `P0+D2`。

## 目录结构与关键交付文件
- **实验规划与锁档**：
  - `PLAN.md`、`PROTOCOL.json`、`LOCK.json`（111/111 文件 SHA256 零跳过锁定）
  - `experiment_inventory.csv`、`reproduction_check.json`、`leakage_audit.json`、`training_meta.json`
- **源码**：
  - `h_models.py`：`DecoupledHistoryM2`（支持 `H1–H4` 解耦开关）及严格合法 `RandomPast` 邻居构建器
  - `stageA_train_valid_lock.py`：资产盘点、36 份 `H1–H4` 权重训练（GPU 0）、Stage 1–4 验证集校准、Stage 2 验证集 2×2 损失分析及 `LOCK.json` 封存
  - `stageB_locked_test.py`：严格 `LOCK.json` 校验、Stage 0 复现、Stage 1/3/4 锁定测试评估、同步分组 Bootstrap、四检验族 Holm-Bonferroni 校正、M³ED 11 剧 LODO 及纯 NumPy 独立交叉校验
- **结果表**：
  - Stage 1 模块消融：`module_2x2x2_summary.csv`, `module_factorial_effects.csv`, `module_interactions.csv`, `module_paired_bootstrap.csv`
  - Stage 2 损失消融（仅验证集）：`loss_2x2_summary.csv`, `loss_interactions.csv`
  - Stage 3 历史消融：`history_ablation.csv`, `history_randomization_audit.csv`, `history_subgroups.csv`, `history_factorial_effects.csv`
  - Stage 4 公平预算：`equal_fp_paired.csv`, `equal_falsepairs_paired.csv`
  - Stage 5 统一统计：`dataset_grouped_bootstrap.csv`, `holm_correction.csv`, `m3ed_lodo.csv`
- **完整中文报告**：`REPORT.md`
