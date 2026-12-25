# B10+N2 Loss Attribution, External Transfer and Efficiency Audit

本目录包含冻结候选 **`M1 + SharedRaw B10 M2 + Native-K N2`** 的统一损失归因（`L0–L3`）、对称公平误报预算审计、外部 6 组跨架构迁移（`MERP-U2` × 3、`RAMer-inspired` × 3）、RTX 5090 实测效率与资源开销审计、四检验族 Holm-Bonferroni 校正、M³ED 11 剧 LODO 及历史结论复审。所有实验均为 **retrospective exploratory analysis**，零新模型训练，未修改历史归档与正式方法 `P0+D2`。

## 交付清单（25 项）
- **计划、协议与锁档**：`PLAN.md`, `PROTOCOL.json`, `LOCK.json` (287/287), `asset_manifest.csv` (284 项), `reproduction_check.json`
- **Stage 1 统一 N2 损失直接比较**：`loss_direct_valid.csv`, `loss_direct_test.csv`, `loss_paired_bootstrap.csv`
- **Stage 2 对称公平预算**：`loss_equal_fp.csv`, `loss_equal_falsepairs.csv`, `loss_budget_paired.csv`
- **Stage 3 外部 6 组迁移**：`external_transfer_summary.csv`, `external_transfer_paired.csv`, `external_strong_baseline.csv`, `external_fixed_alpha.csv`
- **Stage 4 统一 GPU 效率与资源**：`parameter_breakdown.csv`, `latency_b1.csv`, `latency_b64.csv`, `memory_breakdown.csv`, `efficiency_environment.json`
- **Stage 5 统计与复审**：`holm_correction.csv`, `m3ed_lodo.csv`, `historical_claim_audit.md`, `REPORT.md`, `README.md`
