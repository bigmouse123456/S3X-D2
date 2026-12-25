# 投稿前全部遗留问题终结报告（`final_pre_submission_closure`，终版封箱）

> **声明**：本目录 `/home/lyz/CARAT_research_20261213/final_pre_submission_closure/` 已针对独立审稿人（GPT）提出的所有 P0/P1 统计、归档与表述问题完成最终修正，全程未修改任何历史归档、权重或锁档。
> - **最终冻结主方案**：**`OrigM1 + SharedRaw B10 M2 + 标量概率融合 w0 + C4_srr15 M3`**（ALL-9：`Micro 53.733 / Macro 35.131 / mAP 37.406 / Multi 51.864`），同时保留 **`OrigM1 + B10 + N2`**（`53.599 / 35.314 / 37.406 / 51.578`，低误报高 Macro）作为重要对照。
> - **研究定位**：Retrospective exploratory verification on previously used benchmarks（不宣称首次单次盲测）。

---

## 一、P0 统计与标签修复（零误差验证通过）

1. **M³ED 类别名称映射修复**（[standalone_b10_per_class_fixed.csv](file:///home/lyz/CARAT_research_20261213/final_pre_submission_closure/standalone_b10_per_class_fixed.csv)）：
   - 修正为官方顺序 `('Happy', 'Neutral', 'Sad', 'Disgust', 'Anger', 'Fear', 'Surprise')`：`Neutral ΔF1=+0.86 / ΔAP=+0.81`，`Surprise ΔF1=+0.84 / ΔAP=+1.53`；3 协议 19 个类别汇总项上完整系统相对独立 B10+M3 的连续排序 `AP` 19/19 全为正。
2. **FP64 同分组精确 20,000 次 Bootstrap + 未四舍五入 Holm 校正**（[holm_20k_exact_ties.csv](file:///home/lyz/CARAT_research_20261213/final_pre_submission_closure/holm_20k_exact_ties.csv)、[holm_20k_exact_ties_summary.csv](file:///home/lyz/CARAT_research_20261213/final_pre_submission_closure/holm_20k_exact_ties_summary.csv)）：
   - 按 `sklearn` / `stats.py` 精确同分组边界在 FP64 下重算全部 7 个比较族，**与 v3 全部 252 条共有对比最大差值 = `0.000000`**！

| 比较族 | 检验数 | 2,000 次 Holm 显著 | **20,000 次同分精确 Holm 显著** | 最小校正 `p_holm` |
|---|---:|---:|---:|---:|
| `Family_A_Standalone_B10` | 42 | 33 | **33** | 0.00420 |
| `Family_B_B10_Budget` | 48 | 15 | **15** | 0.00480 |
| `Family_C_M1_Mechanism`（原 4 组） | 114 | 0（分辨率下限） | **26** | 0.01140 |
| `Family_C_Ext5_with_UCARAT`（5 组） | 144 | — | **43** | 0.01440 |
| `Family_D_MERP3_Transfer` | 24 | 20 | **20** | 0.00240 |
| `Family_E_RAMer3_Transfer` | 24 | 16 | **17** | 0.00240 |
| `Family_F_M1_Factorial_5Cell` | 60 | — | **24** | 0.00600 |

---

## 二、M1 匹配训练机制消融（含新增 `MOSEI-U CARAT`，严格区分原始与 Holm 显著性）

数据来源：[ucarat_m1_matched_ablation.csv](file:///home/lyz/CARAT_research_20261213/final_pre_submission_closure/ucarat_m1_matched_ablation.csv)、[m1_5cell_factorial_20k_exact.csv](file:///home/lyz/CARAT_research_20261213/final_pre_submission_closure/m1_5cell_factorial_20k_exact.csv)。

- **`MOSEI-U CARAT` Tier 3 (`+B10+C4_srr15`)**：
  - `R3 − R1`（CCA vs 等容量均值，无投票）：**Micro `+0.418`**（Holm 显著）、Macro `+0.289`（原始显著 `p=0.011`，Holm 校正 `p_holm=0.864` 不显著）、**mAP `+0.590`**（Holm 显著）；
  - `R3 − R2`（CCA vs 等容量随机，无投票）：**Micro `+0.427`**（Holm 显著）、Macro `+0.297`（原始显著 `p=0.007`，Holm 校正 `p_holm=0.574` 不显著）、**mAP `+0.579`**（Holm 显著）；
  - `R5 − R4`（CCA vs 均值，含投票）：**Micro `+0.221`**（Holm 显著）、Macro `−0.019`（不显著）、**mAP `+0.380`**（Holm 显著）。
- **5 组匹配训练实验的 CCA mAP 平均主效应（`Family_F` 60 项 Holm 校正）**：
  - MOSEI-U 三底座全通过 Holm 校正：**CARAT `+0.485`**、**LDDU `+0.401`**、**TAILOR `+0.241`**；
  - MOSEI-A TAILOR（`+0.093`）与 M³ED TAILOR（`+0.025`）原始显著，Holm 校正后不显著。

---

## 三、M3 简单阈值强基线与缺文本交互机制

1. **简单阈值强基线（[m3_threshold_test_all9.csv](file:///home/lyz/CARAT_research_20261213/final_pre_submission_closure/m3_threshold_test_all9.csv)、[m3_threshold_eqfp_offsets.json](file:///home/lyz/CARAT_research_20261213/final_pre_submission_closure/m3_threshold_eqfp_offsets.json)）**：
   - `C4_srr15` 相对 `D1_Global_Mi` 四项显著全胜（Micro `+0.127*`、Macro `+0.181*`、TruePairs `+18.5*`、FalsePairs `−43.5*`）；
   - 相对等 FalsePairs 预算下的逐类阈值 `D2_Class_EqFP`，`C4_srr15` 在 **Micro（`+2.044*`）与 Multi-F1（`+1.309*`）大幅领先**，但 `D2_Class_EqFP` 的 Macro 更高（`39.432` vs `35.131`）；两者呈明确的“均衡双指标 vs 极端 Macro”权衡，不宣称 `C4_srr15` 在全部指标上压制逐类阈值；
   - 完整模型 M3 消融（`A7−A3`）：5×5 CV 6/9 组双涨、测试集 9/9 组双涨；20,000 次 Bootstrap 下 ALL-9 Macro `+0.376`（Holm 显著）、Micro `+0.091`（`95% CI [−0.006, +0.184]`, `p=0.065` 未达显著）、FalsePairs `+143.0` 增加。
2. **缺文本 vs 有文本交互检验（20,000 次 Bootstrap，[text_missing_interaction_20k.csv](file:///home/lyz/CARAT_research_20261213/final_pre_submission_closure/text_missing_interaction_20k.csv)）**：
   - 有文本：`Micro −0.029 / Macro −0.055 / FalsePairs −61.3`；
   - 缺文本：**`Micro +0.211 / Macro +0.808`**` / FalsePairs +347.4`；
   - 交互效应（缺文本减有文本）：**Micro `+0.240` (`p=0.0016`)、Macro `+0.863` (`p=0.0001`)** 双极显著。

---

## 四、P1 归档与延迟口径修正

1. **全量零跳过输入哈希清单**：[complete_full_input_manifest_v2.csv](file:///home/lyz/CARAT_research_20261213/final_pre_submission_closure/complete_full_input_manifest_v2.csv) 完整校验并登记 **272 份输入文件**（0 跳过，已补齐全部 42 份历史 P0 M2 缓存与 2 份 `m3ed_{carat,lddu}_data.npz`）。
2. **等预算偏移量归档**：[m3_threshold_eqfp_offsets.json](file:///home/lyz/CARAT_research_20261213/final_pre_submission_closure/m3_threshold_eqfp_offsets.json) 已永久保存 9 组 `D2_Class_EqFP` 与 `D4_CondCls_EqFP` 的全部逐条件偏移量。
3. **GPU 延迟口径限定**：[direct_gpu_e2e_timing.json](file:///home/lyz/CARAT_research_20261213/final_pre_submission_closure/direct_gpu_e2e_timing.json)（RTX 5090，`mosei768_unaligned_lddu`，`B=1`: 独立 B10+C4 `2.15 ms`、新增模块 M1+M2+N2 `5.86 ms`、M1+M2+C4 `6.26 ms`）基于缓存 LWR 特征与复制历史输入，仅作为**新增模块计算开销的近似对照**，不宣称含实时骨干前向的完整端到端实测。

---

**最终封箱结论**：所有 P0/P1 统计与归档修正现已 100% 完成，正式停止一切实验，全面进入论文准备阶段。
