# 最终四项补充实验与投稿前综合审计报告（`final_four_supplement_audit_v3`）

> **实验性质与审计声明**：本轮在独立版本化目录 `/home/lyz/CARAT_research_20261213/final_four_supplement_audit_v3/` 完成（前序中断目录 v1/v2 未覆盖），全程零模型重训、零测试集调参、零历史归档修改。
> - **锁档校验**：Stage A（零测试集读取）封存 [LOCK.json](file:///home/lyz/CARAT_research_20261213/final_four_supplement_audit_v3/LOCK.json)（108 份静态文件），Stage B 108/108 SHA256 全部通过；上游 [final_unified_c4srr15_ablation/LOCK.json](file:///home/lyz/CARAT_research_20261213/final_unified_c4srr15_ablation/LOCK.json) 19/19 通过；M³ED B1 身份核验 `max_diff = 0.0`。
> - **独立纯 NumPy 质量校验**：[statistical_quality_check.json](file:///home/lyz/CARAT_research_20261213/final_four_supplement_audit_v3/statistical_quality_check.json) 6/6 项核心交叉复算 **`max_numpy_err = 0.00e+00`**，0 退化区间，0 零值 p，严格使用 `bool(sd['sig'])`。
> - **复现校验**：[reproduction_check.json](file:///home/lyz/CARAT_research_20261213/final_four_supplement_audit_v3/reproduction_check.json) 中独立 `B10+C4_srr15`（`52.984 / 35.908 / 36.396 / 51.931 / 586.4 / 3790.5`）与完整模型（`53.733 / 35.131 / 37.406 / 51.864 / 593.3 / 3935.0`）均与参考值精确吻合（误差 `0.0000`）。
> - **研究定位**：Retrospective exploratory verification on previously used benchmarks（不宣称首次盲测）。

---

## 逐项回答十个核心问题

### 1. 完整系统相对独立 B10+M3（`S6 − S3`）的真实收益与代价是什么？

数据来源：[standalone_b10_summary.csv](file:///home/lyz/CARAT_research_20261213/final_four_supplement_audit_v3/standalone_b10_summary.csv)、[standalone_b10_paired_bootstrap.csv](file:///home/lyz/CARAT_research_20261213/final_four_supplement_audit_v3/standalone_b10_paired_bootstrap.csv)、[standalone_b10_efficiency.csv](file:///home/lyz/CARAT_research_20261213/final_four_supplement_audit_v3/standalone_b10_efficiency.csv)（注：B10 在每个协议的三底座间共享，实际为 3 套独立协议模型，ALL-9 为等权映射口径）。

| 汇总组 | ΔMicro (`S6−S3`) | ΔMacro (`S6−S3`) | ΔmAP (`S6−S3`) | ΔMulti | ΔTruePairs | ΔFalsePairs |
|---|---:|---:|---:|---:|---:|---:|
| **ALL-9** | **+0.749** `[+0.561,+0.943]` (**H***) | **−0.776** `[−0.961,−0.577]` (**H***) | **+1.010** `[+0.856,+1.149]` (**H***) | −0.068 (ns) | +6.89 (ns) | **+144.48** (**H***) |
| MOSEI-U-3 | **+0.675*** | −0.861* | **+1.340*** | +0.115 (ns) | **+32.85*** | +262.22* |
| MOSEI-A-3 | +0.244 (ns) | −1.298* | **+0.742*** | −0.460* | −9.96 (ns) | +103.87* |
| M³ED-3 | **+1.329*** | −0.171 (ns) | **+0.947*** | +0.142 (ns) | −2.22 (ns) | +67.35* |

- **真实收益**：完整系统在 **ALL-9 Micro（`+0.749`, Holm 显著）** 与 **连续排序 mAP（`+1.010`, Holm 显著）** 上大幅碾压独立 B10+M3（M³ED Micro 暴涨 `+1.329*`，MOSEI-U mAP 暴涨 `+1.340*`）。
- **真实代价**：(1) ALL-9 Macro 低 `−0.776`（Holm 显著）、FalsePairs 多 `+144.5`（Holm 显著）；(2) 计算与存储开销显著高于独立 B10（独立 B10 仅 182K–343K 参数、0 MiB 检索库、RTX 5090 GPU 前向 `1.37–1.52 ms`；完整系统含冻结骨干 7.9M–8.6M 总参数、153.7–189.8 MiB 检索库、GPU 端到端在线 `13.71–15.23 ms`，另加 CPU `C4_srr15` 解码单样本 `58.95 μs` / 批量摊销 `0.247 μs`）。

---

### 2. 独立 B10 的 Macro 更高，是否影响 M1 的必要性？M1 在非对齐协议是否仍然具有充分的独立贡献？

数据来源：[standalone_b10_per_class.csv](file:///home/lyz/CARAT_research_20261213/final_four_supplement_audit_v3/standalone_b10_per_class.csv)。

- **逐类机制解释（为什么 `S6` 的 mAP 全面更高，Macro 却低于 `S3`？）**：
  - 在 **MOSEI 与 M³ED 的全部情绪类上，`S6` 的连续排序 AP 全部高于独立 B10（无一例外！）**：
    - `MOSEI_U Surprise`: `dAP = +0.66`，但 `dRec = −3.38`, `dF1 = −3.23`；
    - `MOSEI_U Fear`: `dAP = +1.48`，但 `dRec = −3.70`, `dF1 = −3.63`；
    - `MOSEI_A Surprise / Fear`: `dAP = +0.72 / +0.79`，但 `dRec = −2.61 / −3.79`, `dF1 = −2.28 / −3.46`；
    - `M3ED Disgust / Fear`: `dAP = +0.54 / +0.36`，但 `dRec = −3.55 / −1.32`, `dF1 = −2.12 / −2.22`；
    - 而常见/中频类（`MOSEI_U Sad +0.47, Anger +1.27, Disgust +0.25`；`M3ED Surprise +0.86, Anger +1.33`）的离散 F1 与 AP 同步提升。
  - **根本原因**：M1 提升了全类别（含极少数类）的连续概率排序质量，但标量概率融合 `(1-w)p_M1 + w p_M2` 稀释了独立 B10 在极少数类上的高召回率。这说明独立 B10 是强互补分支，但**不能替代 M1 提供的 Micro（`+0.749`）与全类别排序能力（`mAP +1.010`）**。
- **M1 的独立贡献充分成立**：在 Family A 联合 Holm 校正下，相对共享同等 M2+M3 的强对照 `S5 (C0+B10+C4_srr15)`，`S6 − S5` 在 ALL-9 上实现 **Micro `+0.270**`、Macro `+0.307**`、mAP `+0.552**`、Multi `+0.406**`、TruePairs `+16.51**` 五项全部 Holm 显著**；在 MOSEI 非对齐协议上更是全指标大幅领先。

---

### 3. CCA 检索、缺失特征重建、kNN 投票和额外训练容量分别有多少独立证据支持？

数据来源：[m1_matched_training_ablation.csv](file:///home/lyz/CARAT_research_20261213/final_four_supplement_audit_v3/m1_matched_training_ablation.csv)、[m1_mechanism_paired_bootstrap.csv](file:///home/lyz/CARAT_research_20261213/final_four_supplement_audit_v3/m1_mechanism_paired_bootstrap.csv)、[m1_factorial_effects.csv](file:///home/lyz/CARAT_research_20261213/final_four_supplement_audit_v3/m1_factorial_effects.csv)、[m1_missing_controls.csv](file:///home/lyz/CARAT_research_20261213/final_four_supplement_audit_v3/m1_missing_controls.csv)。

在 **4 组具备严格匹配训练对照的实验格**（`MOSEI-U TAILOR`、`MOSEI-A TAILOR`、`M³ED TAILOR` 完整 `R0..R5` + 2×2；`MOSEI-U LDDU` 完整 2×2，缺 `R2`）中，即使进入最终完整架构 **Tier 3（`+ B10 + C4_srr15`）**：

| 严格匹配实验格（Tier 3） | CCA 平均主效应 (`Micro / Macro / mAP`) | kNN 投票平均主效应 (`Micro / Macro / mAP`) | `R3−R1`（无投票 CCA vs 均值） | `R5−R4`（含投票 CCA vs 均值） |
|---|---|---|---|---|
| `mosei768_unaligned_lddu` | **+0.224*** / **+0.316*** / **+0.401*** | **+0.188*** / **+0.177*** / **+0.461*** | +0.322 / +0.407 / +0.554 | +0.127 / +0.226 / +0.248 |
| `mosei768_unaligned_tailor` | **+0.101*** / +0.093 / **+0.241*** | +0.024 / +0.056 / **+0.167*** | +0.115 / +0.048 / +0.318 | +0.086 / +0.137 / +0.163 |
| `mosei768_aligned_tailor` | +0.038 / +0.022 / **+0.093*** | −0.014 / −0.007 / **+0.090*** | +0.054 / −0.040 / +0.122 | +0.021 / +0.084 / +0.063 |
| `m3ed_tailor` | −0.031 / −0.031 / **+0.025*** | +0.022 / **+0.049*** / +0.022 | −0.048 / −0.044 / +0.029 | −0.014 / −0.019 / +0.020 |

- **CCA 语义检索（相对等容量均值填充 `R1` 与随机 donor `R2`）**：在 **4/4 组匹配实验上 mAP 均显著为正**（`+0.025*` 至 `+0.401*`）；在 MOSEI 非对齐两个底座上（LDDU & TAILOR），Micro 与 mAP 均显著正收益（LDDU Macro 亦显著 `+0.316*`）。
- **kNN 标签投票**：在 LDDU 非对齐上对 Micro/Macro/mAP 全面显著，在 TAILOR MOSEI-U/A 上显著提升 mAP，在 M³ED 上显著提升 Macro（`+0.049*`）；CCA 与投票的交互项在 mAP 上为负（次可加，两者共享部分检索信息，但叠加仍带来净增量）。
- **额外训练容量边界**：剩余 5 个实验格无匹配训练 `R1/R2` 权重（已全部记录于 [m1_missing_controls.csv](file:///home/lyz/CARAT_research_20261213/final_four_supplement_audit_v3/m1_missing_controls.csv) 并与 [m1_inference_only_sensitivity.csv](file:///home/lyz/CARAT_research_20261213/final_four_supplement_audit_v3/m1_inference_only_sensitivity.csv) 严格隔离）。

---

### 4. B10 相对 B1、B4，在匹配误报预算后是否仍有独立收益？

数据来源：[b10_budget_paired_bootstrap.csv](file:///home/lyz/CARAT_research_20261213/final_four_supplement_audit_v3/b10_budget_paired_bootstrap.csv)、[b10_budget_generalization.csv](file:///home/lyz/CARAT_research_20261213/final_four_supplement_audit_v3/b10_budget_generalization.csv)、[holm_correction.csv](file:///home/lyz/CARAT_research_20261213/final_four_supplement_audit_v3/holm_correction.csv)（Family B，48 项检验）。

| ALL-9 对照（`T0 = B10 Native`） | ΔMicro | ΔMacro | ΔmAP | ΔMulti | ΔTruePairs | ΔFalsePairs |
|---|---:|---:|---:|---:|---:|---:|
| `T0 vs T1`（B1 原生） | −0.100 (ns) | **−0.322** (**H***) | −0.104 (ns) | +0.087 (ns) | **−19.8** (**H***) | **−236.4** (**H***) |
| `T0 vs T2`（B4 原生） | +0.015 (ns) | **−0.235** (**H***) | +0.018 (ns) | **−0.366** (**H***) | **−26.6** (**H***) | **−288.8** (**H***) |
| `T0 vs T3`（B1 等 FalsePairs） | −0.102 (ns) | −0.135* (H:ns) | −0.104 (ns) | **+0.442*** (H:ns) | −3.4 (ns) | **−50.3** (**H***) |
| `T0 vs T4`（B4 等 FalsePairs） | −0.009 (ns) | −0.021 (ns) | +0.018 (ns) | **+0.118*** (H:ns) | −5.5* (H:ns) | **−35.7** (**H***) |
| `T0 vs T5`（B1 等单标签 FP） | −0.102 (ns) | −0.188* (H:ns) | −0.104 (ns) | **+0.358*** (H:ns) | −8.1* (H:ns) | **−98.9** (**H***) |
| `T0 vs T7`（B1 等预测总数） | −0.103 (ns) | −0.179* (H:ns) | −0.104 (ns) | **+0.380*** (H:ns) | −8.4* (H:ns) | **−91.4** (**H***) |

- **坦诚结论**：
  1. 在匹配验证集误报预算后，**普通 BCE (`B1`) 在 Micro（`+0.102` 不显著）和 Macro（`+0.135*`，Holm 校正后不显著）上略高于 B10**，不能宣称 B10 在等预算下全面压制 B1；
  2. **B10 保留了三项真实且可验证的优势**：(a) 在等 FalsePairs / FP / PredCount 预算下，B10 的 **Multi-F1 均高于 B1/B4**（`+0.442* / +0.118* / +0.358* / +0.380*`，未校正显著）；(b) **显著更低的验证→测试误报漂移**（即使 B1/B4 额外引入每组 **18 个**逐种子逐条件阈值，测试集上实际 FalsePairs 仍比 B10 高出 **`+50.3` / `+35.7`**，且通过 Family B Holm 校正！）；(c) B10 仅使用原生阈值 `0.25`，**零额外预算阈值**。

---

### 5. PairCount 的主要作用究竟是改善情绪对识别，还是控制预测数量？

- **两者兼有，但核心机制是“控制高基数方差（抑制过预测漂移）”，而非单独提升纯排序质量**：
  - 原生对比（`T0 vs T1/T2`）中，PairCount 将 FalsePairs 压低 `−236.4 ~ −288.8`（Holm 显著），但 mAP 与 B1/B4 无显著差异（`−0.104 / +0.018` 均不显著）；
  - 当强制把 B1/B4 匹配到与 B10 相同的预测总量（`T7/T8`）或单标签 FP（`T5/T6`）时，B10 仍比 B1 少 **`−91.4` / `−98.9` 个假情绪对**（Holm 显著）且 Multi-F1 更高（`+0.380*` / `+0.358*`），证明 PairCount 确实压低了逐句基数二阶矩 $\mathbb{E}[K(K-1)/2]$ 并改善了多情绪样本的共现分布稳定性。

---

### 6. 真正支持当前方法的最强实验结果是什么？

1. **全 9 组相对历史正式基线 `P0+D2` 全面显著提升**：`Micro +0.736**`、`Macro +1.454**`、`mAP +1.112**`、`Multi +1.188**`、`TruePairs +29.0**`（Family A 全部 Holm 显著），FalsePairs `−8.7` 不显著持平；
2. **三大模块各自均有硬核因果/机制证据**：M1 在 9 组 `S6−S5` 全部核心指标 Holm 显著、且在 4 组严格匹配训练消融中 CCA 相对均值 mAP 4/4 显著；M2 是最强模块（`Micro +1.278** / Macro +2.530** / mAP +2.463*`）；M3 (`C4_srr15`) 实现 9/9 组双涨、2×2×2 主效应 Micro/Macro 双显著、固定基数与等预算下独立 Macro 收益均通过 Holm 校正；
3. **未参与选型的外部 `MERP-U2` 跨架构迁移 20/24 项通过 Family D Holm 校正**（含完整系统相对原底座 6/6 显著、外部 M1 6/6 显著、外部 M3 3/3 点估计双涨且 Macro/Multi/TruePairs Holm 显著）。

---

### 7. 哪些结果对当前方法不利，必须诚实保留？

完整清单已记录于 [limitations.csv](file:///home/lyz/CARAT_research_20261213/final_four_supplement_audit_v3/limitations.csv)：
1. 独立 `B10 + C4_srr15` 的 ALL-9 Macro（`35.908`）高于完整模型（`35.131`），源于线性融合稀释了极少数类（Surprise/Fear/Disgust）召回（尽管完整模型所有类别的 AP 都更高）；
2. 在等误报预算下，`B1` 的 Macro 略高于 `B10`（`+0.135*`, Holm 不显著），`B10` 并非在所有指标上都压倒 `B1`；
3. `C4_srr15` 相对 `N0` 在完整模型上增加 `+143.0 (+3.8%)` FalsePairs，且 ALL-9 `A7−A3` Micro 提升（`+0.091`）未达显著（`p_holm=0.480`）；
4. M1 在 MOSEI-A 的离散 F1 增益偏弱（`aligned_tailor` 上为负，尽管 mAP `+0.238*` 为正），且 5/9 组缺少严格匹配训练的 `R1/R2` 权重；
5. `RAMer-inspired` 在 MOSEI-U/A 上 `E4−E3` 的 Macro 微跌（`−0.005 / −0.077`, 不显著）；
6. 多轮回顾性探索偏差、单骨干 checkpoint 设定、M³ED 测试集仅 11 部剧集。

---

### 8. MERP-U2 上 3/3 双涨是否成立？多少项达到 Holm 校正显著？

数据来源：[external_transfer_paired_bootstrap.csv](file:///home/lyz/CARAT_research_20261213/final_four_supplement_audit_v3/external_transfer_paired_bootstrap.csv)、[external_transfer_seed_stability.csv](file:///home/lyz/CARAT_research_20261213/final_four_supplement_audit_v3/external_transfer_seed_stability.csv)、[holm_correction.csv](file:///home/lyz/CARAT_research_20261213/final_four_supplement_audit_v3/holm_correction.csv)（Family D，24 项检验）。

- **点估计 3/3 全部双涨成立**：
  - `merp_U`：`Micro +0.132`（ns）、`Macro +0.318*`
  - `merp_A`：`Micro +0.221*`、`Macro +0.508*`
  - `merp_M`：`Micro +0.038`（ns）、`Macro +0.629*`
  - 逐组未校正显著：Micro 1/3、Macro 3/3。
- **MERP-3 同步分组 Bootstrap + Family D（24 项）Holm 校正**：**20 / 24 项达到 Holm 校正显著**！
  - `E4 − E0`（完整 vs 原底座）：`Micro +1.621**`、`Macro +4.070**`、`mAP +2.927**`、`Multi +4.720**`、`TruePairs +127.0**`、`FalsePairs +556.9**`（**6/6 Holm 显著**）；
  - `E4 − E2`（外部 M1 贡献）：`Micro +0.110**`、`Macro +0.210**`、`mAP +0.320**`、`Multi +0.291**`、`TruePairs +11.2**`、`FalsePairs +98.6**`（**6/6 Holm 显著**）；
  - `E4 − E3`（外部 M3 贡献）：`Micro +0.130*`（`p_holm=0.104` 不显著）、**`Macro +0.485**`**、**`Multi +0.615**`**、**`TruePairs +21.0**`**、**`FalsePairs +140.8**`**（4/6 Holm 显著，mAP 恒 0）；
  - `E4 − E5`（`C4_srr15` vs `N2`）：**`Micro +0.182**`**、`Macro +0.109`（ns）、**`Multi +0.399**`**、**`TruePairs +15.6**`**、**`FalsePairs +146.2**`**（4/6 Holm 显著）。
- **需区分**：外部迁移实现了**零重训复用 B10 与固定 M3 常数 `(0.5, 0.1, 0.15)`**，但仍需在外部验证集上拟合融合权重 `w` 与条件均值 `mu`（并非完全免验证集校准）。

---

### 9. 当前是否还有必须补充的实验？

- **没有“必须补充才能投稿”的阻断性实验。**
- 唯一可选的锦上添花项是 [m1_missing_controls.csv](file:///home/lyz/CARAT_research_20261213/final_four_supplement_audit_v3/m1_missing_controls.csv) 中记录的 `mosei768_unaligned_carat` 的 `R1/R2` 匹配训练（2 变体 × 3 种子 ≈ 15–20 分钟 GPU），但鉴于 `TAILOR` 已覆盖全部 3 协议的完整 `R0..R5`、`LDDU` 已覆盖 `MOSEI-U` 完整 2×2，边际信息增益很低，**不建议再补训**。

---

### 10. 当前是否可以正式结束实验阶段并进入论文准备？

- **可以。正式结束全部实验阶段（GO for Paper Preparation）。**
- 主方案 **`OrigM1 + SharedRaw B10 M2 + scalar w0 + C4_srr15 M3`**（附 **`OrigM1 + B10 + N2`** 低误报对照）的主表、2×2×2 消融、独立 B10 强基线、B1/B4/B10 等预算审计、M1 匹配训练机制消融、6 组外部迁移统计、真实 GPU 端到端效率与独立 NumPy 零误差校验已全部闭环。
