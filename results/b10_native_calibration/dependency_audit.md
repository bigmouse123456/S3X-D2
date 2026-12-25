# B10+R3 历史依赖审计报告（Stage 0 Dependency Audit）

> **研究性质声明**：本审计属于已有九组基准上的 **retrospective exploratory analysis**，完全基于静态源码与既有验证集配置/预测缓存，未重训任何模型、未修改任何历史文件、未改动正式方法 `P0+D2`。

---

## 1. 源码级依赖链追踪

检查 `/home/lyz/CARAT_research_20261213/m2_sharedraw_phase2/stage1_train_valid_screen.py`（第 116–157 行）、`m2_sharedraw_phase3/stage1_train_valid_lock.py`（第 244 行附近）与 `b10_decoder_compatibility/stageB_locked_test.py`：

1. **验证校准阶段（存在间接 `D1` 依赖）**：
   `fit_parallel_decoder_on_valid()` 中先以 `M1` 在固定阈值 `0.25` 下的验证集预测总量作为参考基数，逐条件拟合 `D1` 分位切点 `cuts`：
   ```python
   b_d1 = fused_va > cuts
   k_d1 = b_d1.sum(-1)
   ```
   随后在 **`k_d1`（而非原生 `k_native`）** 条件下网格搜索类别先验系数 `alpha`，以最大化验证集 `Macro-F1`（约束为 `Micro_valid(alpha) >= Micro_valid(D1) - 0.10`）。
   而在上一轮 `b10_decoder_compatibility` 中，历史候选 `R3`（本轮记作 `N1`）直接复用了这份已归档的 `D2 alpha`。因此存在显式的验证期依赖链：

   $$\text{M1 参考数量} \;\longrightarrow\; \text{D1 cuts} \;\longrightarrow\; \text{D1 } K_i \;\longrightarrow\; \alpha_{\text{archived}} \;\longrightarrow\; \text{R3 (N1)}$$

2. **测试推理阶段（无 `D1` 依赖）**：
   推理时 `R3` 仅使用融合概率 `p`、原生阈值 `0.25` 计算 `K_i = sum(p_i > 0.25)`，再用 `logit(p) - alpha * prior` 取 Top-`K_i`。推理阶段不读取 `M1` 参考数量、不读取 `D1 cuts`、不读取 `D1 K_i`。

3. **彻底解耦结论**：
   要真正声称新解码器“完全去除 `D1` 基数校准”，必须在验证集校准阶段也切断 `D1` 依赖，仅基于 `K_native = sum(p > 0.25)` 独立拟合 `alpha`（即本轮的 `N2`–`N5`）。

---

## 2. 九组原始 `alpha` 与原生基数下的验证集 Micro 约束核查

下表逐组列出 `N1`（历史 `B10+R3`，使用 `D1`-derived `alpha`）在原生基数 `K_native = sum(p > 0.25)` 下相对 `N0`（`B10+D0`，`alpha=0`）的验证集 Micro 变化，以及该原始 `alpha` 是否满足三级原生 Micro 保护约束：

| Cell | 原始 `D1`-derived `alpha` | Valid `Micro (N0)` | Valid `Micro (N1)` | `ΔMicro (N1 − N0)` | 满足 `≥ N0 − 0.10` | 满足 `≥ N0 − 0.05` | 满足 `≥ N0` |
|---|---:|---:|---:|---:|:---:|:---:|:---:|
| `mosei768_unaligned_carat` | 0.18 | 54.4001 | 54.2667 | −0.1334 | ❌ | ❌ | ❌ |
| `mosei768_unaligned_lddu` | 0.23 | 54.3093 | 54.2105 | −0.0989 | ✅ | ❌ | ❌ |
| `mosei768_unaligned_tailor` | 0.20 | 54.0167 | 53.8977 | −0.1190 | ❌ | ❌ | ❌ |
| `mosei768_aligned_carat` | 0.23 | 53.4715 | 53.3944 | −0.0771 | ✅ | ❌ | ❌ |
| `mosei768_aligned_lddu` | 0.24 | 53.3389 | 53.2328 | −0.1061 | ❌ | ❌ | ❌ |
| `mosei768_aligned_tailor` | 0.22 | 53.4681 | 53.4005 | −0.0676 | ✅ | ❌ | ❌ |
| `m3ed_carat` | 0.20 | 51.8545 | 51.7238 | −0.1306 | ❌ | ❌ | ❌ |
| `m3ed_lddu` | 0.23 | 52.3681 | 52.2881 | −0.0800 | ✅ | ❌ | ❌ |
| `m3ed_tailor` | 0.26 | 52.2197 | 52.0787 | −0.1410 | ❌ | ❌ | ❌ |
| **ALL-9 Mean / Pass** | **0.221** | **53.2719** | **53.1659** | **−0.1060** | **4/9** | **0/9** | **0/9** |

---

## 3. 核心审计结论

1. **验证期依赖属实且具实质影响**：`N1` 的 `alpha` 是在 `D1` 基数下拟合的，直接套用到原生 `K_native` 上时，**9/9 组验证集 Micro 全部下降**（均值 `−0.1060`），且 **5/9 组违反了原生基数下的 `Micro ≥ N0 − 0.10` 保护约束**（其中 `m3ed_tailor` 下降达 `−0.1410`，`mosei768_unaligned_carat` 达 `−0.1334`）。
2. **原生重拟合后完全合规**：在完全禁止读取 `D1 cuts / D1 K / D2 alpha` 的条件下，`N2` 在 9/9 组全部满足 `Micro_valid ≥ N0 − 0.10`（均值 `−0.092`），`N4` 在 9/9 组满足 `≥ N0 − 0.05`（均值 `−0.044`），`N5` 仅用单个全局标量 `alpha = 0.16` 即在 9/9 组满足平均降幅 `≤ 0.05`（实测 `−0.036`）且单组降幅 `≤ 0.10`。
3. **阶段 0 基线复现零误差**：`P0+D2`、`B10+D0`、`B10+D2`、`B10+R3`、`C0+B10+R3` 共 45 行（5 基线 × 9 组）独立复算与历史归档完全一致，`max_abs_diff = 0.00e+00`（见 `reproduction_check.json`）。
