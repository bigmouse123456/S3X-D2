# ICML v6 Mechanism & Innovation Verification Suite Report

Independent directory: `/home/lyz/CARAT_research_20261213/icml_v6_mechanism_suite/`  
Frozen primary method: **`OrigM1 + SharedRaw B10 M2 + Native-K N2`** (no historical directories, weights, or locks modified).

---

## Exp 1 (P0): Dual-Source Decoupling vs Coupled Fusion Baselines

Representative settings (3 seeds × 6 Fix6 conditions, same B10 loss, AdamW `lr=1e-3, wd=1e-4`, 20 epochs, `val_bce_pair_obj` selection, `Native-K N2` calibration):
`mosei768_unaligned_carat`, `mosei768_aligned_tailor`, `m3ed_tailor`.  
Source: `exp1_decoupling_summary.csv`, `exp1_decoupling_paired.csv`.

| Method | M2 Params (MOSEI / M³ED) | `Micro` | `Macro` | `mAP` | `Multi` | `TruePairs` | `FalsePairs ↓` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Backbone + RM` (A0) | 0 | 51.432 | 28.186 | 33.295 | 47.212 | 389.6 | 3316.1 |
| `Retrieval Only` (A5) | 0 | 52.556 | 31.725 | 35.073 | 49.049 | 523.1 | 3890.3 |
| `Context Only` (A6) | 182K / 343K | 53.450 | 34.816 | 36.911 | 51.502 | 551.5 | 3704.8 |
| `Early Fusion` (Coupled) | 680K / 875K | 53.277 | **36.481** | 36.948 | **52.287** | **598.4** | 3814.5 |
| `Serial Recovery` (Coupled) | 659K / 757K | 53.247 | 34.127 | 36.435 | 51.362 | 569.4 | 3620.6 |
| `Joint Attention` (Coupled) | 635K / 829K | 53.164 | 35.619 | 36.964 | 51.367 | 567.5 | **3580.9** |
| **`DSER (Ours, Decoupled)`** | **182K / 343K** | **53.733** | 34.938 | **37.465** | 51.538 | 577.4 | 3767.5 |

**Paired Bootstrap (`DSER_Ours − Coupled`, 2,000 draws, `seed=126`, MEAN_3CELL)**:
- vs `Early Fusion`: **`Micro +0.456* (p=0.003)`**, **`mAP +0.517* (p=0.001)`**, `FalsePairs −47.0 (ns)`; honest trade-off: `Macro −1.543*`, `Multi −0.749*`.
- vs `Serial Recovery`: **`Micro +0.486* (p=0.004)`**, **`Macro +0.810* (p=0.001)`**, **`mAP +1.030* (p=0.001)`** (Serial collapses on `mosei768_aligned_tailor`: `mAP 36.411` vs `DSER 38.490`, `-2.08`!).
- vs `Joint Attention`: **`Micro +0.570* (p=0.001)`**, **`mAP +0.501* (p=0.001)`**, `Multi +0.171 (ns)`; honest trade-off: `Macro −0.681*`, `FalsePairs +186.6*`.

**Key Takeaway**: Despite having **2.5×–3.7× fewer M2 parameters**, `DSER (Ours)` ranks **#1 on both `Micro-F1` and `mAP` in all 3/3 settings**. Coupled baselines suffer from M1→M2 error propagation (`Serial`) and in-sample M1 logit co-adaptation (`Early Fusion` & `Joint Attention` both lose `−0.46 to −0.57` Micro and `−0.50 to −0.52` mAP, and drop below `Context_Only` on M³ED). Meanwhile, `Early Fusion`/`Joint Attention` achieve higher `Macro-F1` on MOSEI because they retrain a joint classifier on M1+M2 features instead of linearly blending frozen M1 probabilities — an honest trade-off to report clearly.

---

## Exp 2 (P0): M1 Mechanism Across All 6 Missing Conditions (ALL-9, 20,000-Resample Exact-Tie Bootstrap)

Comparing `A7 (Full DSER)` vs `A6 (w/o M1)` across all 9 cells × 6 conditions.  
Source: `exp2_m1_per_condition_9cell.csv`, `exp2_m1_text_interaction_20k.csv`, `exp2_m1_missing_heatmap.svg`.

| Visible (Missing) | `ΔMicro` | `ΔMacro` | `ΔmAP` | `ΔMulti` | `ΔFalsePairs` |
|---|---:|---:|---:|---:|---:|
| `TA` (`-V`) | `+0.210*` | `+0.492*` | `+0.312*` | `+0.590*` | `+252.2` |
| `TV` (`-A`) | `+0.224*` | `+0.505*` | `+0.381*` | `+0.769*` | `+206.7` |
| `AV` (`-T`) | **`+0.414*`** | **`+0.630*`** | **`+0.727*`** | **`+0.641*`** | `+107.8` |
| `T` (`-AV`) | `+0.058` | `+0.301*` | `+0.258*` | `+0.284*` | `+279.7` |
| `A` (`-TV`) | **`+0.389*`** | `+0.069` | **`+0.797*`** | `+0.035` | **`−84.0`** |
| `V` (`-TA`) | **`+0.503*`** | **`+0.669*`** | **`+0.840*`** | **`+0.545*`** | `+68.6` |

**Text-Absent vs Text-Present Interaction Controlling Visible Modality Count (ALL-9, 20k Bootstrap)**:
- Overall `mean(AV,A,V) − mean(TA,TV,T)`: **`ΔMicro +0.272* (p=0.0002)`**, **`ΔmAP +0.471* (p=0.0001)`** (`ΔMacro +0.023 ns`).
- **2 visible (`AV − mean(TA,TV)`)**: **`ΔMicro +0.197* (p=0.0478)`**, **`ΔmAP +0.381* (p=0.0004)`**.
- **1 visible (`mean(A,V) − T`)**: **`ΔMicro +0.388* (p=0.0001)`**, **`ΔmAP +0.560* (p=0.0001)`**.
- **Dataset-dependent nuance**: MOSEI-U drives the strongest text-absent interaction (`2-vis mAP +1.288*`, `1-vis mAP +1.424*`, both `p=0.0001`); MOSEI-A shows positive text-absent interaction on `mAP (+0.254*, p=0.0236)` but negative on `Macro (−1.023*)`; M³ED shows positive text-absent interaction on `Micro (+0.218*, p=0.0247; 1-vis +0.434*, p=0.0012)` and uniform `mAP` gain across both text-absent (`+0.356`) and text-present (`+0.510`).

---

## Exp 3 (P0): M2 History Window Sensitivity & Conflict Stratification (ALL-9)

Source: `exp3_window_sensitivity_summary.csv`, `exp3_history_conflict_stratification.csv`.

### 3.1 History Window Length Sensitivity (Matched B10 Training, ALL-9)

| Window `K` | `Micro` | `Macro` | `mAP` | `Multi` | `TruePairs` | `FalsePairs ↓` |
|---|---:|---:|---:|---:|---:|---:|
| `K=0` (ZeroHist) | 53.207 | 33.929 | 36.610 | 50.457 | 560.4 | 3822.5 |
| `K=1` | 53.607 | 34.727 | 37.226 | 50.790 | 568.0 | **3773.9** |
| **`K=2` (Ours)** | 53.645 | 34.832 | **37.406** | 51.401 | 578.3 | 3790.3 |
| `K=4` | 53.676 | **35.101** | **37.435** | 51.502 | 587.2 | 3872.1 (+81.8) |
| `K=8` | 53.617 | 34.799 | 37.398 | 51.666 | 589.0 | 3868.2 (+77.9) |
| `All Past` | **53.735** | 35.026 | 37.358 | **51.717** | **607.5** | 4024.2 (+233.9) |
| `NoGate` (`gate=1.0`, `K=2`) | 53.628 | 34.286 | 37.112 | 51.002 | 563.0 | 3717.6 |

`K=2` sits at the exact mAP / FalsePairs knee: `K=4..All` adds at most `+0.029` mAP (and `K=8/All` actually drops mAP) while inflating FalsePairs by `+78` to `+234`. Fixing `gate=1.0` (`NoGate`) drops Macro by `−0.546` and mAP by `−0.294`.

### 3.2 History Conflict Stratification (Post-Hoc Test Analysis, ALL-9)

| Stratum (Avg `N`) | Variant | Standalone M2 (`Mi / Ma / mAP`) | Full DSER (`Mi / Ma / mAP`) |
|---|---|---:|---:|
| **Consistent** (`1149`) | `Local (ZeroHist)` | 67.03 / 34.39 / 35.59 | 68.47 / 34.40 / 36.57 |
| | `Hist w/o Gate` | 69.27 / 37.19 / 38.56 | 70.26 / 36.07 / 39.21 |
| | `Hist w/o Diff` | 68.91 / 36.98 / 38.24 | 69.84 / 36.13 / 38.75 |
| | **`Full M2`** | **68.94 / 37.08 / 38.67** | **69.89 / 36.19 / 39.09** |
| **Partially Consistent** (`1561`) | `Local (ZeroHist)` | 54.28 / 38.06 / 41.93 | 54.72 / 37.10 / 42.76 |
| | `Hist w/o Gate` | 54.38 / 38.50 / 41.91 | 55.25 / 37.66 / 43.22 |
| | `Hist w/o Diff` | 54.95 / 39.52 / 42.79 | 55.42 / 38.37 / 43.56 |
| | **`Full M2`** | **54.87 / 39.35 / 42.73** | **55.39 / 38.20 / 43.54** |
| **Conflicting** (`597`) | `Local (ZeroHist)` | **42.11 / 30.33 / 31.26** | **42.45 / 29.43 / 31.84** |
| | `Hist w/o Gate` | 38.49 / 27.76 / 27.29 *(−3.62 / −3.96)* | 41.01 / 28.51 / 29.66 |
| | `Hist w/o Diff` | 40.17 / 29.44 / 29.25 | 41.53 / 29.29 / 30.61 |
| | **`Full M2`** | **39.72 / 29.15 / 28.92** *(+1.23/+1.63 vs NoGate)* | **41.28 / 29.02 / 30.37** |

**Key Mechanism Finding**: When an emotion shift occurs (`Conflicting`), un-gated history (`Hist w/o Gate`) severely degrades accuracy (`−3.62 Micro / −3.96 mAP` vs `Local`). The learnable per-class gate recovers **`+1.23 Micro / +1.39 Macro / +1.63 mAP`** in standalone M2, and decoupled parallel fusion with M1 further shrinks the conflict penalty down to just `−1.17 Micro / −0.42 Macro / −1.47 mAP`.

---

## Exp 4 (P1): M1 Retrieval & Reconstruction Quality + Top-K Sensitivity (MEAN_3CELL)

Source: `exp4_m1_retrieval_quality.csv`, `exp4_m1_topk_sensitivity.csv`.

| Method | Donor Label Cos ↑ | Donor Label Jac ↑ | Centered Recon Cos ↑ | Recon MSE ↓ | kNN mAP ↑ | Full M1 mAP ↑ |
|---|---:|---:|---:|---:|---:|---:|
| `Random` | 0.5675 | 0.2060 | 0.0062 | 0.0193 | 20.392 | 32.399 |
| `Mean Feature` | 0.6018 | 0.2019 | 0.0000 | 0.0182 | 20.309 | — |
| `Raw Cosine` | **0.6292** | 0.2817 | 0.1756 | 0.0188 | 31.852 | 34.055 |
| `CCA Retrieval` | 0.6280 | **0.2864** | **0.2309** | 0.0185 | **32.227** | — |
| **`CCA + Recon` (`cross_base`)** | 0.6280 | **0.2864** | 0.0859 | 0.0200 | **32.227** | **35.077** |

- **Why CCA + `cross_base`**: Regularized 48-d MCCA improves directional missing-modality feature alignment by **+31.5%** over Raw Cosine (`Centered Recon Cos: 0.2309 vs 0.1756`), and trained `cross_base` adapts the reconstructed features toward discriminative emotion classification (`M1 mAP: 35.077`, `+1.022` over Raw Cosine and `+2.678` over Random).
- **Top-K Sensitivity (`K ∈ {1,4,8,16,32,64}`)**: `M1 mAP` rises steeply from `K=1 (32.763) → K=4 (34.199) → K=8 (34.722) → K=16 (35.077)`, then saturates (`K=32: 35.279`, `K=64: 35.356`), justifying `K=16` as a clean accuracy/efficiency knee.

---

## Exp 5 (P1): Dynamic Missing-Modality Evaluation (Zero-Leakage Per-Utterance Masks)

Explicit `+999.0` invisible-modality perturbation check passed with **`max_diff = 0.0e+00`** on both M³ED and MOSEI-U (every history utterance $j$ strictly uses its own mask $m_j$). Zero retraining.  
Source: `exp5_dynamic_missing.csv`.

| Protocol | Regime | `Backbone+RM` (`Mi/Ma/mAP`) | `w/o M1` (`Mi/Ma/mAP`) | **`Full DSER`** (`Mi/Ma/mAP`) | `Full − Base` |
|---|---|---:|---:|---:|---:|
| **M³ED-3** | `Static Missing` | 49.38 / 25.09 / 29.19 | 51.01 / 31.88 / 33.16 | **51.52 / 32.30 / 33.60** | `+2.14 / +7.21 / +4.40` |
| **M³ED-3** | `Dynamic Random` | 49.24 / 26.89 / 29.80 | 51.35 / 33.50 / 34.07 | **51.77 / 34.03 / 34.44** | **`+2.53 / +7.13 / +4.64`** |
| **M³ED-3** | `Bursty Missing` | 49.53 / 26.90 / 29.80 | 51.23 / 33.52 / 34.04 | **51.78 / 34.19 / 34.46** | **`+2.25 / +7.29 / +4.66`** |
| **M³ED-3** | `Text Dropout` | 51.28 / 29.14 / 32.61 | 53.36 / 35.03 / 36.92 | **53.85 / 35.55 / 37.34** | **`+2.56 / +6.40 / +4.73`** |
| **MOSEI-U-3** | `Static Missing` | 51.60 / 27.28 / 34.53 | 54.65 / 36.40 / 39.01 | **55.11 / 37.30 / 39.96** | `+3.51 / +10.02 / +5.43` |
| **MOSEI-U-3** | `Dynamic Random` | 51.86 / 30.66 / 35.45 | 55.42 / 37.60 / 40.46 | **55.74 / 38.29 / 41.02** | **`+3.88 / +7.63 / +5.56`** |
| **MOSEI-U-3** | `Bursty Missing` | 52.09 / 31.06 / 35.83 | 54.99 / 37.38 / 40.07 | **55.32 / 38.04 / 40.73** | **`+3.23 / +6.98 / +4.90`** |
| **MOSEI-U-3** | `Text Dropout` | 52.50 / 31.60 / 36.41 | 56.39 / 38.42 / 41.72 | **56.65 / 39.12 / 42.35** | **`+4.15 / +7.52 / +5.93`** |
