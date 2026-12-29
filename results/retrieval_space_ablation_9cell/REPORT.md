# 9-Cell Fair Retrieval-Space Ablation Report (`Raw Cosine`, `Centered Cosine`, `PCA-48`, `MCCA-48`)

Independent directory: `/home/lyz/CARAT_research_20261213/retrieval_space_ablation_9cell/`  
Protocol: **All 9 official settings** (3 backbones: CARAT, LDDU, TAILOR × 3 protocols: MOSEI-U, MOSEI-A, M³ED), **3 random seeds**, **Fix6 missing conditions**, **fixed Top-16 & `temp=0.08`**, identical cross-group donor exclusion, exact `s3x_all_matrix/core.py:157` centering + L2-normalization preprocessing, **matched 3-seed M1 adapter training (`81` new M1 weights) for every non-CCA retrieval space**, identical validation fitting (`lam`, `w`, `alpha`), and **2,000-draw synchronized video/drama-grouped paired Bootstrap (`seed=126`)**.

- Exact `MCCA_48` kNN parity vs locked archive: **`max_diff = 0.00e+00` across all 9/9 cells**.

---

## 1. Retrieval & Missing-Modality Donor Quality (ALL-9 Mean)

Source: `retrieval_quality_9cell.csv`.

| Retrieval Space | Donor Label Cos ↑ | Donor Label Jac ↑ | Centered Donor Recon Cos ↑ | Donor MSE ↓ | kNN mAP ↑ |
|---|---:|---:|---:|---:|---:|
| `Raw Cosine` | **0.6294** | 0.2852 | 0.2398 | 0.0770 | 31.633 |
| `Centered Cosine` | 0.6277 | **0.2930** | 0.2594 | 0.0769 | 31.646 |
| `PCA-48` | 0.6277 | 0.2917 | 0.2578 | 0.0770 | 31.591 |
| **`MCCA-48 (Ours)`** | 0.6249 | 0.2841 | **0.2918** | **0.0759** | **31.779** |

- `PCA-48` gives **zero gain** over `Centered Cosine` on missing-modality feature reconstruction (`0.2578 vs 0.2594`), whereas `MCCA-48` improves directional missing-modality alignment to **`0.2918`** (**+13.2%** over `PCA-48`, **+21.7%** over `Raw Cosine`) and achieves the lowest MSE (`0.0759`).

---

## 2. Downstream Performance Across 3 Stages (ALL-9, MOSEI-6, M³ED)

Source: `retrieval_space_summary_9cell.csv`, `retrieval_space_paired_bootstrap.csv`.

### 2.1 ALL-9 Mean (9 Cells × 3 Seeds × 6 Fix6 Conditions)

| Stage | Retrieval Space | `Micro` | `Macro` | `mAP` | `Multi` | `FalsePairs ↓` |
|---|---|---:|---:|---:|---:|---:|
| `kNN Only` | `Raw Cosine` | **49.893** | 34.065 | 31.633 | 49.156 | **5449.3** |
| | `Centered Cosine` | 49.807 | 34.510 | 31.646 | 50.344 | 5669.0 |
| | `PCA-48` | 49.827 | 34.555 | 31.591 | **50.409** | 5687.8 |
| | `MCCA-48 (Ours)` | 49.509 | **34.728** | **31.779** | 50.131 | 5771.5 |
| **`Matched M1`** | `Raw Cosine` | 51.835 | 31.326 | 34.050 | 48.209 | **3803.3** |
| *(Matched-trained)* | `Centered Cosine` | 51.971 | 32.029 | 34.249 | 48.856 | 3977.8 |
| | `PCA-48` | 51.923 | 31.987 | 34.240 | 48.843 | 4000.4 |
| | **`MCCA-48 (Ours)`** | **52.347** | **32.665** | **34.943** | **49.062** | 3931.1 |
| **`Full DSER`** | `Raw Cosine` | 53.413 | 35.084 | 37.125 | 51.319 | **3767.5** |
| *(M1 + B10 + N2)* | `Centered Cosine` | 53.459 | 35.117 | 37.188 | 51.439 | 3816.6 |
| | `PCA-48` | 53.472 | 35.140 | 37.182 | 51.485 | 3828.5 |
| | **`MCCA-48 (Ours)`** | **53.599** | **35.314** | **37.406** | **51.578** | 3784.3 |

### 2.2 Paired Grouped Bootstrap (`MCCA-48 − Baseline`, ALL-9, 2,000 Draws, `seed=126`)

| Stage | Contrast | `ΔMicro` [95% CI] | `ΔMacro` [95% CI] | `ΔmAP` [95% CI] |
|---|---|---|---|---|
| `kNN Only` | `MCCA-48 − Raw` | `−0.384* [−0.621, −0.130]` | `+0.662* [+0.357, +0.981]` | `+0.146 [−0.129, +0.412]` |
| | `MCCA-48 − Centered` | `−0.298* [−0.468, −0.123]` | `+0.218 [−0.027, +0.453]` | `+0.134 [−0.122, +0.379]` |
| | `MCCA-48 − PCA-48` | `−0.318* [−0.494, −0.141]` | `+0.173 [−0.071, +0.415]` | `+0.188 [−0.067, +0.441]` |
| **`Matched M1`** | `MCCA-48 − Raw` | **`+0.511* [+0.360, +0.667]`** | **`+1.339* [+1.146, +1.524]`** | **`+0.893* [+0.724, +1.053]`** |
| | `MCCA-48 − Centered` | **`+0.375* [+0.267, +0.478]`** | **`+0.636* [+0.487, +0.784]`** | **`+0.694* [+0.552, +0.833]`** |
| | `MCCA-48 − PCA-48` | **`+0.424* [+0.319, +0.526]`** | **`+0.678* [+0.522, +0.835]`** | **`+0.703* [+0.558, +0.843]`** |
| **`Full DSER`** | `MCCA-48 − Raw` | **`+0.186* [+0.129, +0.248]`** | **`+0.231* [+0.159, +0.312]`** | **`+0.281* [+0.223, +0.339]`** |
| | `MCCA-48 − Centered` | **`+0.141* [+0.092, +0.190]`** | **`+0.198* [+0.131, +0.269]`** | **`+0.218* [+0.166, +0.269]`** |
| | `MCCA-48 − PCA-48` | **`+0.127* [+0.083, +0.173]`** | **`+0.174* [+0.111, +0.246]`** | **`+0.224* [+0.169, +0.275]`** |

*(All 18/18 tests across `Matched M1` and `Full DSER` achieve `p = 0.0010*`, surviving Holm-Bonferroni correction at `p_holm < 0.02`.)*

### 2.3 Dataset Breakdown (`MOSEI-6` vs `M³ED`)

- **MOSEI-6**: `MCCA-48` strongly outperforms `PCA-48` in both `Matched M1` (`mAP 36.851 vs 35.988, +0.863`; `Macro +0.863`; `Micro +0.557`) and `Full DSER` (`mAP 39.311 vs 39.031, +0.280`; `Macro +0.239`; `Micro +0.155`; `FalsePairs 4758.6 vs 4833.5, −74.9`).
- **M³ED-3**: Even though `MCCA-48` trails slightly on pure `kNN Only` mAP (`27.578 vs 27.732`), once matched M1 feature reconstruction is trained, **`MCCA-48` leads ALL 4 spaces on M³ED too** — both in `Matched M1` (`mAP 31.128 vs 30.744, +0.384`; `Macro 30.423 vs 30.117`; `Micro 50.688 vs 50.532`) and in `Full DSER` (`mAP 33.597 vs 33.484`; `Micro 51.519 vs 51.447`; `Macro 32.300 vs 32.256`; `Multi 45.584 vs 45.478`).

---

## 3. Mechanism Conclusion

1. **Why MCCA works (and why PCA-48 fails to match it)**: `PCA-48` maximizes within-modality variance (retaining modality-specific speaker/background directions) and performs no better than unprojected `Centered Cosine`. In contrast, regularized `MCCA-48` maximizes **cross-modal covariance** between visible and missing views, yielding donors with substantially higher missing-modality directional alignment (`Centered Recon Cos: 0.2918 vs 0.2578`).
2. **Feature reconstruction is where MCCA's advantage materializes**: Pure kNN label voting shows only modest, non-significant mAP differences (`+0.188, p=0.146`), whereas matched-trained M1 reconstruction amplifies MCCA's cross-modal alignment into a highly significant **`+0.703* mAP / +0.678* Macro / +0.424* Micro`** gain over `PCA-48`, which carries directly into **Full DSER** (`+0.224* mAP / +0.174* Macro / +0.127* Micro`, all `p=0.0010*`, with `−44.2` fewer FalsePairs than `PCA-48`).
