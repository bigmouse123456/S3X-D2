# ICML Rebuttal P0 + P1 Supplement Suite (`icml_rebuttal_suite`)

All five P0 + P1 supplement experiments requested during independent ICML-style mock reviews are archived here with pre-test SHA-256 locks (`p1_1_LOCK.json`, `p1_2_LOCK.json`), 3 seeds, 6 fixed missing conditions (`TA, TV, AV, T, A, V`), and 2,000-resample video/drama-grouped paired Bootstrap (`seed=126`).

## Summary of Results

| Item | Experiment | Key Verified Outcome | Files |
|---|---|---|---|
| **P0-1** | Zero-text-leakage perturbation & utterance ID alignment | `0` train/valid/test group overlap on MOSEI (`2,249/300/676`) & M³ED (`38/7/11`); live `10^4` text noise perturbation on `AV/A/V` gives `max_abs_diff = 0.0` (6/6) | `p0_1_leak_and_id.json` |
| **P0-2** | 9-cell full `mAP`, per-seed breakdown, Fixed-C0-K | `Full (S3-X+D2) − C0+M2+M3` `ΔmAP`: **9/9 positive, 8/9 significant** (`+0.180` to `+1.329*`) | `p0_2_map_9cell.csv`, `p0_2_per_seed.csv`, `p0_2_fixed_k.csv` |
| **P0-3** | Text-missing (`AV/A/V`) Equal-FP/Equal-FalsePair + M³ED 11-drama LODO | Text-missing EqFP/EqFPair vs `C0`: **9/9 Macro significant**, **9/9 Micro positive**, **8/9 TruePairs significant**; M³ED LODO: **11/11 positive** across all 3 backbones | `p0_3_notext_eqfp.csv`, `p0_3_m3ed_lodo.csv` |
| **P1-1** | M1 2×2 factorial (`Mean Donor + kNN` added on TAILOR × 3) | With kNN ON for both arms, `(CCA+kNN) − (Mean+kNN)` significantly improves **`mAP` on 3/3 protocols** (`+0.260*`, `+0.124*`, `+0.046*`) and Micro/Macro (`+0.319* / +0.830*`) on Unaligned MOSEI | `p1_1_2x2_table.csv`, `p1_1_2x2_paired.csv`, `p1_1_LOCK.json` |
| **P1-2** | M2 same-architecture history content ablation (`ZeroHist_SameArch` 3-seed retrain + 10-rep `CrossSrc10_Matched`) | `Real − ZeroHist_SameArch`: **4/4 `ΔmAP` significant** (`+0.422*` to `+0.977*`), 4/4 Micro positive; `Real − CrossSrc10_Matched`: **8/8 Micro & Macro significant** (`+0.766*` to `+1.959*`) | `p1_2_m2_same_arch/p1_2_results.csv`, `p1_2_m2_same_arch/p1_2_LOCK.json` |

## Reproduction Scripts
- `icml_rebuttal_suite/run_p0_and_p1_1.py` (CPU-only, zero retraining)
- `icml_rebuttal_suite/run_p1_2_m2_same_arch.py` (3-seed `ZeroHistCleanCtxHead` + 10-rep cross-source replacement)
