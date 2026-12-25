# Final Four Supplement Audit Plan

**Directory**: `/home/lyz/CARAT_research_20261213/final_four_supplement_audit/`
**Nature**: Retrospective exploratory verification on previously used benchmarks (NO fresh blind-test claim; NO model retraining; NO modification of any historical directory, weight, prediction cache, or LOCK.json).

## Frozen Main Method & Controls
- **Main Candidate**: `OrigM1 + SharedRaw B10 M2 + scalar w0 + C4_srr15 M3` (`gamma=0.5, beta=0.1, rr=0.15, thr=0.25`, reusing exact `apply_c4_srr` from `final_unified_c4srr15_ablation/stageA_valid_cv_and_lock.py`).
- **Retained Controls**: `OrigM1 + B10 + N2`, historical formal `P0+D2`, frozen backbone `C0`.

## Four Supplements
1. **P0-1 (Standalone B10 Strong Baseline)**: Compare `S0..S8` across 9 cells (noting B10 is shared across the 3 backbones within each of the 3 protocols), with per-cell, per-protocol, Fix6, text-present/absent, per-class P/R/F1/AP, and efficiency comparisons.
2. **P0-2 (B1 / B4 / B10 Equal-Budget under `C4_srr15`)**: Compare `T0..T8` (`B10`, `B1`, `B4` native + strict post-rerank validation-fitted `FalsePairs`, `FP`, and `TotalPredCount` budget matches per cell × seed × condition) with full valid/test budget residual and generalization audit.
3. **P0-3 (M1 Core Mechanism Fair Ablation)**: Reuse all matched-training historical controls (`mosei768_unaligned_tailor`, `mosei768_aligned_tailor`, `m3ed_tailor` full `R0..R5` + 2×2; `mosei768_unaligned_lddu` `R0, R1, R3, R4, R5` + 2×2) across 3 tiers (`@0.25`, `+B10 @0.25`, `+B10+C4_srr15`) with both independent validation fitting and fixed-config sensitivity; keep inference-only/partial controls (`R3, R5` on remaining 5 cells) strictly separated and document all missing controls in `m1_missing_controls.csv`.
4. **P1-1 (External 6-Cell Transfer Statistics)**: Formal paired Bootstrap + Holm-Bonferroni + 3-seed stability for `E0..E5` on `MERP-U2` (adapted preprint, ×3) and `RAMer-inspired` (self-implemented, ×3), with external-validation-only `mu` and `w`.

## Two-Stage Execution & Lock Discipline
- **Stage A (`stageA_audit_valid_and_lock.py`)**: Strict ZERO test-label/test-prediction reads. Verifies `final_unified_c4srr15_ablation/LOCK.json` (19/19), generates `asset_manifest.csv`, `experiment_inventory.csv`, `m1_mechanism_inventory.csv`, fits all validation-only configs (`b10_budget_valid_configs.json`, `all_valid_configs.json`), and seals an immutable `LOCK.json` (fails if already exists).
- **Stage B (`stageB_locked_eval.py`)**: Verifies `LOCK.json` 100% (zero skips), logs all test inputs into `test_input_manifest.csv`, runs all 4 experiments with 2,000-resample synchronized grouped paired Bootstrap (`seed=126`, strict `[1:]`, finite-sample p-values, strict `bool(sd['sig'])`), runs pre-defined Family A–E Holm-Bonferroni corrections, and executes an independent pure-NumPy cross-check (`statistical_quality_check.json`).
