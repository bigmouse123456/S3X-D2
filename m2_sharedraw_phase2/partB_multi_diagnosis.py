"""Part B: Validation-Only Diagnosis of Multi-F1 Drop in P1_SharedRaw on M3ED.

Strictly uses validation splits ONLY (ZERO test reads).
Decomposes P0 vs P1_SharedRaw across:
  - Raw M2 output (@0.25)
  - Fused M1+M2 D0 (@0.25)
  - Cardinality-calibrated D1
  - Prior-reranked D2
Stratified by K_true in {K=0, K=1, K=2, K>=3, ALL_MULTI(K>=2)}.
Computes for true multi-emotion samples:
  - n_zero_hit, n_one_hit, n_two_plus_hit
  - mean_TP, mean_pred_K, example_F1 (Multi-F1)
  - mean_true_rank, second_true_recall, min_pos_score, max_neg_score
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

DIR = Path(__file__).resolve().parent
ROOT = DIR.parent
P1_DIR = ROOT / 'upstream_ranking_phase1'
PF9 = ROOT / 'paper_final_9cell'
S3X = ROOT / 's3x_all_matrix'
AUDIT = ROOT / 's3x_all_matrix_audit'

sys.path.insert(0, str(S3X))
sys.path.insert(0, str(AUDIT))
import core as c
import stats as st

CELLS = ('m3ed_carat', 'm3ed_lddu', 'm3ed_tailor')
SEEDS = (1, 2, 3)


def analyze_stage(p_score, b_pred, y, cell, arm, stage):
    """p_score: [S, 6, N, L] float; b_pred: [S, 6, N, L] bool; y: [N, L] int."""
    S, C, N, L = b_pred.shape
    k_true = y.sum(axis=-1)  # [N]
    tp_mat = (b_pred & (y == 1))  # [S, 6, N, L]
    tp_cnt = tp_mat.sum(axis=-1)  # [S, 6, N]
    k_pred = b_pred.sum(axis=-1)  # [S, 6, N]
    ex_f1 = 200.0 * tp_cnt / np.clip(k_pred + k_true[None, None, :], 1, None)

    # Ranks (1-indexed descending)
    order = (-p_score).argsort(axis=-1, kind='stable')
    ranks = order.argsort(axis=-1) + 1  # [S, 6, N, L]

    rows = []
    bins = [
        ('K=0', k_true == 0),
        ('K=1', k_true == 1),
        ('K=2', k_true == 2),
        ('K>=3', k_true >= 3),
        ('MULTI_K>=2', k_true >= 2),
    ]
    for bname, mask in bins:
        n_b = int(mask.sum())
        if n_b == 0:
            rows.append(dict(
                cell=cell, arm=arm, stage=stage, k_true_bin=bname, n_samples=0,
                n_zero_hit=0.0, n_one_hit=0.0, n_two_plus_hit=0.0,
                mean_TP=0.0, mean_pred_K=0.0, example_F1=0.0,
                mean_true_rank=0.0, second_true_recall=0.0,
                min_pos_score=0.0, max_neg_score=0.0,
            ))
            continue
        tp_b = tp_cnt[:, :, mask]  # [S, 6, nb]
        kp_b = k_pred[:, :, mask]
        f1_b = ex_f1[:, :, mask]
        y_b = y[mask]  # [nb, L]
        sc_b = p_score[:, :, mask, :]
        rk_b = ranks[:, :, mask, :]
        bp_b = b_pred[:, :, mask, :]

        n_zero = float((tp_b == 0).sum(axis=-1).mean())
        n_one = float((tp_b == 1).sum(axis=-1).mean())
        n_two = float((tp_b >= 2).sum(axis=-1).mean())

        pos_m = (y_b == 1)[None, None, :, :]
        neg_m = (y_b == 0)[None, None, :, :]
        mean_rk = float(rk_b[np.broadcast_to(pos_m, rk_b.shape)].mean())
        min_pos = float(np.where(pos_m, sc_b, np.inf).min(axis=-1).mean())
        max_neg = float(np.where(neg_m, sc_b, -np.inf).max(axis=-1).mean())

        # Second true emotion recall (for K_true >= 2): sort true positives by score descending,
        # check whether the 2nd highest-scoring true positive is predicted True!
        if bname in ('K=2', 'K>=3', 'MULTI_K>=2'):
            # Mask non-true labels to -inf, sort descending, pick index 1 (2nd true emotion)
            pos_sc = np.where(pos_m, sc_b, -np.inf)
            pos_ord = (-pos_sc).argsort(axis=-1, kind='stable')
            idx2 = pos_ord[..., 1]  # [S, 6, nb]
            s_i, c_i, n_i = np.indices(idx2.shape)
            sec_rec = float(bp_b[s_i, c_i, n_i, idx2].mean() * 100.0)
        else:
            sec_rec = float('nan')

        rows.append(dict(
            cell=cell, arm=arm, stage=stage, k_true_bin=bname, n_samples=n_b,
            n_zero_hit=n_zero, n_one_hit=n_one, n_two_plus_hit=n_two,
            mean_TP=float(tp_b.mean()), mean_pred_K=float(kp_b.mean()),
            example_F1=float(f1_b.mean()), mean_true_rank=mean_rk,
            second_true_recall=sec_rec, min_pos_score=min_pos, max_neg_score=max_neg,
        ))
    return rows


def main():
    print('=== Part B: M3ED Multi-F1 Drop Attribution (Validation-Only) ===', flush=True)
    y_va = np.load(ROOT / 'utt_valid.npz', allow_pickle=True)['y'].astype(int)
    p0_m2_va = np.stack([np.load(PF9 / f'm3ed_strict_m3/Clean_Causal{s}_valid.npz')['p'][:6] for s in SEEDS]).astype(np.float32)
    p1_m2_va = np.stack([np.load(P1_DIR / f'part2_m3ed_m2/P1_SharedRaw_s{s}_valid.npz')['p'][:6] for s in SEEDS]).astype(np.float32)
    cfgs = json.loads((P1_DIR / 'part2_m3ed_m2/part2_configs.json').read_text())

    all_rows = []
    for cell in CELLS:
        core_va = np.stack([np.load(S3X / cell / f's{s}_valid.npz')['core'][:6] for s in SEEDS]).astype(np.float32)
        knn_va = np.stack([np.load(S3X / cell / f's{s}_valid.npz')['prior'][:6] for s in SEEDS]).astype(np.float32)
        for arm, p_m2 in (('P0', p0_m2_va), ('P1_SharedRaw', p1_m2_va)):
            cfg = cfgs[cell][arm]
            p_base, p_fused = st.fuse((core_va, knn_va, p_m2), cfg['lam'], cfg['w'])
            cuts = np.asarray(cfg['cuts'], dtype=np.float64)[:, :, None, None]
            prior = np.asarray(cfg['prior'], dtype=np.float64)
            alpha = float(cfg['alpha'])
            d0 = p_fused > 0.25
            d1 = p_fused > cuts
            adj = st.logit(p_fused) - alpha * prior
            d2 = st.rank(adj, d1.sum(-1))

            for stg, sc, bp in [
                ('1_M2_raw_025', p_m2, p_m2 > 0.25),
                ('2_Fused_D0_025', p_fused, d0),
                ('3_Calib_D1', p_fused, d1),
                ('4_Rerank_D2', adj, d2),
            ]:
                all_rows.extend(analyze_stage(sc, bp, y_va, cell, arm, stg))

    out_p = DIR / 'multi_error_decomposition.csv'
    with out_p.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    print('\n--- M3ED 3-Backbone Mean on MULTI_K>=2 (Validation N_multi =', int((y_va.sum(-1) >= 2).sum()), ') ---')
    for stg in ('1_M2_raw_025', '2_Fused_D0_025', '3_Calib_D1', '4_Rerank_D2'):
        for arm in ('P0', 'P1_SharedRaw'):
            sub = [r for r in all_rows if r['stage'] == stg and r['arm'] == arm and r['k_true_bin'] == 'MULTI_K>=2']
            print(f"  {stg:14s} {arm:12s} | MultiF1={np.mean([r['example_F1'] for r in sub]):.3f} "
                  f"meanK={np.mean([r['mean_pred_K'] for r in sub]):.3f} meanTP={np.mean([r['mean_TP'] for r in sub]):.3f} "
                  f"0/1/2+hit={np.mean([r['n_zero_hit'] for r in sub]):.1f}/{np.mean([r['n_one_hit'] for r in sub]):.1f}/{np.mean([r['n_two_plus_hit'] for r in sub]):.1f} "
                  f"2ndRec={np.mean([r['second_true_recall'] for r in sub]):.2f}% trueRk={np.mean([r['mean_true_rank'] for r in sub]):.3f}")
    print('\n--- M3ED 3-Backbone Mean on K=1 (Validation N_single =', int((y_va.sum(-1) == 1).sum()), ') ---')
    for stg in ('1_M2_raw_025', '2_Fused_D0_025', '3_Calib_D1', '4_Rerank_D2'):
        for arm in ('P0', 'P1_SharedRaw'):
            sub = [r for r in all_rows if r['stage'] == stg and r['arm'] == arm and r['k_true_bin'] == 'K=1']
            print(f"  {stg:14s} {arm:12s} | exF1={np.mean([r['example_F1'] for r in sub]):.3f} "
                  f"meanK={np.mean([r['mean_pred_K'] for r in sub]):.3f} meanTP={np.mean([r['mean_TP'] for r in sub]):.3f}")
    print('\n[DONE Part B] Saved', out_p)


if __name__ == '__main__':
    main()
