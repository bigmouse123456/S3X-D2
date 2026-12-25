"""Part A: Validation-Only 2nd-Order Cardinality Moments & Exact Delta FalsePairs Decomposition.

Strictly uses ONLY archived validation predictions & configs (ZERO test reads).
Analyzes P0, B1, B3, B4, B5 across all 9 cells, D0/D1/D2 decoders,
protocols (MOSEI_U, MOSEI_A, M3ED), backbones, Fix6 conditions, and K_true bins.

Verifies exact per-(seed, condition) identity:
    E[C(K,2)] = (Var(K) + E[K]^2 - E[K]) / 2
and exact pairwise decomposition:
    Delta FalsePairs = Delta PredictedPairs - Delta TruePairs
    Delta PredictedPairs = N * [0.5 * Delta Var(K) + 0.5 * Delta(E[K]^2) - 0.5 * Delta E[K]]
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

DIR = Path(__file__).resolve().parent
ROOT = DIR.parent
P2_DIR = ROOT / 'm2_sharedraw_phase2'
P1_DIR = ROOT / 'upstream_ranking_phase1'
S3X = ROOT / 's3x_all_matrix'
AUDIT = ROOT / 's3x_all_matrix_audit'

sys.path.insert(0, str(S3X))
sys.path.insert(0, str(AUDIT))
sys.path.insert(0, str(P2_DIR))

import core as c
import stats as st
from stage1_train_valid_screen import ALL_CELLS, PROTO_FOR_CELL, load_p0_m1_m2_valid

SEEDS = (1, 2, 3)
ARMS = ('A0_P0', 'B1', 'B3', 'B4', 'B5')


def write_csv(path: Path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def load_arm_valid_m2(proto: str, arm: str, p0d):
    if arm == 'A0_P0':
        return p0d['ctx_p0']
    if proto == 'M3ED' and arm == 'B1':
        return np.stack([np.load(P1_DIR / f'part2_m3ed_m2/P1_SharedRaw_s{s}_valid.npz')['p'][:6] for s in SEEDS]).astype(np.float32)
    return np.stack([np.load(P2_DIR / 'models' / proto / f'{arm}_s{s}_valid.npz')['p'][:6] for s in SEEDS]).astype(np.float32)


def compute_moment_stats(b_mask: np.ndarray, y: np.ndarray, sample_mask=None):
    """b_mask: [S, C, N, L] bool; y: [N, L] int. Computes per-(s,c) moments then averages equally."""
    if sample_mask is not None:
        b = b_mask[:, :, sample_mask, :]
        yy = y[sample_mask]
    else:
        b = b_mask
        yy = y
    S, C, N, L = b.shape
    if N == 0:
        return None
    k = b.sum(axis=-1).astype(np.float64)  # [S, C, N]
    kt = yy.sum(axis=-1).astype(np.float64)  # [N]
    tp = (b & (yy == 1)).sum(axis=-1).astype(np.float64)  # [S, C, N]

    # Per-(s, c) statistics
    ek = k.mean(axis=-1)  # [S, C]
    ek2 = (k ** 2).mean(axis=-1)
    vark = ek2 - ek ** 2  # population variance per-(s,c) -> exact algebraic identity!
    ec2 = (k * (k - 1.0) / 2.0).mean(axis=-1)
    identity_err = float(np.max(np.abs(ec2 - 0.5 * (vark + ek ** 2 - ek))))
    assert identity_err < 1e-10, f'Moment identity error: {identity_err}'

    pred_pairs = (k * (k - 1.0) / 2.0).sum(axis=-1)  # [S, C]
    true_pairs = (tp * (tp - 1.0) / 2.0).sum(axis=-1)
    false_pairs = pred_pairs - true_pairs
    gold_pairs = float((kt * (kt - 1.0) / 2.0).sum())

    pair_prec = float((100.0 * true_pairs / np.clip(pred_pairs, 1.0, None)).mean())
    pair_rec = float(100.0 * true_pairs.mean() / max(1.0, gold_pairs)) if gold_pairs > 0 else float('nan')

    return dict(
        N=N,
        MeanPredK=float(ek.mean()),
        VarPredK=float(vark.mean()),
        E_K2=float(ek2.mean()),
        E_K_sq_mean=float((ek ** 2).mean()),
        E_C_K_2=float(ec2.mean()),
        P_K0=float((k == 0).mean() * 100.0),
        P_K1=float((k == 1).mean() * 100.0),
        P_K2=float((k == 2).mean() * 100.0),
        P_K3p=float((k >= 3).mean() * 100.0),
        PredPairs=float(pred_pairs.mean()),
        TruePairs=float(true_pairs.mean()),
        FalsePairs=float(false_pairs.mean()),
        PairPrec=pair_prec,
        PairRec=pair_rec,
        K_MAE=float(np.abs(k - kt[None, None, :]).mean()),
        Overpred=float((k > kt[None, None, :]).mean() * 100.0),
        Underpred=float((k < kt[None, None, :]).mean() * 100.0),
        identity_max_err=identity_err,
    )


def pair_count_proxy_error(p: np.ndarray, y: np.ndarray):
    """Compute continuous C_hat = 0.5*((sum p)^2 - sum p^2) vs C_true = K*(K-1)/2 error."""
    p64 = p.astype(np.float64)
    c_hat = 0.5 * (p64.sum(axis=-1) ** 2 - (p64 ** 2).sum(axis=-1))
    kt = y.sum(axis=-1).astype(np.float64)
    c_true = kt * (kt - 1.0) / 2.0
    diff = c_hat - c_true[None, None, :]
    return dict(
        mean_C_hat=float(c_hat.mean()),
        mean_C_true=float(c_true.mean()),
        MAE_C=float(np.abs(diff).mean()),
        bias_C=float(diff.mean()),
        excess_C=float(np.maximum(diff, 0.0).mean()),
    )


def main():
    print('=== Part A: Validation-Only 2nd-Order Cardinality Moments & Delta FalsePairs Decomposition ===', flush=True)
    cal_cfgs = json.loads((P2_DIR / 'calibration_configs.json').read_text())

    moment_rows = []
    decomp_rows = []
    proxy_err_rows = []

    # Cache per-(cell, arm, decoder) binary predictions & moments for pairwise decomposition
    bin_cache = {}
    y_cache = {}

    for cell in ALL_CELLS:
        proto = PROTO_FOR_CELL[cell]
        bb = cell.split('_')[-1]
        y_va = np.load(P2_DIR / 'cache_tv' / f'{proto}_valid.npz')['y'].astype(int)
        y_cache[cell] = y_va
        p0d = load_p0_m1_m2_valid(cell)

        for arm in ARMS:
            p_m2 = load_arm_valid_m2(proto, arm, p0d)
            cfg = cal_cfgs[cell][arm]
            _, p_fused = st.fuse((p0d['core'], p0d['knn'], p_m2), cfg['lam'], cfg['w'])
            cuts = np.asarray(cfg['cuts'], dtype=np.float64)[:, :, None, None]
            prior = np.asarray(cfg['prior'], dtype=np.float64)
            alpha = float(cfg['alpha'])
            d0 = p_fused > 0.25
            d1 = p_fused > cuts
            d2 = st.rank(st.logit(p_fused) - alpha * prior, d1.sum(-1))

            # Pair-count proxy errors on raw M2, fused, and hard D2
            pe_m2 = pair_count_proxy_error(p_m2, y_va)
            pe_fu = pair_count_proxy_error(p_fused, y_va)
            pe_d2 = pair_count_proxy_error(d2.astype(np.float64), y_va)
            proxy_err_rows.append(dict(cell=cell, proto=proto, arm=arm, stage='M2_raw_soft', **pe_m2))
            proxy_err_rows.append(dict(cell=cell, proto=proto, arm=arm, stage='Fused_soft', **pe_fu))
            proxy_err_rows.append(dict(cell=cell, proto=proto, arm=arm, stage='D2_hard', **pe_d2))

            for dname, bmask in (('D0', d0), ('D1', d1), ('D2', d2)):
                bin_cache[(cell, arm, dname)] = bmask
                # Overall
                st_all = compute_moment_stats(bmask, y_va)
                moment_rows.append(dict(cell=cell, proto=proto, backbone=bb, arm=arm, decoder=dname, slice_type='ALL', slice_val='ALL', **st_all))

                # Per-condition (D2 only to keep CSV compact, plus D0 for B1/B4/B5)
                if dname in ('D0', 'D2'):
                    for ci, cname in enumerate(c.FIX6):
                        st_c = compute_moment_stats(bmask[:, ci:ci + 1], y_va)
                        moment_rows.append(dict(cell=cell, proto=proto, backbone=bb, arm=arm, decoder=dname, slice_type='COND', slice_val=cname, **st_c))

                # Per K_true bin (D2 only)
                if dname == 'D2':
                    kt = y_va.sum(axis=-1)
                    for kname, kmask in (('K=0', kt == 0), ('K=1', kt == 1), ('K=2', kt == 2), ('K>=3', kt >= 3)):
                        st_k = compute_moment_stats(bmask, y_va, kmask)
                        if st_k is not None:
                            moment_rows.append(dict(cell=cell, proto=proto, backbone=bb, arm=arm, decoder=dname, slice_type='K_TRUE', slice_val=kname, **st_k))

        # Exact Delta FalsePairs decomposition on D2 across key contrasts
        N = len(y_va)
        for a_new, a_ref in (('B1', 'A0_P0'), ('B3', 'B1'), ('B4', 'A0_P0'), ('B5', 'A0_P0'), ('B4', 'B1'), ('B5', 'B4')):
            s_new = compute_moment_stats(bin_cache[(cell, a_new, 'D2')], y_va)
            s_ref = compute_moment_stats(bin_cache[(cell, a_ref, 'D2')], y_va)
            d_var_term = N * 0.5 * (s_new['VarPredK'] - s_ref['VarPredK'])
            d_ek2_term = N * 0.5 * (s_new['E_K_sq_mean'] - s_ref['E_K_sq_mean'])
            d_ek_term = -N * 0.5 * (s_new['MeanPredK'] - s_ref['MeanPredK'])
            d_pred_pairs = s_new['PredPairs'] - s_ref['PredPairs']
            d_true_pairs = s_new['TruePairs'] - s_ref['TruePairs']
            d_false_pairs = s_new['FalsePairs'] - s_ref['FalsePairs']
            recon_err = abs(d_pred_pairs - (d_var_term + d_ek2_term + d_ek_term))
            assert recon_err < 1e-7, f'Decomposition mismatch: {recon_err}'
            decomp_rows.append(dict(
                cell=cell, proto=proto, contrast=f'{a_new}_vs_{a_ref}', decoder='D2',
                dMeanK=s_new['MeanPredK'] - s_ref['MeanPredK'],
                dVarK=s_new['VarPredK'] - s_ref['VarPredK'],
                dP_K3p=s_new['P_K3p'] - s_ref['P_K3p'],
                term_05_dVarK=d_var_term,
                term_05_dEK2=d_ek2_term,
                term_m05_dEK=d_ek_term,
                dPredPairs=d_pred_pairs,
                dTruePairs=d_true_pairs,
                dFalsePairs=d_false_pairs,
                recon_err=recon_err,
            ))

    write_csv(DIR / 'cardinality_moments.csv', moment_rows)
    write_csv(DIR / 'pair_count_decomposition.csv', decomp_rows)
    write_csv(DIR / 'partA_pair_proxy_errors.csv', proxy_err_rows)

    print('\n--- Validation D2 2nd-Order Moments (MOSEI-6 / M3ED-3 Mean) ---')
    for grp, pred in (('MOSEI_6', lambda r: r['proto'] != 'M3ED'), ('M3ED_3', lambda r: r['proto'] == 'M3ED')):
        print(f'  [{grp}]')
        for arm in ARMS:
            sub = [r for r in moment_rows if r['slice_type'] == 'ALL' and r['decoder'] == 'D2' and r['arm'] == arm and pred(r)]
            print(f"    {arm:6s} | MeanK={np.mean([r['MeanPredK'] for r in sub]):.4f} VarK={np.mean([r['VarPredK'] for r in sub]):.4f} "
                  f"P(K>=3)={np.mean([r['P_K3p'] for r in sub]):5.2f}% TP={np.mean([r['TruePairs'] for r in sub]):6.1f} "
                  f"FP={np.mean([r['FalsePairs'] for r in sub]):6.1f} PPrec={np.mean([r['PairPrec'] for r in sub]):5.2f}%")

    print('\n--- Exact Delta FalsePairs Decomposition (Valid D2, MOSEI-6 / M3ED-3) ---')
    for grp, pred in (('MOSEI_6', lambda r: r['proto'] != 'M3ED'), ('M3ED_3', lambda r: r['proto'] == 'M3ED')):
        print(f'  [{grp}]')
        for con in ('B1_vs_A0_P0', 'B4_vs_A0_P0', 'B5_vs_A0_P0', 'B5_vs_B4'):
            sub = [r for r in decomp_rows if r['contrast'] == con and pred(r)]
            print(f"    {con:12s} | dFP={np.mean([r['dFalsePairs'] for r in sub]):+7.1f} = "
                  f"0.5dVar({np.mean([r['term_05_dVarK'] for r in sub]):+6.1f}) + "
                  f"0.5dEK^2({np.mean([r['term_05_dEK2'] for r in sub]):+6.1f}) + "
                  f"-0.5dEK({np.mean([r['term_m05_dEK'] for r in sub]):+5.1f}) - "
                  f"dTP({np.mean([r['dTruePairs'] for r in sub]):+6.1f}) | dP(K>=3)={np.mean([r['dP_K3p'] for r in sub]):+.2f}%")

    print('\n--- Single-Modality vs Dual-Modality P(K>=3) on Valid D2 (B4) ---')
    for proto in ('MOSEI_U', 'MOSEI_A', 'M3ED'):
        vals = {}
        for cn in c.FIX6:
            sub = [r for r in moment_rows if r['slice_type'] == 'COND' and r['slice_val'] == cn and r['decoder'] == 'D2' and r['arm'] == 'B4' and r['proto'] == proto]
            vals[cn] = round(float(np.mean([r['P_K3p'] for r in sub])), 2)
        print(f'  {proto:7s} B4 P(K>=3)% by cond:', vals)

    print('\n--- Continuous Pair-Count Proxy Error (B4, Valid) ---')
    for proto in ('MOSEI_U', 'MOSEI_A', 'M3ED'):
        for stg in ('M2_raw_soft', 'Fused_soft', 'D2_hard'):
            sub = [r for r in proxy_err_rows if r['proto'] == proto and r['arm'] == 'B4' and r['stage'] == stg]
            print(f"  {proto:7s} {stg:11s} | mean_Chat={np.mean([r['mean_C_hat'] for r in sub]):.3f} "
                  f"mean_Ctrue={np.mean([r['mean_C_true'] for r in sub]):.3f} MAE={np.mean([r['MAE_C'] for r in sub]):.3f} "
                  f"bias={np.mean([r['bias_C'] for r in sub]):+.3f} excess={np.mean([r['excess_C'] for r in sub]):.3f}")

    print('\n[DONE Part A] Saved cardinality_moments.csv, pair_count_decomposition.csv, partA_pair_proxy_errors.csv')


if __name__ == '__main__':
    main()
