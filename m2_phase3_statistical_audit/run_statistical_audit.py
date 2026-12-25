"""M2 SharedRaw Phase 3 Complete Statistical Audit & Bug-Fix Re-Computation.

STRICT RULES:
- ZERO model retraining, ZERO parameter refitting, ZERO test evaluation of B9.
- Preserves all Phase 3 original files completely untouched.
- Fixes the [1] -> [1:] slicing bug in synchronized_group_bootstrap().
- Verifies all 162 rows of Phase 3 nine_cell_summary.csv from archived per-sample predictions.
- Recomputes corrected 2,000-resample synchronized dataset-grouped Bootstrap & per-cell paired Bootstrap
  across 11 metrics with strict len==2000 and non-zero variance assertions.
- Cross-checks against independent reference numbers -> reproducibility_check.json.
- Audits acceptance criteria -> acceptance_audit.csv.
- Runs VALIDATION-ONLY B1/B4/B9/B10 interaction analysis -> interaction_analysis.csv.
- Generates comprehensive final_experiment_gap_list.csv.
"""
import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

DIR = Path(__file__).resolve().parent
ROOT = DIR.parent
P3_DIR = ROOT / 'm2_sharedraw_phase3'
P2_DIR = ROOT / 'm2_sharedraw_phase2'
P1_DIR = ROOT / 'upstream_ranking_phase1'
S3X = ROOT / 's3x_all_matrix'
AUDIT = ROOT / 's3x_all_matrix_audit'

sys.path.insert(0, str(S3X))
sys.path.insert(0, str(AUDIT))
sys.path.insert(0, str(P2_DIR))
sys.path.insert(0, str(P3_DIR))

import core as c
import stats as st
from stage1_train_valid_screen import ALL_CELLS, PROTO_FOR_CELL, load_p0_m1_m2_valid

_spec = importlib.util.spec_from_file_location('p2_eval_mod', P2_DIR / 'stage2_eval_locked_test.py')
_p2_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_p2_mod)
load_p0_m1_m2_test = _p2_mod.load_p0_m1_m2_test
apply_locked_cfg = _p2_mod.apply_locked_cfg
full_metrics_with_fn = _p2_mod.full_metrics_with_fn

SEEDS = (1, 2, 3)
TEST_ARMS = ('A0_P0', 'B1', 'B4', 'B5', 'B7', 'B10')
METRICS_11 = (
    'Micro', 'Macro', 'mAP', 'Multi', 'TruePairs', 'FalsePairs',
    'PairPrec', 'PairRec', 'MeanPredK', 'VarPredK', 'Multi_ZeroHitRate',
)
CONTRASTS = (
    ('B10', 'A0_P0'), ('B10', 'B1'), ('B10', 'B4'), ('B10', 'B5'), ('B10', 'B7'),
    ('B7', 'A0_P0'), ('B4', 'A0_P0'), ('B5', 'A0_P0'), ('B4', 'B5'),
)

REF_INDEPENDENT = {
    'Micro': (0.5214, 0.2756, 0.7859),
    'Macro': (1.6983, 1.3629, 2.0362),
    'mAP': (1.1118, 0.7985, 1.4022),
    'Multi': (0.9766, 0.5295, 1.4564),
    'TruePairs': (29.4938, 12.8994, 48.2289),
    'FalsePairs': (-51.7531, -120.7659, 19.6823),
}


def write_csv(path: Path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def load_archived_m2_split(proto: str, arm: str, sp: str, p0_ctx):
    if arm == 'A0_P0':
        return p0_ctx
    if proto == 'M3ED' and arm == 'B1':
        return np.stack([np.load(P1_DIR / f'part2_m3ed_m2/P1_SharedRaw_s{s}_{sp}.npz')['p'][:6] for s in SEEDS]).astype(np.float32)
    if arm in ('B1', 'B3', 'B4', 'B5'):
        return np.stack([np.load(P2_DIR / 'models' / proto / f'{arm}_s{s}_{sp}.npz')['p'][:6] for s in SEEDS]).astype(np.float32)
    return np.stack([np.load(P3_DIR / 'models' / proto / f'{arm}_s{s}_{sp}.npz')['p'][:6] for s in SEEDS]).astype(np.float32)


def boot_extended_11(b: np.ndarray, p: np.ndarray, y: np.ndarray, group):
    """Compute exact 2001-length bootstrap arrays ([0]=point, [1:]=2000 resamples) for ALL 11 metrics.
    Uses exact stats.py definitions for Micro, Macro, mAP, Multi, TruePairs, FalsePairs,
    and consistent group-weighted aggregation for PairPrec, PairRec, MeanPredK, VarPredK, Multi_ZeroHitRate.
    """
    out = st.boot(b, p, y, group)  # length 2001 for Micro, Macro, Multi, FP, FalsePairs, TruePairs, CoRec, NT_Co, mAP
    idx, w = group  # idx: [N], w: [2001, G]

    def agg(x):
        r = np.zeros((w.shape[1],) + x.shape[1:], dtype=np.float64)
        np.add.at(r, idx, x)
        return (w @ r.reshape(len(r), -1)).reshape((len(w),) + x.shape[1:])

    a = b.transpose(2, 0, 1, 3)  # [N, S, C, L]
    n_true = y.sum(axis=1)  # [N]
    t = (a * y[:, None, None, :]).sum(axis=-1).astype(np.float64)  # [N, S, C]
    k = a.sum(axis=-1).astype(np.float64)  # [N, S, C]
    k2 = k * k
    pp = t * (t - 1.0) / 2.0
    pred_p = k * (k - 1.0) / 2.0

    # Group-aggregated counts [2001, S, C]
    N_b = agg(np.ones((len(y),), dtype=np.float64))[:, None, None].clip(1.0)  # [2001, 1, 1]
    ek = agg(k) / N_b  # [2001, S, C]
    ek2 = agg(k2) / N_b
    vark = ek2 - ek * ek

    hits = agg(pp)  # [2001, S, C]
    pp_tot = agg(pred_p).clip(1.0)
    gold_p = agg((n_true * (n_true - 1.0) / 2.0).astype(np.float64))[:, None, None].clip(1.0)

    is_multi = (n_true >= 2).astype(np.float64)  # [N]
    zhit = ((t == 0) * is_multi[:, None, None]).astype(np.float64)
    n_multi = agg(is_multi)[:, None, None].clip(1.0)

    mean_sc = lambda arr: arr.reshape(len(w), -1).mean(axis=1)
    out['PairPrec'] = mean_sc(100.0 * hits / pp_tot)
    out['PairRec'] = mean_sc(100.0 * hits / gold_p)
    out['MeanPredK'] = mean_sc(ek)
    out['VarPredK'] = mean_sc(vark)
    out['Multi_ZeroHitRate'] = mean_sc(100.0 * agg(zhit) / n_multi)

    for m in METRICS_11:
        assert out[m].shape == (2001,), f'Unexpected boot shape for {m}: {out[m].shape}'
    return out


def summarize_diff_vec(v_new: np.ndarray, v_ref: np.ndarray, allow_zero_var=False):
    """Strict 2000-resample summary with length and variance assertions."""
    assert v_new.shape == (2001,) and v_ref.shape == (2001,)
    diff = v_new - v_ref
    pt = float(diff[0])
    reps = diff[1:]
    assert len(reps) == 2000, f'Expected 2000 resamples, got {len(reps)}'
    sd = float(np.std(reps, ddof=1))
    if not allow_zero_var and abs(pt) > 1e-12:
        assert sd > 1e-12, f'Zero bootstrap variance on non-zero delta={pt}!'
    lo, hi = float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))
    sig = bool(lo > 0.0 or hi < 0.0)
    return dict(
        val_new=float(v_new[0]), val_ref=float(v_ref[0]),
        delta=pt, boot_std=sd, lo=lo, hi=hi, sig=sig, n_boot=len(reps),
    )


def main():
    print('=== M2 SharedRaw Phase 3: Complete Statistical Audit & Bug-Fix Re-Computation ===', flush=True)
    cal_cfgs = json.loads((P3_DIR / 'calibration_configs.json').read_text())

    # 1. Verify original buggy dataset_grouped_bootstrap.csv had 360 rows with lo == hi
    with (P3_DIR / 'dataset_grouped_bootstrap.csv').open() as f:
        orig_ds = list(csv.DictReader(f))
    n_orig_zero_width = sum(1 for r in orig_ds if abs(float(r['hi']) - float(r['lo'])) < 1e-12)
    print(f'  [Bug Audit] Original dataset_grouped_bootstrap.csv: {len(orig_ds)} rows, {n_orig_zero_width}/{len(orig_ds)} have lo == hi (100% single-resample bug).', flush=True)

    # Load test ground truth & groups (exact archived mo_test.npz and utt_test.npz)
    mo_te = np.load(ROOT / 'mo_test.npz', allow_pickle=True)
    u_te = np.load(ROOT / 'utt_test.npz', allow_pickle=True)
    y_by_proto = {'MOSEI_U': mo_te['y'].astype(int), 'MOSEI_A': mo_te['y'].astype(int), 'M3ED': u_te['y'].astype(int)}
    g_by_proto = {'MOSEI_U': mo_te['g'], 'MOSEI_A': mo_te['g'], 'M3ED': u_te['g']}

    # Synchronized group draws (MOSEI aligned & unaligned share identical video draw; M3ED independent drama draw)
    draw_mo = st.draw(mo_te['g'], False)
    draw_m3 = st.draw(u_te['g'], False)

    # 2. Verify all 162 rows of original nine_cell_summary.csv AND compute exact 2001-len bootstrap vectors
    with (P3_DIR / 'nine_cell_summary.csv').open() as f:
        orig_sum = {(r['cell'], r['arm'], r['decoder']): r for r in csv.DictReader(f)}
    assert len(orig_sum) == 162, f'Expected 162 rows, got {len(orig_sum)}'

    max_summary_err = 0.0
    verified_rows = 0
    boot_test = {}  # (cell, arm) -> dict(metric -> array[2001])
    point_d2 = {}   # (cell, arm) -> dict of D2 metrics

    for cell in ALL_CELLS:
        proto = PROTO_FOR_CELL[cell]
        y_te = y_by_proto[proto]
        g_draw = draw_m3 if proto == 'M3ED' else draw_mo
        core_te, knn_te, ctx_p0_te = load_p0_m1_m2_test(cell)

        for arm in TEST_ARMS:
            p_m2 = load_archived_m2_split(proto, arm, 'test', ctx_p0_te)
            cfg = cal_cfgs[cell][arm]
            dec = apply_locked_cfg(core_te, knn_te, p_m2, cfg)

            for dname in ('D0', 'D1', 'D2'):
                m = full_metrics_with_fn(dec[dname], y_te, dec['p_fused'])
                ref = orig_sum[(cell, arm, dname)]
                for k in ('Micro', 'Macro', 'mAP', 'Multi', 'TruePairs', 'FalsePairs', 'FP', 'FN'):
                    max_summary_err = max(max_summary_err, abs(m[k] - float(ref[k])))
                verified_rows += 1

            b_ext = boot_extended_11(dec['D2'], dec['p_fused'], y_te, g_draw)
            boot_test[(cell, arm)] = b_ext
            point_d2[(cell, arm)] = {m: float(b_ext[m][0]) for m in METRICS_11}

    print(f'  [162-Row Verification] Verified {verified_rows}/162 rows of nine_cell_summary.csv: max_abs_diff = {max_summary_err:.2e}', flush=True)
    assert max_summary_err < 1e-9

    # 3. Compute corrected_paired_bootstrap.csv (per-cell) & corrected_dataset_grouped_bootstrap.csv (synchronized)
    paired_rows = []
    for cell in ALL_CELLS:
        for a_new, a_ref in CONTRASTS:
            for met in METRICS_11:
                info = summarize_diff_vec(boot_test[(cell, a_new)][met], boot_test[(cell, a_ref)][met])
                paired_rows.append(dict(cell=cell, contrast=f'{a_new}_vs_{a_ref}', metric=met, **info))
    write_csv(DIR / 'corrected_paired_bootstrap.csv', paired_rows)

    groups = [
        ('ALL_9', ALL_CELLS),
        ('MOSEI_6', ALL_CELLS[:6]),
        ('MOSEI_U_3', ALL_CELLS[:3]),
        ('MOSEI_A_3', ALL_CELLS[3:6]),
        ('M3ED_3', ALL_CELLS[6:]),
    ]
    sync_rows = []
    for gname, clist in groups:
        for a_new, a_ref in CONTRASTS:
            for met in METRICS_11:
                v_new = np.mean([boot_test[(c_, a_new)][met] for c_ in clist], axis=0)
                v_ref = np.mean([boot_test[(c_, a_ref)][met] for c_ in clist], axis=0)
                info = summarize_diff_vec(v_new, v_ref)
                sync_rows.append(dict(group=gname, contrast=f'{a_new}_vs_{a_ref}', metric=met, **info))
    write_csv(DIR / 'corrected_dataset_grouped_bootstrap.csv', sync_rows)

    # 4. Cross-check against independent audit reference values
    repro = dict(
        orig_dataset_grouped_rows=len(orig_ds),
        orig_zero_width_ci_rows=n_orig_zero_width,
        nine_cell_summary_verified_rows=verified_rows,
        nine_cell_summary_max_abs_diff=max_summary_err,
        independent_audit_crosscheck={},
    )
    print('\n=== Cross-Check vs Independent Audit Reference (ALL_9 B10 vs P0) ===')
    for met, (r_d, r_lo, r_hi) in REF_INDEPENDENT.items():
        row = [r for r in sync_rows if r['group'] == 'ALL_9' and r['contrast'] == 'B10_vs_A0_P0' and r['metric'] == met][0]
        err_d = abs(row['delta'] - r_d)
        err_lo = abs(row['lo'] - r_lo)
        err_hi = abs(row['hi'] - r_hi)
        repro['independent_audit_crosscheck'][met] = dict(
            recomputed=dict(delta=round(row['delta'], 4), lo=round(row['lo'], 4), hi=round(row['hi'], 4), sig=row['sig'], boot_std=round(row['boot_std'], 4)),
            reference=dict(delta=r_d, lo=r_lo, hi=r_hi),
            abs_diff=dict(delta=round(err_d, 6), lo=round(err_lo, 6), hi=round(err_hi, 6)),
        )
        print(f"  {met:10s} | ours={row['delta']:+8.4f} [{row['lo']:+8.4f}, {row['hi']:+8.4f}] sig={str(row['sig']):5s} (sd={row['boot_std']:.4f}) "
              f"| ref={r_d:+8.4f} [{r_lo:+8.4f}, {r_hi:+8.4f}] | max_diff={max(err_d, err_lo, err_hi):.6f}")
    (DIR / 'reproducibility_check.json').write_text(json.dumps(repro, indent=2) + '\n')

    # Print key corrected contrasts
    print('\n=== Corrected Synchronized Bootstrap Highlights ===')
    for gname in ('ALL_9', 'MOSEI_6', 'M3ED_3'):
        for con in ('B10_vs_A0_P0', 'B10_vs_B4', 'B10_vs_B5', 'B4_vs_A0_P0', 'B5_vs_A0_P0', 'B7_vs_A0_P0'):
            sub = {r['metric']: r for r in sync_rows if r['group'] == gname and r['contrast'] == con}
            print(f"  {gname:7s} {con:12s} | "
                  f"Mi={sub['Micro']['delta']:+.3f}{'*' if sub['Micro']['sig'] else ' '} "
                  f"Ma={sub['Macro']['delta']:+.3f}{'*' if sub['Macro']['sig'] else ' '} "
                  f"mAP={sub['mAP']['delta']:+.3f}{'*' if sub['mAP']['sig'] else ' '} "
                  f"Mu={sub['Multi']['delta']:+.3f}{'*' if sub['Multi']['sig'] else ' '} "
                  f"TP={sub['TruePairs']['delta']:+.1f}{'*' if sub['TruePairs']['sig'] else ' '} "
                  f"FP={sub['FalsePairs']['delta']:+.1f}{'*' if sub['FalsePairs']['sig'] else ' '} "
                  f"VarK={sub['VarPredK']['delta']:+.4f}{'*' if sub['VarPredK']['sig'] else ' '}")

    # 5. Section IV: Re-audit Acceptance Criteria (test actual performance vs validation gate)
    acc_rows = []
    for arm in ('B1', 'B4', 'B5', 'B7', 'B10'):
        mi_up = ma_up = ap_up = mu_up = tp_up = fp_dn = tri_ok = prim_ok = ideal_ok = 0
        rel_tp_b4, rel_fp_b4, rel_tp_b5, rel_fp_b5 = [], [], [], []
        abs_tp_b4, abs_fp_b4, abs_tp_b5, abs_fp_b5 = [], [], [], []
        for cell in ALL_CELLS:
            m_a = point_d2[(cell, arm)]
            m_0 = point_d2[(cell, 'A0_P0')]
            m_4 = point_d2[(cell, 'B4')]
            m_5 = point_d2[(cell, 'B5')]
            dmi = m_a['Micro'] - m_0['Micro']
            dma = m_a['Macro'] - m_0['Macro']
            dap = m_a['mAP'] - m_0['mAP']
            dmu = m_a['Multi'] - m_0['Multi']
            dtp = m_a['TruePairs'] - m_0['TruePairs']
            dfp = m_a['FalsePairs'] - m_0['FalsePairs']
            dtp_r0 = 100.0 * dtp / max(1e-9, m_0['TruePairs'])
            dfp_r0 = 100.0 * dfp / max(1e-9, m_0['FalsePairs'])

            mi_up += int(dmi > 0)
            ma_up += int(dma > 0)
            ap_up += int(dap > 0)
            mu_up += int(dmu > 0)
            tp_up += int(dtp > 0)
            fp_dn += int(dfp < 0)
            tri_ok += int(dmi > 0 and dma > 0 and dfp < 0)
            prim_ok += int(dmi >= 0 and dma >= 0 and dap >= -0.10 and dmu >= -0.10 and dfp < 0 and dtp_r0 >= -1.0)
            ideal_ok += int(dmi >= 0.20 and dma >= 0.50 and dap >= 0 and dmu >= 0 and dfp_r0 <= -5.0 and dtp_r0 >= 0)

            rel_tp_b4.append(100.0 * (m_a['TruePairs'] - m_4['TruePairs']) / max(1e-9, m_4['TruePairs']))
            rel_fp_b4.append(100.0 * (m_a['FalsePairs'] - m_4['FalsePairs']) / max(1e-9, m_4['FalsePairs']))
            rel_tp_b5.append(100.0 * (m_a['TruePairs'] - m_5['TruePairs']) / max(1e-9, m_5['TruePairs']))
            rel_fp_b5.append(100.0 * (m_a['FalsePairs'] - m_5['FalsePairs']) / max(1e-9, m_5['FalsePairs']))
            abs_tp_b4.append(m_a['TruePairs'] - m_4['TruePairs'])
            abs_fp_b4.append(m_a['FalsePairs'] - m_4['FalsePairs'])
            abs_tp_b5.append(m_a['TruePairs'] - m_5['TruePairs'])
            abs_fp_b5.append(m_a['FalsePairs'] - m_5['FalsePairs'])

        mean_tp_a = np.mean([point_d2[(c_, arm)]['TruePairs'] for c_ in ALL_CELLS])
        mean_fp_a = np.mean([point_d2[(c_, arm)]['FalsePairs'] for c_ in ALL_CELLS])
        mean_tp_4 = np.mean([point_d2[(c_, 'B4')]['TruePairs'] for c_ in ALL_CELLS])
        mean_fp_4 = np.mean([point_d2[(c_, 'B4')]['FalsePairs'] for c_ in ALL_CELLS])
        mean_tp_5 = np.mean([point_d2[(c_, 'B5')]['TruePairs'] for c_ in ALL_CELLS])
        mean_fp_5 = np.mean([point_d2[(c_, 'B5')]['FalsePairs'] for c_ in ALL_CELLS])

        acc_rows.append(dict(
            arm=arm,
            n_Micro_up_vs_P0=mi_up, n_Macro_up_vs_P0=ma_up, n_mAP_up_vs_P0=ap_up,
            n_Multi_up_vs_P0=mu_up, n_TP_up_vs_P0=tp_up, n_FP_dn_vs_P0=fp_dn,
            n_MiUp_MaUp_FPdn_vs_P0=tri_ok,
            n_Primary_pass_vs_P0=prim_ok, n_Ideal_pass_vs_P0=ideal_ok,
            vs_B4_TP_abs=round(float(np.mean(abs_tp_b4)), 2),
            vs_B4_TP_mean_rel_pct=round(float(np.mean(rel_tp_b4)), 3),
            vs_B4_TP_ratio_of_means_pct=round(float(100.0 * (mean_tp_a / mean_tp_4 - 1.0)), 3),
            vs_B4_FP_abs=round(float(np.mean(abs_fp_b4)), 2),
            vs_B4_FP_mean_rel_pct=round(float(np.mean(rel_fp_b4)), 3),
            vs_B4_FP_ratio_of_means_pct=round(float(100.0 * (mean_fp_a / mean_fp_4 - 1.0)), 3),
            vs_B5_TP_abs=round(float(np.mean(abs_tp_b5)), 2),
            vs_B5_TP_mean_rel_pct=round(float(np.mean(rel_tp_b5)), 3),
            vs_B5_TP_ratio_of_means_pct=round(float(100.0 * (mean_tp_a / mean_tp_5 - 1.0)), 3),
            vs_B5_FP_abs=round(float(np.mean(abs_fp_b5)), 2),
            vs_B5_FP_mean_rel_pct=round(float(np.mean(rel_fp_b5)), 3),
            vs_B5_FP_ratio_of_means_pct=round(float(100.0 * (mean_fp_a / mean_fp_5 - 1.0)), 3),
        ))
    write_csv(DIR / 'acceptance_audit.csv', acc_rows)
    print('\n=== Section IV: Acceptance Audit (Test Actual Performance) ===')
    for r in acc_rows:
        print(f"  {r['arm']:3s} | vsP0: Mi↑{r['n_Micro_up_vs_P0']} Ma↑{r['n_Macro_up_vs_P0']} mAP↑{r['n_mAP_up_vs_P0']} "
              f"Mu↑{r['n_Multi_up_vs_P0']} TP↑{r['n_TP_up_vs_P0']} FP↓{r['n_FP_dn_vs_P0']} (Mi+Ma+FP↓:{r['n_MiUp_MaUp_FPdn_vs_P0']}/9) "
              f"Prim={r['n_Primary_pass_vs_P0']}/9 Ideal={r['n_Ideal_pass_vs_P0']}/9 | "
              f"vsB4 TP_meanRel={r['vs_B4_TP_mean_rel_pct']:+.2f}% (ratio={r['vs_B4_TP_ratio_of_means_pct']:+.2f}%) "
              f"FP_meanRel={r['vs_B4_FP_mean_rel_pct']:+.2f}%")

    # 6. Section V: VALIDATION-ONLY Interaction Analysis (B1, B4, B9, B10; ZERO test access for B9!)
    print('\n=== Section V: Validation-Only Interaction Analysis (B10 - B4 - B9 + B1) ===')
    mo_va = np.load(P2_DIR / 'cache_tv/MOSEI_U_valid.npz', allow_pickle=True)
    u_va = np.load(P2_DIR / 'cache_tv/M3ED_valid.npz', allow_pickle=True)
    draw_mo_va = st.draw(mo_va['g'], False)
    draw_m3_va = st.draw(u_va['g'], False)
    y_va_by_proto = {'MOSEI_U': mo_va['y'].astype(int), 'MOSEI_A': mo_va['y'].astype(int), 'M3ED': u_va['y'].astype(int)}

    boot_va = {}
    for cell in ALL_CELLS:
        proto = PROTO_FOR_CELL[cell]
        y_va = y_va_by_proto[proto]
        g_draw = draw_m3_va if proto == 'M3ED' else draw_mo_va
        p0d = load_p0_m1_m2_valid(cell)
        for arm in ('B1', 'B4', 'B9', 'B10'):
            p_m2 = load_archived_m2_split(proto, arm, 'valid', p0d['ctx_p0'])
            cfg = cal_cfgs[cell][arm]
            dec = apply_locked_cfg(p0d['core'], p0d['knn'], p_m2, cfg)
            boot_va[(cell, arm)] = boot_extended_11(dec['D2'], dec['p_fused'], y_va, g_draw)

    inter_mets = ('Micro', 'Macro', 'mAP', 'Multi', 'TruePairs', 'FalsePairs', 'VarPredK')
    inter_rows = []
    for gname, clist in [('ALL_9', ALL_CELLS), ('MOSEI_6', ALL_CELLS[:6]), ('M3ED_3', ALL_CELLS[6:])] + [(c_, [c_]) for c_ in ALL_CELLS]:
        for met in inter_mets:
            v1 = np.mean([boot_va[(c_, 'B1')][met] for c_ in clist], axis=0)
            v4 = np.mean([boot_va[(c_, 'B4')][met] for c_ in clist], axis=0)
            v9 = np.mean([boot_va[(c_, 'B9')][met] for c_ in clist], axis=0)
            v10 = np.mean([boot_va[(c_, 'B10')][met] for c_ in clist], axis=0)

            for eff_name, lhs, rhs in [
                ('Main_MultiRank_(B4-B1)', v4, v1),
                ('Main_PairCount_(B9-B1)', v9, v1),
                ('Interaction_(B10-B4-B9+B1)', v10 + v1, v4 + v9),
            ]:
                info = summarize_diff_vec(lhs, rhs, allow_zero_var=True)
                inter_rows.append(dict(group=gname, effect=eff_name, metric=met, **info))
        if gname in ('ALL_9', 'MOSEI_6', 'M3ED_3'):
            sub_i = {r['metric']: r for r in inter_rows if r['group'] == gname and r['effect'] == 'Interaction_(B10-B4-B9+B1)'}
            print(f"  {gname:7s} Interaction | "
                  f"Mi={sub_i['Micro']['delta']:+.3f}{'*' if sub_i['Micro']['sig'] else ' '} "
                  f"Ma={sub_i['Macro']['delta']:+.3f}{'*' if sub_i['Macro']['sig'] else ' '} "
                  f"mAP={sub_i['mAP']['delta']:+.3f}{'*' if sub_i['mAP']['sig'] else ' '} "
                  f"Mu={sub_i['Multi']['delta']:+.3f}{'*' if sub_i['Multi']['sig'] else ' '} "
                  f"TP={sub_i['TruePairs']['delta']:+.1f}{'*' if sub_i['TruePairs']['sig'] else ' '} "
                  f"FP={sub_i['FalsePairs']['delta']:+.1f}{'*' if sub_i['FalsePairs']['sig'] else ' '} "
                  f"VarK={sub_i['VarPredK']['delta']:+.4f}{'*' if sub_i['VarPredK']['sig'] else ' '}")
    write_csv(DIR / 'interaction_analysis.csv', inter_rows)

    # 7. Section VI: Final Experiment Gap List if formally adopting Frozen Backbone + M1 + B10 SharedRaw M2 + D2
    gap_rows = [
        dict(item='主实验 (9组 CARAT/LDDU/TAILOR x 3协议)', status='可以直接复用', reason='m2_sharedraw_phase3 已完成全部 9 组锁定评估，且本轮修正了同步 Bootstrap 置信区间', est_cost='0 分钟 (已完成)'),
        dict(item='强基线 (C0+M2_B10+D2 上下文匹配对照)', status='仅需要重新计算', reason='已有 C0 逐样本验证/测试预测与 B10 M2 逐样本验证/测试预测，仅需在验证集重拟合 C0+B10 的 w/cuts/alpha 并做锁定测试配对 Bootstrap', est_cost='~2 分钟 CPU'),
        dict(item='模块消融 (w/o M1, w/o M2, w/o M3, w/o all)', status='仅需要重新计算', reason='w/o M2 与 w/o all 与 M2 无关可直接复用；w/o M1 (=C0+B10+D2) 与 w/o M3 (=B10+D0) 可直接从已有预测复算', est_cost='~2 分钟 CPU'),
        dict(item='M1 内部消融 (2x2 CCA/Mean x kNN On/Off)', status='仅需要重新计算', reason='M1 权重与预测未变，仅需将已有 4 组 M1 消融预测与 B10 M2 预测在验证集重拟合融合并复算测试配对区间', est_cost='~3 分钟 CPU'),
        dict(item='M2 内部消融 (E1-E6 单因素结构消融)', status='需要重训M2', reason='Phase 2 的 E1-E6 是在 B1 (纯 BCE) 上做的；若正式采用 B10，需在 B10 损失下补跑关键单因素消融 (至少 Zero-History 与去 PairCount/去 MultiRank)', est_cost='~6-10 分钟 GPU'),
        dict(item='M3 内部消融 (D0 / D1 / D2)', status='可以直接复用', reason='m2_sharedraw_phase3/nine_cell_summary.csv 已包含 B10 全九组 D0/D1/D2；仅需补充 B10 内部 D2 vs D0/D1 配对 Bootstrap', est_cost='~1 分钟 CPU'),
        dict(item='固定 K 对照 (Fixed-K 排序分析)', status='仅需要重新计算', reason='已有 P0 与 B10 逐样本预测，可在固定 D1 K 下直接复算全九组纯排序差值与置信区间', est_cost='~1 分钟 CPU'),
        dict(item='等 FP 预算对照 (Equal-FP / Equal-FalsePairs Budget)', status='仅需要重新计算', reason='复用已有 B10 与 C0 验证/测试概率，按 equal_fp_budget_audit 协议在验证集重锁等误报阈值并评估测试集', est_cost='~2 分钟 CPU'),
        dict(item='历史信息消融 (B10 Zero-History / Random-Past 等结构对照)', status='需要重训M2', reason='Phase 2 的 E5_zero_hist 是 B1 损失；正式采用 B10 必须在相同 B10 损失与完全一致的预处理下重训 B10-ZeroHist (3协议 x 3种子)', est_cost='~3 分钟 GPU'),
        dict(item='缺失模态泄漏检查 (不可见模态扰动)', status='可以直接复用', reason='Phase 3 Stage 1 已对全部 45 份权重 (含 B10 3协议 x 3种子 x 6条件) 验证 max_diff = 0.0', est_cost='0 分钟 (已完成)'),
        dict(item='外部对照 (MERP / RAMer-inspired 扩展)', status='仅需要重新计算', reason='MERP 与 RAMer-inspired 已在 external_check_6 保留各自 M1 预测；因为 B10 使用共享原始 T/A/V 特征，可直接将 B10 M2 融合至 MERP/RAMer 的 M1 预测并在验证集重校准', est_cost='~3 分钟 CPU'),
        dict(item='参数量统计', status='可以直接复用', reason='B10 与 B1 参数量完全一致 (MOSEI 182,098 / M3ED 343,317)，已记录于 efficiency.csv', est_cost='0 分钟 (已完成)'),
        dict(item='训练及推理效率 (耗时/延迟/显存)', status='可以直接复用', reason='m2_sharedraw_phase3/efficiency.csv 已完成 B10 全部 3 协议训练耗时、B1/B64 延迟与峰值显存测试', est_cost='0 分钟 (已完成)'),
        dict(item='统计显著性 (逐组 + 跨底座同步 Bootstrap)', status='可以直接复用', reason='本轮 m2_phase3_statistical_audit 已修正 [1:] 错误并完成全部 9 组与 5 个分组的 2,000 次同步 Bootstrap', est_cost='0 分钟 (已完成)'),
        dict(item='M³ED 逐剧留一 (11 剧 LODO)', status='可以直接复用', reason='m2_sharedraw_phase3/m3ed_lodo.csv 已完整包含 B10 vs P0 与 B10 vs B4 的 11 剧 LODO', est_cost='0 分钟 (已完成)'),
        dict(item='情绪对与二阶矩分析 (True/FalsePairs, VarK, Per-Pair)', status='可以直接复用', reason='per_pair.csv、cardinality_moments.csv、pair_count_decomposition.csv 已完整覆盖 B10 全九组', est_cost='0 分钟 (已完成)'),
    ]
    write_csv(DIR / 'final_experiment_gap_list.csv', gap_rows)
    print('\n[DONE] All corrected audit CSVs & reproducibility_check.json saved to', DIR, flush=True)


if __name__ == '__main__':
    main()
