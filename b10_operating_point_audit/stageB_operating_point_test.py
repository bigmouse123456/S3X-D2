"""Stage B (Locked Test — Operating-Point Necessity, Fixed-K Ranking, Budget Curves & Metric Consistency):
- Verifies 100% of LOCK.json with ZERO skips BEFORE reading any test split!
- Stage 0: Reproduces P0+D2, B1+N2, B4+N2, B10+N2; audits PairPrec_ratio vs PairPrec_mean_sc -> metric_consistency_audit.csv.
- Stage 1: Evaluates T0..T10 + P0+D2 on locked test -> operating_point_test.csv, operating_point_paired.csv,
           and primary Holm-Bonferroni family (T3/T4/T9/T10 vs T0) -> holm_correction.csv.
- Stage 2: Fixed per-sample K (K_B1, K_B4, K_B10) comparing raw prob, N2 prior-reranked, and common alpha=0.20
           with strict per-sample assertions -> fixed_k_ranking.csv, fixed_k_paired.csv.
- Stage 3: Evaluates locked budget curves (0.80..1.20 of B10 valid FalsePairs & FP) -> falsepair_budget_curve.csv,
           fp_budget_curve.csv, pareto_summary.csv.
- Independent pure-NumPy Bootstrap cross-check -> reproduction_check.json.
"""
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

DIR = Path(__file__).resolve().parent
ROOT = DIR.parent
P2_DIR = ROOT / 'm2_sharedraw_phase2'
P3_DIR = ROOT / 'm2_sharedraw_phase3'
AUD_DIR = ROOT / 'm2_phase3_statistical_audit'
FA_DIR = ROOT / 'b10_n2_final_ablation'
TA_DIR = ROOT / 'b10_n2_transfer_audit'
S3X = ROOT / 's3x_all_matrix'
AUDIT = ROOT / 's3x_all_matrix_audit'

sys.path.insert(0, str(S3X))
sys.path.insert(0, str(AUDIT))
sys.path.insert(0, str(P2_DIR))
sys.path.insert(0, str(P3_DIR))
sys.path.insert(0, str(DIR))

import core as c
import stats as st
from stageA_valid_and_lock import (
    ALL_CELLS, PROTO_FOR_CELL, SEEDS, BUDGET_RATIOS,
    sha256_file, write_csv, apply_native_alpha,
)

_spec_p2 = importlib.util.spec_from_file_location('p2_eval_op', P2_DIR / 'stage2_eval_locked_test.py')
_p2_mod = importlib.util.module_from_spec(_spec_p2)
_spec_p2.loader.exec_module(_p2_mod)
load_p0_m1_m2_test = _p2_mod.load_p0_m1_m2_test

_spec_aud = importlib.util.spec_from_file_location('aud_mod_op', AUD_DIR / 'run_statistical_audit.py')
_aud_mod = importlib.util.module_from_spec(_spec_aud)
_spec_aud.loader.exec_module(_aud_mod)
load_archived_m2_split = _aud_mod.load_archived_m2_split

_spec_fa = importlib.util.spec_from_file_location('fa_stageA_op', FA_DIR / 'stageA_train_valid_lock.py')
_fa_mod = importlib.util.module_from_spec(_spec_fa)
_spec_fa.loader.exec_module(_fa_mod)
boot_extended_14 = _fa_mod.boot_extended_14
summarize_boot_vec = _fa_mod.summarize_boot_vec

_spec_faB = importlib.util.spec_from_file_location('fa_stageB_op', FA_DIR / 'stageB_locked_test.py')
_faB_mod = importlib.util.module_from_spec(_spec_faB)
_spec_faB.loader.exec_module(_faB_mod)
apply_holm_family = _faB_mod.apply_holm_family
independent_numpy_boot_check = _faB_mod.independent_numpy_boot_check
boot_fp_and_cost = _faB_mod.boot_fp_and_cost
apply_budget_thresholds = _faB_mod.apply_budget_thresholds


def verify_lock_strict():
    lock_p = DIR / 'LOCK.json'
    assert lock_p.is_file(), 'LOCK.json missing!'
    lock = json.loads(lock_p.read_text())
    files = lock['files']
    verified = 0
    for key, expected in files.items():
        if key.startswith('asset::'):
            raw_k = key[7:]
            fp = Path(raw_k) if raw_k.startswith('/') else (ROOT / raw_k)
        else:
            fp = DIR / key
        assert fp.is_file(), f'Locked file missing: {key}'
        actual = sha256_file(fp)
        assert actual == expected, f'LOCK SHA256 mismatch for {key}'
        verified += 1
    assert verified == len(files) and verified > 0
    print(f'[LOCK VERIFIED] {verified}/{len(files)} files passed SHA256 check with ZERO skips!', flush=True)


def pair_prec_both(b: np.ndarray, y: np.ndarray):
    """Explicitly compute BOTH PairPrecision definitions so there is zero ambiguity:
      - PairPrec_ratio:   100 * mean_sc(TP) / (mean_sc(TP) + mean_sc(FP))
      - PairPrec_mean_sc: 100 * mean_sc(TP / (TP + FP))
    """
    k = b.sum(axis=-1).astype(np.float64)
    t = (b & (y == 1)).sum(axis=-1).astype(np.float64)
    tp_sc = (t * (t - 1.0) / 2.0).sum(axis=-1)            # [3, 6]
    fp_sc = (k * (k - 1.0) / 2.0).sum(axis=-1) - tp_sc    # [3, 6]
    ratio = 100.0 * float(tp_sc.mean()) / max(1e-12, float(tp_sc.mean() + fp_sc.mean()))
    mean_sc = 100.0 * float(np.mean(tp_sc / np.clip(tp_sc + fp_sc, 1e-12, None)))
    return ratio, mean_sc


def boot_full_consistent(b: np.ndarray, y: np.ndarray, p: np.ndarray, draw_info):
    d = boot_extended_14(b, y, p, draw_info)
    d['FP'] = boot_fp_and_cost(b, y, draw_info)
    # Also compute exact PairPrec_ratio vector (length 2001) consistently from TruePairs & FalsePairs!
    d['PairPrec_ratio'] = 100.0 * d['TruePairs'] / np.clip(d['TruePairs'] + d['FalsePairs'], 1e-12, None)
    d['PairPrec_mean_sc'] = d['PairPrec']
    return d


def main():
    t_start = time.time()
    verify_lock_strict()

    op_cfgs = json.loads((DIR / 'valid_operating_configs.json').read_text())
    p3_cfgs = json.loads((P3_DIR / 'calibration_configs.json').read_text())

    mo_te = np.load(ROOT / 'mo_test.npz', allow_pickle=True)
    u_te = np.load(ROOT / 'utt_test.npz', allow_pickle=True)
    y_by_proto = {'MOSEI_U': mo_te['y'].astype(int), 'MOSEI_A': mo_te['y'].astype(int), 'M3ED': u_te['y'].astype(int)}
    g_by_proto = {'MOSEI_U': mo_te['g'], 'MOSEI_A': mo_te['g'], 'M3ED': u_te['g']}
    draw_mo = st.draw(mo_te['g'], False)
    draw_m3 = st.draw(u_te['g'], False)

    metric_cons_rows = []
    op_test_rows = []
    op_boot = {}
    op_b_store = {}

    fk_rows = []
    fk_boot = {}

    curve_fp_rows = []
    curve_fpr_rows = []
    curve_boot = {}  # (cell, ctype, mkey, rkey) -> boot_full_consistent

    for cell in ALL_CELLS:
        proto = PROTO_FOR_CELL[cell]
        y_te = y_by_proto[proto]
        draw = draw_m3 if proto == 'M3ED' else draw_mo
        cc = op_cfgs[cell]
        prior = np.asarray(cc['prior'], dtype=np.float64)

        core_te, knn_te, p_p0_m2 = load_p0_m1_m2_test(cell)
        cfg_p0 = p3_cfgs[cell]['A0_P0']
        p_base, p_p0_fused = st.fuse((core_te, knn_te, p_p0_m2), cfg_p0['lam'], cfg_p0['w'])
        b_p0_d2 = st.rank(st.logit(p_p0_fused) - float(cfg_p0['alpha']) * prior,
                          (p_p0_fused > np.asarray(cfg_p0['cuts'])[:, :, None, None]).sum(-1))

        fused = {}
        alphas = {}
        for mkey in ('B1', 'B4', 'B10'):
            w_arr = np.array(cc['w'][mkey], dtype=np.float32)[:, None, None, None]
            fused[mkey] = (1.0 - w_arr) * p_base + w_arr * load_archived_m2_split(proto, mkey, 'test', None)
            alphas[mkey] = float(cc['alpha'][mkey])

        # Stage 0: Metric consistency audit (PairPrec_ratio vs PairPrec_mean_sc)
        for mname, bu, pu in [
            ('P0_D2',  b_p0_d2, p_p0_fused),
            ('B1_N2',  apply_native_alpha(fused['B1'], prior, alphas['B1']), fused['B1']),
            ('B4_N2',  apply_native_alpha(fused['B4'], prior, alphas['B4']), fused['B4']),
            ('B10_N2', apply_native_alpha(fused['B10'], prior, alphas['B10']), fused['B10']),
        ]:
            pr_rat, pr_msc = pair_prec_both(bu, y_te)
            bd_chk = boot_full_consistent(bu, y_te, pu, draw)
            metric_cons_rows.append(dict(
                cell=cell, proto=proto, model=mname,
                PairPrec_ratio_direct=round(pr_rat, 6),
                PairPrec_ratio_boot0=round(float(bd_chk['PairPrec_ratio'][0]), 6),
                PairPrec_mean_sc_direct=round(pr_msc, 6),
                PairPrec_mean_sc_boot0=round(float(bd_chk['PairPrec_mean_sc'][0]), 6),
                diff_ratio_minus_mean_sc=round(pr_rat - pr_msc, 6),
            ))

        # Stage 1: Evaluate T0..T10 + REF_P0_D2
        op_boot[(cell, 'REF_P0_D2')] = boot_full_consistent(b_p0_d2, y_te, p_p0_fused, draw)
        op_b_store[(cell, 'REF_P0_D2')] = b_p0_d2

        for aname, acfg in cc['arms'].items():
            mkey = acfg['model']
            p_src = fused[mkey]
            a_src = alphas[mkey]
            b_arm = apply_budget_thresholds(p_src, prior, a_src, acfg['thresholds'])
            bd = boot_full_consistent(b_arm, y_te, p_src, draw)
            op_boot[(cell, aname)] = bd
            op_b_store[(cell, aname)] = b_arm
            pr_rat, pr_msc = pair_prec_both(b_arm, y_te)
            op_test_rows.append(dict(
                cell=cell, proto=proto, arm=aname, model=mkey,
                extra_cal_params=acfg['extra_cal_params'],
                mean_threshold=round(float(np.mean(acfg['thresholds'])), 5),
                Micro=round(float(bd['Micro'][0]), 6),
                Macro=round(float(bd['Macro'][0]), 6),
                mAP=round(float(bd['mAP'][0]), 6),
                Multi=round(float(bd['Multi'][0]), 6),
                TruePairs=round(float(bd['TruePairs'][0]), 6),
                FalsePairs=round(float(bd['FalsePairs'][0]), 6),
                FP=round(float(bd['FP'][0]), 4),
                PairPrec_ratio=round(pr_rat, 4),
                PairPrec_mean_sc=round(pr_msc, 4),
                PairRec=round(float(bd['PairRec'][0]), 4),
                MeanPredK=round(float(bd['MeanPredK'][0]), 5),
                VarPredK=round(float(bd['VarPredK'][0]), 5),
            ))

        # Stage 2: Fixed per-sample K (K_B1, K_B4, K_B10) — Raw Prob vs N2 Prior vs Common alpha=0.20
        k_sources = {
            'K_B1':  (fused['B1'] > 0.25).sum(axis=-1),
            'K_B4':  (fused['B4'] > 0.25).sum(axis=-1),
            'K_B10': (fused['B10'] > 0.25).sum(axis=-1),
        }
        for kname, k_mat in k_sources.items():
            total_pairs_mat = (k_mat * (k_mat - 1) // 2).sum(axis=-1).mean()
            for rmode in ('raw_prob', 'n2_prior', 'common_a020'):
                tp_ref_b1 = None
                fp_ref_b1 = None
                for mkey in ('B1', 'B4', 'B10'):
                    if rmode == 'raw_prob':
                        sc = fused[mkey]
                    elif rmode == 'n2_prior':
                        sc = st.logit(fused[mkey]) - alphas[mkey] * prior
                    else:
                        sc = st.logit(fused[mkey]) - 0.20 * prior
                    b_fk = st.rank(sc, k_mat)
                    # Strict per-sample assertions!
                    assert np.array_equal(b_fk.sum(axis=-1), k_mat), f'K mismatch {cell}/{kname}/{rmode}/{mkey}'
                    bd = boot_full_consistent(b_fk, y_te, fused[mkey], draw)
                    assert abs((bd['TruePairs'][0] + bd['FalsePairs'][0]) - total_pairs_mat) < 1e-6
                    if mkey == 'B1':
                        tp_ref_b1, fp_ref_b1 = float(bd['TruePairs'][0]), float(bd['FalsePairs'][0])
                    else:
                        assert abs((float(bd['TruePairs'][0]) - tp_ref_b1) + (float(bd['FalsePairs'][0]) - fp_ref_b1)) < 1e-6
                    fk_boot[(cell, kname, rmode, mkey)] = bd
                    pr_rat, pr_msc = pair_prec_both(b_fk, y_te)
                    fk_rows.append(dict(
                        cell=cell, proto=proto, k_source=kname, rank_mode=rmode, model=mkey,
                        Micro=round(float(bd['Micro'][0]), 6),
                        Macro=round(float(bd['Macro'][0]), 6),
                        Multi=round(float(bd['Multi'][0]), 6),
                        TruePairs=round(float(bd['TruePairs'][0]), 6),
                        FalsePairs=round(float(bd['FalsePairs'][0]), 6),
                        PairPrec_ratio=round(pr_rat, 4),
                        PairPrec_mean_sc=round(pr_msc, 4),
                        PairRec=round(float(bd['PairRec'][0]), 4),
                    ))

        # Stage 3: Locked Budget Curves (0.80..1.20 of B10 valid FalsePairs & FP)
        for ctype, out_list in [('FalsePairs', curve_fpr_rows), ('FP', curve_fp_rows)]:
            for mkey in ('B1', 'B4', 'B10'):
                for ratio in BUDGET_RATIOS:
                    rkey = f'{ratio:.2f}'
                    rcfg = cc['curves'][ctype][mkey][rkey]
                    b_c = apply_budget_thresholds(fused[mkey], prior, alphas[mkey], rcfg['thresholds'])
                    bd = boot_full_consistent(b_c, y_te, fused[mkey], draw)
                    curve_boot[(cell, ctype, mkey, rkey)] = bd
                    pr_rat, pr_msc = pair_prec_both(b_c, y_te)
                    out_list.append(dict(
                        cell=cell, proto=proto, budget_type=ctype, model=mkey, ratio=rkey,
                        valid_target_mean=round(rcfg['valid_target_mean'], 3),
                        valid_achieved_mean=round(rcfg['valid_achieved_mean'], 3),
                        Micro=round(float(bd['Micro'][0]), 6),
                        Macro=round(float(bd['Macro'][0]), 6),
                        Multi=round(float(bd['Multi'][0]), 6),
                        TruePairs=round(float(bd['TruePairs'][0]), 6),
                        FalsePairs=round(float(bd['FalsePairs'][0]), 6),
                        FP=round(float(bd['FP'][0]), 4),
                        PairPrec_ratio=round(pr_rat, 4),
                        PairPrec_mean_sc=round(pr_msc, 4),
                        PairRec=round(float(bd['PairRec'][0]), 4),
                    ))

    write_csv(DIR / 'metric_consistency_audit.csv', metric_cons_rows)
    write_csv(DIR / 'operating_point_test.csv', op_test_rows)
    write_csv(DIR / 'fixed_k_ranking.csv', fk_rows)
    write_csv(DIR / 'falsepair_budget_curve.csv', curve_fpr_rows)
    write_csv(DIR / 'fp_budget_curve.csv', curve_fp_rows)

    # Stage 0 Reproduction Verification
    ref_b10 = dict(Micro=53.599219, Macro=35.314235, mAP=37.405952, Multi=51.577585, TruePairs=584.222222, FalsePairs=3784.314815)
    got_b10 = {m: float(np.mean([op_boot[(c_, 'T0_B10_Native')][m][0] for c_ in ALL_CELLS])) for m in ref_b10}
    max_repro_err = max(abs(got_b10[m] - ref_b10[m]) for m in ref_b10)
    assert max_repro_err < 1e-5, f'Stage 0 repro mismatch: {max_repro_err}'
    print(f'[Stage 0 Reproduction] B10+N2 ALL-9 matched 6 ref metrics: max_abs_diff = {max_repro_err:.2e}', flush=True)

    # Stage 1 Paired Bootstrap + Primary Holm-Bonferroni Family (T3/T4/T9/T10 vs T0)
    GROUPS = {'ALL_9': ALL_CELLS, 'MOSEI_6': ALL_CELLS[:6], 'MOSEI_U_3': ALL_CELLS[:3], 'MOSEI_A_3': ALL_CELLS[3:6], 'M3ED_3': ALL_CELLS[6:]}
    op_pair_rows = []
    holm_primary_in = []
    OP_CONTRASTS = [
        ('T3_vs_T0',  'T3_B1_MatchFPair',     'T0_B10_Native'),
        ('T4_vs_T0',  'T4_B4_MatchFPair',     'T0_B10_Native'),
        ('T5_vs_T0',  'T5_B1_MatchFP',        'T0_B10_Native'),
        ('T6_vs_T0',  'T6_B4_MatchFP',        'T0_B10_Native'),
        ('T7_vs_T0',  'T7_B1_MatchCount',     'T0_B10_Native'),
        ('T8_vs_T0',  'T8_B4_MatchCount',     'T0_B10_Native'),
        ('T9_vs_T0',  'T9_B1_Shared1_FPair',  'T0_B10_Native'),
        ('T10_vs_T0', 'T10_B4_Shared1_FPair', 'T0_B10_Native'),
        ('T1_vs_T0',  'T1_B1_Native',         'T0_B10_Native'),
        ('T2_vs_T0',  'T2_B4_Native',         'T0_B10_Native'),
        ('T0_vs_P0',  'T0_B10_Native',        'REF_P0_D2'),
    ]
    for gname, gcells in GROUPS.items():
        for cname, kn, kr in OP_CONTRASTS:
            for m in ('Micro', 'Macro', 'Multi', 'TruePairs', 'FalsePairs', 'FP', 'PairPrec_ratio', 'PairPrec_mean_sc', 'PairRec', 'MeanPredK'):
                vn = np.mean([op_boot[(c_, kn)][m] for c_ in gcells], axis=0)
                vr = np.mean([op_boot[(c_, kr)][m] for c_ in gcells], axis=0)
                sd = summarize_boot_vec(vn - vr)
                row = dict(group=gname, contrast=cname, metric=m,
                           val_new=round(float(vn[0]), 6), val_ref=round(float(vr[0]), 6),
                           delta=round(sd['delta'], 6), boot_std=round(sd['boot_std'], 6),
                           lo=round(sd['lo'], 6), hi=round(sd['hi'], 6),
                           sig=sd['sig'], p_raw=round(sd['p_raw'], 6), n_boot=2000)
                op_pair_rows.append(row)
                if gname == 'ALL_9' and cname in ('T3_vs_T0', 'T4_vs_T0', 'T9_vs_T0', 'T10_vs_T0') and m in ('Micro', 'Macro', 'Multi', 'TruePairs', 'FalsePairs'):
                    holm_primary_in.append(dict(family='F1_operating_point_vs_T0', **row))
    write_csv(DIR / 'operating_point_paired.csv', op_pair_rows)
    write_csv(DIR / 'holm_correction.csv', apply_holm_family(holm_primary_in))

    # Stage 2 Fixed-K Paired Bootstrap
    fk_pair_rows = []
    for gname, gcells in GROUPS.items():
        for kname in ('K_B1', 'K_B4', 'K_B10'):
            for rmode in ('raw_prob', 'n2_prior', 'common_a020'):
                for cname, mn, mr in [('B10_vs_B1', 'B10', 'B1'), ('B10_vs_B4', 'B10', 'B4'), ('B4_vs_B1', 'B4', 'B1')]:
                    for m in ('Micro', 'Macro', 'Multi', 'TruePairs', 'FalsePairs'):
                        vn = np.mean([fk_boot[(c_, kname, rmode, mn)][m] for c_ in gcells], axis=0)
                        vr = np.mean([fk_boot[(c_, kname, rmode, mr)][m] for c_ in gcells], axis=0)
                        sd = summarize_boot_vec(vn - vr)
                        fk_pair_rows.append(dict(
                            group=gname, k_source=kname, rank_mode=rmode, contrast=cname, metric=m,
                            val_new=round(float(vn[0]), 6), val_ref=round(float(vr[0]), 6),
                            delta=round(sd['delta'], 6), boot_std=round(sd['boot_std'], 6),
                            lo=round(sd['lo'], 6), hi=round(sd['hi'], 6),
                            sig=sd['sig'], p_raw=round(sd['p_raw'], 6), n_boot=2000,
                        ))
    write_csv(DIR / 'fixed_k_paired.csv', fk_pair_rows)

    # Stage 3 Pareto Summary (ALL_9 actual test cost vs performance across 0.80..1.20)
    pareto_rows = []
    for ctype, cost_k in [('FalsePairs', 'FalsePairs'), ('FP', 'FP')]:
        pts = []
        for mkey in ('B1', 'B4', 'B10'):
            for ratio in BUDGET_RATIOS:
                rkey = f'{ratio:.2f}'
                cost = float(np.mean([curve_boot[(c_, ctype, mkey, rkey)][cost_k][0] for c_ in ALL_CELLS]))
                mi = float(np.mean([curve_boot[(c_, ctype, mkey, rkey)]['Micro'][0] for c_ in ALL_CELLS]))
                ma = float(np.mean([curve_boot[(c_, ctype, mkey, rkey)]['Macro'][0] for c_ in ALL_CELLS]))
                mu = float(np.mean([curve_boot[(c_, ctype, mkey, rkey)]['Multi'][0] for c_ in ALL_CELLS]))
                tp = float(np.mean([curve_boot[(c_, ctype, mkey, rkey)]['TruePairs'][0] for c_ in ALL_CELLS]))
                pts.append(dict(budget_type=ctype, model=mkey, ratio=rkey, test_cost=round(cost, 2),
                                Micro=round(mi, 4), Macro=round(ma, 4), Multi=round(mu, 4), TruePairs=round(tp, 2)))
        # Compute 2D Pareto non-dominance (minimize test_cost, maximize metric) for each metric
        for p_row in pts:
            for m in ('Micro', 'Macro', 'Multi', 'TruePairs'):
                dom = any((q['test_cost'] <= p_row['test_cost'] and q[m] >= p_row[m]) and
                          (q['test_cost'] < p_row['test_cost'] or q[m] > p_row[m]) for q in pts)
                p_row[f'pareto_{m}'] = not dom
            pareto_rows.append(p_row)
    write_csv(DIR / 'pareto_summary.csv', pareto_rows)

    # Independent Pure-NumPy Bootstrap Cross-Check
    indep_chk = {}
    for cname, kn, kr in [('T3_vs_T0', 'T3_B1_MatchFPair', 'T0_B10_Native'), ('T9_vs_T0', 'T9_B1_Shared1_FPair', 'T0_B10_Native')]:
        ind = independent_numpy_boot_check({c_: op_b_store[(c_, kn)] for c_ in ALL_CELLS},
                                           {c_: op_b_store[(c_, kr)] for c_ in ALL_CELLS},
                                           y_by_proto, g_by_proto)
        indep_chk[cname] = {}
        for m in ('Micro', 'Macro', 'TruePairs', 'FalsePairs'):
            rm = [r for r in op_pair_rows if r['group'] == 'ALL_9' and r['contrast'] == cname and r['metric'] == m][0]
            err = max(abs(ind[m]['lo'] - rm['lo']), abs(ind[m]['hi'] - rm['hi']))
            assert err < 1e-5, f'Independent Bootstrap mismatch {cname}/{m}: {err}'
            indep_chk[cname][m] = dict(max_ci_diff=err, ci=[round(ind[m]['lo'], 6), round(ind[m]['hi'], 6)])

    (DIR / 'reproduction_check.json').write_text(json.dumps(dict(
        stage0_b10_n2_ref=ref_b10,
        stage0_b10_n2_got={k: round(v, 6) for k, v in got_b10.items()},
        stage0_max_abs_diff=max_repro_err,
        independent_bootstrap_crosscheck=indep_chk,
    ), indent=2))
    print(f'[Independent Bootstrap Cross-Check] PASSED (< 1e-5) on {list(indep_chk.keys())}', flush=True)
    print(f'[DONE Stage B] Operating-point, Fixed-K, Budget Curves & Holm completed in {time.time() - t_start:.1f}s!', flush=True)


if __name__ == '__main__':
    main()
