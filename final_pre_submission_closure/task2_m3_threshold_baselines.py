"""Task 2 (CPU): Fair Comparison of M3 (C4_srr15 & N2) vs Simple Threshold Calibration Baselines
on the EXACT same 9-cell OrigM1 + B10 fused probabilities (ZERO retraining):

  D0:           Fixed threshold 0.25
  D1_Global_Mi: Validation-optimal global threshold (Micro-F1 opt)
  D1_Global_Jt: Validation-optimal global threshold (0.5*(Micro+Macro) opt)
  D2_Class_F1:  Validation-optimal per-class threshold (per-class F1_l opt)
  D2_Class_Ma:  Validation-optimal per-class threshold (Macro-F1 opt, identical to per-class F1_l!)
  D3_Cond_Jt:   Validation-optimal per-condition threshold (0.5*(Micro+Macro) opt)
  D4_CondCls:   Validation-optimal per-(condition x class) threshold (per-(c,l) F1 opt)
  D5_N2:        Native-K N2
  D6_C4_srr15:  C4_srr15

Evaluates on BOTH:
  (A) 5x5 grouped CV on validation (seeds 126..130, fold-wise threshold fitting)
  (B) Locked test set (full-valid threshold fitting, 2,000-resample paired Bootstrap)
      at BOTH default operating point AND validation-fitted Equal-FalsePairs budget matching C4_srr15!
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
S3X = ROOT / 's3x_all_matrix'
AUDIT = ROOT / 's3x_all_matrix_audit'
P2_DIR = ROOT / 'm2_sharedraw_phase2'
AUD_DIR = ROOT / 'm2_phase3_statistical_audit'
BC_DIR = ROOT / 'b10_decoder_compatibility'
NC_DIR = ROOT / 'b10_native_calibration'
FA_DIR = ROOT / 'b10_n2_final_ablation'
C4_DIR = ROOT / 'm3_final_calibration_check'
C4F_DIR = ROOT / 'm3_c4_final_confirmation'
UNI_DIR = ROOT / 'final_unified_c4srr15_ablation'

sys.path.insert(0, str(S3X))
sys.path.insert(0, str(AUDIT))
sys.path.insert(0, str(P2_DIR))
sys.path.insert(0, str(UNI_DIR))

import stats as st
from stage1_train_valid_screen import ALL_CELLS, PROTO_FOR_CELL, load_p0_m1_m2_valid
from stage2_eval_locked_test import load_p0_m1_m2_test
from stageA_valid_cv_and_lock import write_csv, logit_safe, apply_c4_srr

_spec_bc = importlib.util.spec_from_file_location('bc_t2', BC_DIR / 'stageA_valid_and_lock.py')
_bc_mod = importlib.util.module_from_spec(_spec_bc)
_spec_bc.loader.exec_module(_bc_mod)
load_archived_m2_valid = _bc_mod.load_archived_m2_valid

_spec_aud = importlib.util.spec_from_file_location('aud_t2', AUD_DIR / 'run_statistical_audit.py')
_aud_mod = importlib.util.module_from_spec(_spec_aud)
_spec_aud.loader.exec_module(_aud_mod)
load_archived_m2_split = _aud_mod.load_archived_m2_split

_spec_nc = importlib.util.spec_from_file_location('nc_t2', NC_DIR / 'stageA_valid_and_lock.py')
_nc_mod = importlib.util.module_from_spec(_spec_nc)
_spec_nc.loader.exec_module(_nc_mod)
apply_native_alpha = _nc_mod.apply_native_alpha

_spec_fa = importlib.util.spec_from_file_location('fa_t2', FA_DIR / 'stageA_train_valid_lock.py')
_fa_mod = importlib.util.module_from_spec(_spec_fa)
_spec_fa.loader.exec_module(_fa_mod)
fit_w_on_valid = _fa_mod.fit_w_on_valid
fit_n2_alpha_on_valid = _fa_mod.fit_n2_alpha_on_valid
boot_extended_14 = _fa_mod.boot_extended_14
summarize_boot_vec = _fa_mod.summarize_boot_vec

_spec_c4 = importlib.util.spec_from_file_location('c4_t2', C4_DIR / 'run_c4_check.py')
_c4_mod = importlib.util.module_from_spec(_spec_c4)
_spec_c4.loader.exec_module(_c4_mod)
make_group_5folds = _c4_mod.make_group_5folds
CV_SEEDS = _c4_mod.CV_SEEDS

THR_GRID = np.linspace(0.05, 0.70, 66)  # step 0.01


def fast_f1_mi_ma(b, y):
    yb = (y > 0)[None, None, :, :]
    tp = (b & yb).sum(axis=2).astype(np.float64)  # [S, C, L]
    fp = (b & ~yb).sum(axis=2).astype(np.float64)
    fn = (~b & yb).sum(axis=2).astype(np.float64)
    den = 2 * tp + fp + fn
    ma = float(np.where(den > 0, 2 * tp / den, 0.0).mean() * 100.0)
    tp_s, fp_s, fn_s = tp.sum(axis=-1), fp.sum(axis=-1), fn.sum(axis=-1)
    mi = float(np.where(2 * tp_s + fp_s + fn_s > 0, 2 * tp_s / (2 * tp_s + fp_s + fn_s), 0.0).mean() * 100.0)
    return mi, ma


def fast_official_5(b, y):
    yb = (y > 0)
    mm = (y.sum(axis=-1) >= 2)
    mis, mas, mus, tps, fps = [], [], [], [], []
    for s in range(b.shape[0]):
        for ci in range(b.shape[1]):
            pr = b[s, ci]
            tp = (pr & yb).sum(axis=0).astype(np.float64)
            fp = (pr & ~yb).sum(axis=0).astype(np.float64)
            fn = (~pr & yb).sum(axis=0).astype(np.float64)
            den = 2 * tp + fp + fn
            mas.append(float(np.mean(np.where(den > 0, 2 * tp / den, 0.0)) * 100.0))
            tp_s, fp_s, fn_s = tp.sum(), fp.sum(), fn.sum()
            mis.append(float(2 * tp_s / max(1.0, 2 * tp_s + fp_s + fn_s) * 100.0))
            pm_, ym_ = pr[mm], yb[mm]
            tp_m = (pm_ & ym_).sum(axis=-1).astype(np.float64)
            den_m = pm_.sum(axis=-1).astype(np.float64) + ym_.sum(axis=-1).astype(np.float64)
            mus.append(float(np.mean(np.where(den_m > 0, 2.0 * tp_m / den_m, 0.0)) * 100.0))
            kp = pr.sum(axis=-1).astype(np.float64)
            kt = (pr & yb).sum(axis=-1).astype(np.float64)
            tpp = float((kt * (kt - 1.0) / 2.0).sum())
            tps.append(tpp)
            fps.append(float((kp * (kp - 1.0) / 2.0).sum()) - tpp)
    return float(np.mean(mis)), float(np.mean(mas)), float(np.mean(mus)), float(np.mean(tps)), float(np.mean(fps))


def fit_thresholds_on_cal(p_cal, y_cal):
    """Fit D1_Mi, D1_Jt, D2_Class, D3_Cond_Jt, D4_CondCls strictly on calibration split."""
    S, C, N, L = p_cal.shape
    yb = (y_cal > 0)

    # D1 Global (Micro-opt and Joint 0.5*(Mi+Ma)-opt)
    best_t_mi, best_sc_mi = 0.25, -1.0
    best_t_jt, best_sc_jt = 0.25, -1.0
    for t in THR_GRID:
        mi, ma = fast_f1_mi_ma(p_cal > t, y_cal)
        if mi > best_sc_mi:
            best_sc_mi, best_t_mi = mi, float(t)
        if 0.5 * (mi + ma) > best_sc_jt:
            best_sc_jt, best_t_jt = 0.5 * (mi + ma), float(t)

    # D2 Per-class (maximize per-class F1_l averaged over S x C)
    t_cls = np.full(L, 0.25, dtype=np.float64)
    for l in range(L):
        yl = yb[:, l][None, None, :]
        pl = p_cal[:, :, :, l]
        best_t, best_f1 = 0.25, -1.0
        for t in THR_GRID:
            pr = (pl > t)
            tp = (pr & yl).sum(axis=2).astype(np.float64)
            fp = (pr & ~yl).sum(axis=2).astype(np.float64)
            fn = (~pr & yl).sum(axis=2).astype(np.float64)
            den = 2 * tp + fp + fn
            f1 = float(np.where(den > 0, 2 * tp / den, 0.0).mean())
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)
        t_cls[l] = best_t

    # D3 Per-condition (maximize 0.5*(Mi+Ma) per condition)
    t_cond = np.full(C, 0.25, dtype=np.float64)
    for ci in range(C):
        pc = p_cal[:, ci:ci+1, :, :]
        best_t, best_sc = 0.25, -1.0
        for t in THR_GRID:
            mi, ma = fast_f1_mi_ma(pc > t, y_cal)
            if 0.5 * (mi + ma) > best_sc:
                best_sc, best_t = 0.5 * (mi + ma), float(t)
        t_cond[ci] = best_t

    # D4 Per-(condition x class) (maximize per-(c, l) F1 averaged over seeds)
    t_cc = np.full((C, L), 0.25, dtype=np.float64)
    for ci in range(C):
        for l in range(L):
            yl = yb[:, l][None, :]
            pcl = p_cal[:, ci, :, l]
            best_t, best_f1 = 0.25, -1.0
            for t in THR_GRID:
                pr = (pcl > t)
                tp = (pr & yl).sum(axis=1).astype(np.float64)
                fp = (pr & ~yl).sum(axis=1).astype(np.float64)
                fn = (~pr & yl).sum(axis=1).astype(np.float64)
                den = 2 * tp + fp + fn
                f1 = float(np.where(den > 0, 2 * tp / den, 0.0).mean())
                if f1 > best_f1:
                    best_f1, best_t = f1, float(t)
            t_cc[ci, l] = best_t

    return dict(D1_Mi=best_t_mi, D1_Jt=best_t_jt, D2_Cls=t_cls, D3_Cond=t_cond, D4_CC=t_cc)


def fit_global_shift_for_fp_budget(score_va, y_va, target_b):
    """Shift a thresholded decoder's score by a scalar delta (per seed x cond) on valid so FalsePairs <= target_b."""
    S, C, N, L = score_va.shape
    yb = (y_va > 0)
    shifts = np.zeros((S, C), dtype=np.float64)
    for si in range(S):
        for ci in range(C):
            bt = target_b[si, ci]
            kt = bt.sum(-1).astype(np.float64); tt = (bt & yb).sum(-1).astype(np.float64)
            budget = float(((kt * (kt - 1.0) - tt * (tt - 1.0)) / 2.0).sum())
            sc = score_va[si, ci]
            lo, hi = -3.0, 3.0
            for _ in range(36):
                mid = 0.5 * (lo + hi)
                bm = sc > mid
                km = bm.sum(-1).astype(np.float64); tm = (bm & yb).sum(-1).astype(np.float64)
                val = float(((km * (km - 1.0) - tm * (tm - 1.0)) / 2.0).sum())
                if val > budget:
                    lo = mid
                else:
                    hi = mid
            shifts[si, ci] = hi
    return shifts


def main():
    t0 = time.time()
    print('=== Task 2: M3 vs Simple Threshold Strong Baselines (Valid 5x5 CV + Locked Test) ===', flush=True)
    lam_cache = json.loads((C4F_DIR / 'fold_lambda_cache.json').read_text())
    uni_cfgs = json.loads((UNI_DIR / 'full_valid_configs.json').read_text())

    mo_tr, mo_va, mo_te = np.load(ROOT / 'mo_train.npz', allow_pickle=True), np.load(ROOT / 'mo_valid.npz', allow_pickle=True), np.load(ROOT / 'mo_test.npz', allow_pickle=True)
    u_tr, u_va, u_te = np.load(ROOT / 'utt_train.npz', allow_pickle=True), np.load(ROOT / 'utt_valid.npz', allow_pickle=True), np.load(ROOT / 'utt_test.npz', allow_pickle=True)
    pi_by = {'MOSEI_U': mo_tr['y'].mean(0), 'MOSEI_A': mo_tr['y'].mean(0), 'M3ED': u_tr['y'].mean(0)}
    yva_by = {'MOSEI_U': mo_va['y'].astype(int), 'MOSEI_A': mo_va['y'].astype(int), 'M3ED': u_va['y'].astype(int)}
    yte_by = {'MOSEI_U': mo_te['y'].astype(int), 'MOSEI_A': mo_te['y'].astype(int), 'M3ED': u_te['y'].astype(int)}
    draw_mo = st.draw(mo_te['g'], False)
    draw_m3 = st.draw(u_te['g'], False)
    f_mo = {s: make_group_5folds(mo_va['g'], s) for s in CV_SEEDS}
    f_m3 = {s: make_group_5folds(u_va['g'], s) for s in CV_SEEDS}

    DECODERS = ('D0_Fix025', 'D1_Global_Mi', 'D1_Global_Jt', 'D2_Class_F1', 'D3_Cond_Jt', 'D4_CondCls_F1', 'D5_N2', 'D6_C4_srr15')
    DECODERS_EQ = ('D2_Class_EqFP', 'D4_CondCls_EqFP')

    cv_res = {d: {} for d in DECODERS}
    te_boot = {}
    te_cell_rows = []
    valid_thr_dump = {}

    for cell in ALL_CELLS:
        proto = PROTO_FOR_CELL[cell]
        y_va, y_te = yva_by[proto], yte_by[proto]
        pi_tr = pi_by[proto]
        draw = draw_m3 if proto == 'M3ED' else draw_mo
        fm = f_m3 if proto == 'M3ED' else f_mo
        N, L = y_va.shape
        uc = uni_cfgs[cell]
        prior = np.asarray(uc['prior_n2'], dtype=np.float64)

        p0d = load_p0_m1_m2_valid(cell)
        core_va, knn_va = p0d['core'], p0d['knn']
        p_b10_va = load_archived_m2_valid(proto, 'B10', None)

        # (A) 5x5 Grouped CV on Validation
        acc = {d: [] for d in DECODERS}
        for cs in CV_SEEDS:
            oofs = {d: np.zeros((3, 6, N, L), dtype=bool) for d in DECODERS}
            for fi, (cal, ev) in enumerate(fm[cs]):
                yc = y_va[cal]
                lam_f = lam_cache[cell][str(cs)][fi]
                pbc, _ = st.fuse((core_va[:, :, cal, :], knn_va[:, :, cal, :], p_b10_va[:, :, cal, :]), lam_f, [0, 0, 0])
                pbe, _ = st.fuse((core_va[:, :, ev, :],  knn_va[:, :, ev, :],  p_b10_va[:, :, ev, :]),  lam_f, [0, 0, 0])
                wf = np.asarray(fit_w_on_valid(pbc, p_b10_va[:, :, cal, :], yc), dtype=np.float32)[:, None, None, None]
                pfc = (1.0 - wf) * pbc + wf * p_b10_va[:, :, cal, :]
                pfe = (1.0 - wf) * pbe + wf * p_b10_va[:, :, ev, :]
                th = fit_thresholds_on_cal(pfc, yc)
                a_n2, _, _ = fit_n2_alpha_on_valid(pfc, yc, prior)
                mu_ml = pfc.astype(np.float64).mean(axis=(0, 2))

                oofs['D0_Fix025'][:, :, ev, :]     = pfe > 0.25
                oofs['D1_Global_Mi'][:, :, ev, :]  = pfe > th['D1_Mi']
                oofs['D1_Global_Jt'][:, :, ev, :]  = pfe > th['D1_Jt']
                oofs['D2_Class_F1'][:, :, ev, :]   = pfe > th['D2_Cls'][None, None, None, :]
                oofs['D3_Cond_Jt'][:, :, ev, :]    = pfe > th['D3_Cond'][None, :, None, None]
                oofs['D4_CondCls_F1'][:, :, ev, :] = pfe > th['D4_CC'][None, :, None, :]
                oofs['D5_N2'][:, :, ev, :]         = apply_native_alpha(pfe, prior, a_n2)
                oofs['D6_C4_srr15'][:, :, ev, :], _ = apply_c4_srr(pfe, pi_tr, mu_ml, prior, 0.5, 0.1, 0.15)
            for d in DECODERS:
                acc[d].append(fast_official_5(oofs[d], y_va))
        for d in DECODERS:
            cv_res[d][cell] = tuple(np.mean(acc[d], axis=0))

        # (B) Full-valid threshold fitting -> single locked test evaluation
        pb_va, _ = st.fuse((core_va, knn_va, p_b10_va), uc['lam'], [0, 0, 0])
        w_arr = np.asarray(uc['w_m1_b10'], dtype=np.float32)[:, None, None, None]
        pf_va = (1.0 - w_arr) * pb_va + w_arr * p_b10_va
        th_full = fit_thresholds_on_cal(pf_va, y_va)
        mu_full = np.asarray(uc['mu_m1_b10'], dtype=np.float64)
        b_d6_va, _ = apply_c4_srr(pf_va, pi_tr, mu_full, prior, 0.5, 0.1, 0.15)

        # Equal-FalsePairs budget (matching D6 C4_srr15 on validation) for D2_Class & D4_CondCls
        sh_d2 = fit_global_shift_for_fp_budget(logit_safe(pf_va) - logit_safe(th_full['D2_Cls'])[None, None, None, :], y_va, b_d6_va)
        sh_d4 = fit_global_shift_for_fp_budget(logit_safe(pf_va) - logit_safe(th_full['D4_CC'])[None, :, None, :], y_va, b_d6_va)
        valid_thr_dump[cell] = dict(D1_Mi=th_full['D1_Mi'], D1_Jt=th_full['D1_Jt'], D2_Cls=th_full['D2_Cls'].tolist(),
                                    D3_Cond=th_full['D3_Cond'].tolist(), D4_CC=th_full['D4_CC'].tolist())

        # Test fused
        core_te, knn_te, _ = load_p0_m1_m2_test(cell)
        p_b10_te = load_archived_m2_split(proto, 'B10', 'test', None)
        pb_te, _ = st.fuse((core_te, knn_te, p_b10_te), uc['lam'], [0, 0, 0])
        pf_te = (1.0 - w_arr) * pb_te + w_arr * p_b10_te

        te_arms = {
            'D0_Fix025':       pf_te > 0.25,
            'D1_Global_Mi':    pf_te > th_full['D1_Mi'],
            'D1_Global_Jt':    pf_te > th_full['D1_Jt'],
            'D2_Class_F1':     pf_te > th_full['D2_Cls'][None, None, None, :],
            'D3_Cond_Jt':      pf_te > th_full['D3_Cond'][None, :, None, None],
            'D4_CondCls_F1':   pf_te > th_full['D4_CC'][None, :, None, :],
            'D5_N2':           apply_native_alpha(pf_te, prior, float(uc['alpha_n2'])),
            'D6_C4_srr15':     apply_c4_srr(pf_te, pi_tr, mu_full, prior, 0.5, 0.1, 0.15)[0],
            'D2_Class_EqFP':   (logit_safe(pf_te) - logit_safe(th_full['D2_Cls'])[None, None, None, :]) > sh_d2[:, :, None, None],
            'D4_CondCls_EqFP': (logit_safe(pf_te) - logit_safe(th_full['D4_CC'])[None, :, None, :]) > sh_d4[:, :, None, None],
        }
        for d, b in te_arms.items():
            bd = boot_extended_14(b, y_te, pf_te, draw)
            te_boot[(cell, d)] = bd
            te_cell_rows.append(dict(cell=cell, proto=proto, decoder=d,
                                     Micro=round(float(bd['Micro'][0]), 4), Macro=round(float(bd['Macro'][0]), 4),
                                     Multi=round(float(bd['Multi'][0]), 4), TruePairs=round(float(bd['TruePairs'][0]), 2),
                                     FalsePairs=round(float(bd['FalsePairs'][0]), 2)))
        print(f'  Done {cell:24s} ({time.time()-t0:.1f}s)', flush=True)

    (DIR / 'm3_threshold_valid_configs.json').write_text(json.dumps(valid_thr_dump, indent=2))
    write_csv(DIR / 'm3_threshold_test_per_cell.csv', te_cell_rows)

    # Print CV & Test ALL-9 tables + paired comparisons (D6_C4_srr15 vs each baseline)
    cv_rows = []
    print('\n=== ALL-9 5x5 VALID CV (vs D0_Fix025) ===', flush=True)
    for d in DECODERS:
        arr = np.mean([cv_res[d][c_] for c_ in ALL_CELLS], axis=0)
        base = np.mean([cv_res['D0_Fix025'][c_] for c_ in ALL_CELLS], axis=0)
        both = sum(cv_res[d][c_][0] > cv_res['D0_Fix025'][c_][0] and cv_res[d][c_][1] > cv_res['D0_Fix025'][c_][1] for c_ in ALL_CELLS)
        print(f'  {d:16s} | Mi={arr[0]:.3f}({arr[0]-base[0]:+.3f}) Ma={arr[1]:.3f}({arr[1]-base[1]:+.3f}) Mu={arr[2]:.3f}({arr[2]-base[2]:+.3f}) TP={arr[3]:.1f} FP={arr[4]:.1f}({100*(arr[4]-base[4])/base[4]:+.1f}%) | BOTH={both}/9', flush=True)
        cv_rows.append(dict(decoder=d, Micro=round(arr[0],4), Macro=round(arr[1],4), Multi=round(arr[2],4),
                            TruePairs=round(arr[3],2), FalsePairs=round(arr[4],2),
                            dMicro_vs_D0=round(arr[0]-base[0],4), dMacro_vs_D0=round(arr[1]-base[1],4), both_up_9=both))
    write_csv(DIR / 'm3_threshold_cv_all9.csv', cv_rows)

    ALL_TE_D = DECODERS + DECODERS_EQ
    te_sum_rows = []
    te_pair_rows = []
    print('\n=== ALL-9 LOCKED TEST (Default & Equal-FalsePairs Budget) ===', flush=True)
    for d in ALL_TE_D:
        mi = float(np.mean([te_boot[(c_, d)]['Micro'][0] for c_ in ALL_CELLS]))
        ma = float(np.mean([te_boot[(c_, d)]['Macro'][0] for c_ in ALL_CELLS]))
        mu = float(np.mean([te_boot[(c_, d)]['Multi'][0] for c_ in ALL_CELLS]))
        tp = float(np.mean([te_boot[(c_, d)]['TruePairs'][0] for c_ in ALL_CELLS]))
        fp = float(np.mean([te_boot[(c_, d)]['FalsePairs'][0] for c_ in ALL_CELLS]))
        both = sum(te_boot[(c_, d)]['Micro'][0] > te_boot[(c_, 'D0_Fix025')]['Micro'][0] and te_boot[(c_, d)]['Macro'][0] > te_boot[(c_, 'D0_Fix025')]['Macro'][0] for c_ in ALL_CELLS)
        te_sum_rows.append(dict(decoder=d, Micro=round(mi,4), Macro=round(ma,4), Multi=round(mu,4), TruePairs=round(tp,2), FalsePairs=round(fp,2), both_up_vs_D0=both))
        print(f'  {d:16s} | Mi={mi:.3f} Ma={ma:.3f} Mu={mu:.3f} TP={tp:.1f} FP={fp:.1f} | BOTH_vs_D0={both}/9', flush=True)
        if d != 'D6_C4_srr15':
            for m in ('Micro', 'Macro', 'Multi', 'TruePairs', 'FalsePairs'):
                vn = np.mean([te_boot[(c_, 'D6_C4_srr15')][m] for c_ in ALL_CELLS], axis=0)
                vr = np.mean([te_boot[(c_, d)][m] for c_ in ALL_CELLS], axis=0)
                sd = summarize_boot_vec(vn - vr)
                te_pair_rows.append(dict(contrast=f'D6_C4_srr15_vs_{d}', metric=m, delta=round(sd['delta'],4),
                                         lo=round(sd['lo'],4), hi=round(sd['hi'],4), p_raw=round(sd['p_raw'],6), sig_raw=bool(sd['sig'])))
    write_csv(DIR / 'm3_threshold_test_all9.csv', te_sum_rows)
    write_csv(DIR / 'm3_threshold_paired_bootstrap.csv', te_pair_rows)
    print(f'Done Task 2 in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
