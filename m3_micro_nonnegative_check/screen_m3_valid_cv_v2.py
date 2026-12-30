import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

R = Path('/home/lyz/CARAT_research_20261213')
sys.path.insert(0, str(R / 'dser_loss_search_20261230'))
sys.path.insert(0, str(R / 'dser_loss_search_20261230/positive_m2'))

from eval_m2 import *
from refit import GroupKFold

OUT_DIR = R / 'm3_micro_nonnegative_check'
OUT_DIR.mkdir(exist_ok=True, parents=True)

ALPHA_COARSE = np.round(np.arange(0.0, 0.501, 0.02), 4)
TAU_GRID = np.round(np.arange(0.15, 0.351, 0.005), 4)

METHODS = [
    'N0_fixed025',
    'N2_orig_tol10',
    'Tau_MicroOpt_uncon',         # 1 scalar tau maximizing Micro
    'CondTau_MicroOpt',           # 6 scalars tau_m maximizing Micro per missing condition
    'CondTau_N2_tol00',           # 6 scalars tau_m (Micro-opt) + 1 scalar alpha (N2, Micro>=Micro(tau_m))
    'CondTau_N2_vsN0',            # 6 scalars tau_m + 1 scalar alpha (N2, Micro>=Micro(N0)+0.05)
    'N2_TauJoint_fp105_m05',      # 2 scalars (tau, alpha), FP<=1.05*FP0, Mi>=Mi0+0.05
    'N2_TauJoint_fp110_m05',      # 2 scalars (tau, alpha), FP<=1.10*FP0, Mi>=Mi0+0.05
    'N2_TauJoint_uncon_m05',      # 2 scalars (tau, alpha), Mi>=Mi0+0.05
    'N2_TauJoint_sum_fp105',      # 2 scalars (tau, alpha), max(Micro+Macro), FP<=1.05*FP0
    'PriorThresh_fp105_m05',      # 2 scalars centered logit-prior + tau, FP<=1.05*FP0, Mi>=Mi0+0.05
    'PriorThresh_uncon_m05',      # 2 scalars centered logit-prior + tau, Mi>=Mi0+0.05
    'ClassTau_MicroMacro',        # L scalars tau_l optimizing 0.5*Mi+0.5*Ma (coordinate ascent from 0.25)
]


def apply_n2(p, prior, alpha, tau=0.25):
    if np.ndim(tau) == 0:
        k = (p > tau).sum(-1)
        if alpha == 0.0:
            return p > tau
    else:
        # tau shape (6,) for 6 missing conditions
        t = np.asarray(tau)[None, :, None, None]
        k = (p > t).sum(-1)
        if alpha == 0.0:
            return p > t
    return st.rank(st.logit(p) - float(alpha) * prior, k)


def apply_prior_thresh(p, prior, alpha, tau):
    pr_c = prior - np.mean(prior)
    s = st.logit(p) - float(alpha) * pr_c
    return s > st.logit(np.array(tau, dtype=np.float64))


def calc_fp_only(b, y):
    k = b.sum(-1)
    tp = (b & (y[None, None] > 0)).sum(-1)
    fp_pairs = k * (k - 1) * 0.5 - tp * (tp - 1) * 0.5
    return float(fp_pairs.sum(-1).mean())


def f1_single_cond(b_m, y):
    # b_m: (S, N, L), y: (N, L)
    yt = y[None] > 0
    tp = (b_m & yt).sum()
    fp = (b_m & ~yt).sum()
    fn = (~b_m & yt).sum()
    return 200.0 * tp / max(2 * tp + fp + fn, 1)


def fit_class_tau(p, y):
    # Coordinate-wise optimal threshold per class maximizing class F1, regularized/shrunk toward 0.25
    L = p.shape[-1]
    taus = np.full(L, 0.25, dtype=np.float64)
    yt = y[None, None] > 0
    for l in range(L):
        pl = p[..., l]
        yl = yt[..., l]
        best_t, best_f1 = 0.25, -1.0
        for tau in TAU_GRID:
            bl = pl > tau
            tp = (bl & yl).sum()
            fp = (bl & ~yl).sum()
            fn = (~bl & yl).sum()
            f1l = 200.0 * tp / max(2 * tp + fp + fn, 1)
            if f1l > best_f1 + 1e-12:
                best_t, best_f1 = float(tau), f1l
        # mild shrinkage toward 0.25 (0.5*best + 0.5*0.25) to prevent overfitting & FP blowup
        taus[l] = 0.5 * best_t + 0.5 * 0.25
    return taus


def fit_all_fold(p, y, prior):
    b0 = p > 0.25
    mi0, ma0 = st.f1(b0, y)
    fp0 = calc_fp_only(b0, y)
    lg = st.logit(p)

    # 1) Unconstrained 1-scalar tau maximizing Micro
    best_tau_mi = (0.25, mi0)
    ks_by_tau = []
    for tau in TAU_GRID:
        bt = p > tau
        ks_by_tau.append((float(tau), bt.sum(-1)))
        mi, _ = st.f1(bt, y)
        if mi > best_tau_mi[1] + 1e-12:
            best_tau_mi = (float(tau), mi)

    # 2) Per-condition tau_m (6 scalars) maximizing Micro per missing condition
    tau_m = np.full(p.shape[1], 0.25, dtype=np.float64)
    for m_idx in range(p.shape[1]):
        best_t, best_f = 0.25, -1.0
        for tau in TAU_GRID:
            f = f1_single_cond(p[:, m_idx] > tau, y)
            if f > best_f + 1e-12:
                best_t, best_f = float(tau), f
        tau_m[m_idx] = best_t

    bt_m = p > tau_m[None, :, None, None]
    km = bt_m.sum(-1)
    mi_tm, ma_tm = st.f1(bt_m, y)
    # 2a) CondTau + N2 (Micro >= mi_tm)
    # 2b) CondTau + N2 (Micro >= mi0 + 0.05)
    a_cm_00, best_ma_cm00 = 0.0, ma_tm
    a_cm_n0, best_ma_cmn0 = 0.0, ma_tm if mi_tm >= mi0 + 0.05 - 1e-12 else ma0
    for a in ALPHA_COARSE:
        if a == 0.0:
            continue
        b = st.rank(lg - float(a) * prior, km)
        mi, ma = st.f1(b, y)
        if mi >= mi_tm - 1e-12 and ma > best_ma_cm00 + 1e-12:
            a_cm_00, best_ma_cm00 = float(a), ma
        if mi >= mi0 + 0.05 - 1e-12 and ma > best_ma_cmn0 + 1e-12:
            a_cm_n0, best_ma_cmn0 = float(a), ma

    # 3) Single-pass N2_TauJoint
    j105_05 = (0.25, 0.0, ma0)
    j110_05 = (0.25, 0.0, ma0)
    junc_05 = (0.25, 0.0, ma0)
    jsum_105 = (0.25, 0.0, mi0 + ma0)

    for a in ALPHA_COARSE:
        s = lg - float(a) * prior
        order = np.argsort(-s, axis=-1)
        ranks = np.argsort(order, axis=-1)
        for tau, k in ks_by_tau:
            b = ranks < k[..., None]
            mi, ma = st.f1(b, y)
            if mi >= mi0 + 0.05 - 1e-12:
                if ma > junc_05[2] + 1e-12:
                    junc_05 = (tau, float(a), ma)
                if ma > j105_05[2] + 1e-12 or ma > j110_05[2] + 1e-12:
                    fp = calc_fp_only(b, y)
                    if fp <= fp0 * 1.05 + 1e-6 and ma > j105_05[2] + 1e-12:
                        j105_05 = (tau, float(a), ma)
                    if fp <= fp0 * 1.10 + 1e-6 and ma > j110_05[2] + 1e-12:
                        j110_05 = (tau, float(a), ma)
            if mi >= mi0 - 1e-12 and (mi + ma) > jsum_105[2] + 1e-12:
                fp = calc_fp_only(b, y)
                if fp <= fp0 * 1.05 + 1e-6:
                    jsum_105 = (tau, float(a), mi + ma)

    # 4) Single-pass PriorThresh
    pr_c = prior - np.mean(prior)
    p105_05 = (0.25, 0.0, ma0)
    punc_05 = (0.25, 0.0, ma0)
    logit_taus = [(float(tau), float(st.logit(np.array(tau, dtype=np.float64)))) for tau in TAU_GRID]
    for a in ALPHA_COARSE:
        s = lg - float(a) * pr_c
        for tau, ltau in logit_taus:
            b = s > ltau
            mi, ma = st.f1(b, y)
            if mi >= mi0 + 0.05 - 1e-12:
                if ma > punc_05[2] + 1e-12:
                    punc_05 = (tau, float(a), ma)
                if ma > p105_05[2] + 1e-12:
                    fp = calc_fp_only(b, y)
                    if fp <= fp0 * 1.05 + 1e-6:
                        p105_05 = (tau, float(a), ma)

    # 5) ClassTau (shrunk)
    ctau = fit_class_tau(p, y)

    return dict(
        tau_mi=best_tau_mi[0],
        tau_m=tau_m.tolist(),
        a_cm_00=a_cm_00,
        a_cm_n0=a_cm_n0,
        j105_05=(j105_05[0], j105_05[1]),
        j110_05=(j110_05[0], j110_05[1]),
        junc_05=(junc_05[0], junc_05[1]),
        jsum_105=(jsum_105[0], jsum_105[1]),
        p105_05=(p105_05[0], p105_05[1]),
        punc_05=(punc_05[0], punc_05[1]),
        ctau=ctau.tolist(),
    )


def eval_one_cell(args):
    version_name, arm_code, src_prefix, k = args
    batch = '123'
    y, g, x = raw(k)
    u, v = m1pred(k, 'archive', 3)
    prior = x['prior']
    source = out / (src_prefix + batch) / k
    h = np.stack([np.load(folder(batch, proto(k), arm_code) / f'{arm_code}_s{s}_valid.npz')['p'] for s in batch])
    ix = np.arange(len(y))
    folds = list(GroupKFold(n_splits=len(np.unique(g)) if k.startswith('m') else 5).split(ix, groups=g))
    settings = [r for r in json.loads((source / 'calibration.json').read_text()) if r['arm'] == arm_code and r['mode'] == 'cv']

    p_oof = np.zeros_like(u)
    b_oof = {m: np.zeros_like(u, dtype=bool) for m in METHODS}
    fold_params = []

    for j, (tr, te) in enumerate(folds):
        cf = settings[j]
        pb = st.fuse((u, v, h), cf['lam'], [0] * 3)[0]
        wt = np.asarray(cf['w'], dtype='f')[:, None, None, None]
        p = (1.0 - wt) * pb + wt * h
        p_oof[:, :, te] = p[:, :, te]

        p_tr, y_tr, p_te = p[:, :, tr], y[tr], p[:, :, te]
        fp = fit_all_fold(p_tr, y_tr, prior)
        fp['fold'] = j
        fold_params.append(fp)

        b_oof['N0_fixed025'][:, :, te] = p_te > 0.25
        b_oof['N2_orig_tol10'][:, :, te] = apply_n2(p_te, prior, cf['alpha'], 0.25)
        b_oof['Tau_MicroOpt_uncon'][:, :, te] = p_te > fp['tau_mi']
        b_oof['CondTau_MicroOpt'][:, :, te] = p_te > np.asarray(fp['tau_m'])[None, :, None, None]
        b_oof['CondTau_N2_tol00'][:, :, te] = apply_n2(p_te, prior, fp['a_cm_00'], fp['tau_m'])
        b_oof['CondTau_N2_vsN0'][:, :, te] = apply_n2(p_te, prior, fp['a_cm_n0'], fp['tau_m'])
        b_oof['N2_TauJoint_fp105_m05'][:, :, te] = apply_n2(p_te, prior, fp['j105_05'][1], fp['j105_05'][0])
        b_oof['N2_TauJoint_fp110_m05'][:, :, te] = apply_n2(p_te, prior, fp['j110_05'][1], fp['j110_05'][0])
        b_oof['N2_TauJoint_uncon_m05'][:, :, te] = apply_n2(p_te, prior, fp['junc_05'][1], fp['junc_05'][0])
        b_oof['N2_TauJoint_sum_fp105'][:, :, te] = apply_n2(p_te, prior, fp['jsum_105'][1], fp['jsum_105'][0])
        b_oof['PriorThresh_fp105_m05'][:, :, te] = apply_prior_thresh(p_te, prior, fp['p105_05'][1], fp['p105_05'][0])
        b_oof['PriorThresh_uncon_m05'][:, :, te] = apply_prior_thresh(p_te, prior, fp['punc_05'][1], fp['punc_05'][0])
        b_oof['ClassTau_MicroMacro'][:, :, te] = p_te > np.asarray(fp['ctau'])[None, None, None, :]

    rows = []
    for m in METHODS:
        z = measure(b_oof[m], y, p_oof)
        rows.append(dict(version=version_name, cell=cells[k], proto=proto(k), method=m, **z))
    return k, rows, fold_params


def run_for_version(version_name, arm_code, src_prefix):
    print(f'\n================ {version_name} ({arm_code}) ================')
    t0 = time.time()
    tasks = [(version_name, arm_code, src_prefix, k) for k in cells]
    all_rows = []
    all_params = {}
    with ProcessPoolExecutor(max_workers=9) as ex:
        for k, rows, fparams in ex.map(eval_one_cell, tasks):
            all_rows.extend(rows)
            all_params[k] = fparams
    print(f'  All 9 cells finished in {time.time() - t0:.1f}s')

    out_csv = OUT_DIR / f'valid_cv_v2_{version_name}.csv'
    with out_csv.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    def grp_mean(rows_sub, m_name):
        rr = [r for r in rows_sub if r['method'] == m_name]
        return {col: float(np.mean([r[col] for r in rr])) for col in cols}

    piv = {m: grp_mean(all_rows, m) for m in METHODS}
    base = piv['N0_fixed025']
    print(f'\n--- {version_name} ALL-9 Out-of-Fold Valid CV (Delta vs N0_fixed025) ---')
    header = f"{'Method':24s} | {'Micro':>7s} {'dMi':>7s} | {'Macro':>7s} {'dMa':>7s} | {'Multi':>7s} {'dMu':>7s} | {'FP':>7s} {'dFP%':>7s} | {'Mi>=0':>5s} {'Both':>4s}"
    print(header)
    print('-' * len(header))
    by_cell_0 = {r['cell']: r for r in all_rows if r['method'] == 'N0_fixed025'}
    for m in METHODS:
        r = piv[m]
        dmi = r['Micro'] - base['Micro']
        dma = r['Macro'] - base['Macro']
        dmu = r['Multi'] - base['Multi']
        dfp_pct = 100.0 * (r['FalsePairs'] - base['FalsePairs']) / base['FalsePairs']
        by_cell_m = {r_['cell']: r_ for r_ in all_rows if r_['method'] == m}
        n_mi = sum(1 for c_ in by_cell_0 if (by_cell_m[c_]['Micro'] - by_cell_0[c_]['Micro']) >= -1e-9)
        n_both = sum(1 for c_ in by_cell_0 if (by_cell_m[c_]['Micro'] - by_cell_0[c_]['Micro']) >= -1e-9 and (by_cell_m[c_]['Macro'] - by_cell_0[c_]['Macro']) > 1e-9)
        print(f"{m:24s} | {r['Micro']:7.3f} {dmi:+7.3f} | {r['Macro']:7.3f} {dma:+7.3f} | {r['Multi']:7.3f} {dmu:+7.3f} | {r['FalsePairs']:7.1f} {dfp_pct:+6.2f}% | {n_mi:2d}/9  {n_both:2d}/9")

    for proto_name in ['MOSEI_U', 'MOSEI_A', 'M3ED']:
        sub_rows = [r for r in all_rows if r['proto'] == proto_name]
        b0 = grp_mean(sub_rows, 'N0_fixed025')
        print(f'  [{proto_name}]')
        for m in ['N2_orig_tol10', 'CondTau_N2_vsN0', 'N2_TauJoint_fp105_m05', 'N2_TauJoint_uncon_m05', 'PriorThresh_uncon_m05', 'ClassTau_MicroMacro']:
            rm = grp_mean(sub_rows, m)
            print(f"    {m:24s}: dMi={rm['Micro']-b0['Micro']:+.3f}, dMa={rm['Macro']-b0['Macro']:+.3f}, dMu={rm['Multi']-b0['Multi']:+.3f}, dFP%={100*(rm['FalsePairs']-b0['FalsePairs'])/b0['FalsePairs']:+.2f}%")


if __name__ == '__main__':
    run_for_version('B10_010_010', 'r10p10', 'first')
    run_for_version('SchemeB_005_0025', 'r050p025', 'next')
