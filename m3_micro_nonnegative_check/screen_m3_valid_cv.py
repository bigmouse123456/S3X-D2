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

ALPHA_GRID = np.round(np.arange(0.0, 0.501, 0.01), 4)
ALPHA_COARSE = np.round(np.arange(0.0, 0.501, 0.02), 4)
TAU_GRID = np.round(np.arange(0.20, 0.351, 0.005), 4)

METHODS = [
    'N0_fixed025',
    'N2_orig_tol10',
    'N2_tol00',
    'N2_prot45_tol00',
    'TauOnly_fp100',
    'N2_TauJoint_fp100_m00',
    'N2_TauJoint_fp100_m05',
    'N2_TauJoint_fp102_m05',
    'PriorThresh_fp100_m00',
    'PriorThresh_fp100_m05',
    'PriorThresh_fp102_m05',
]


def apply_n2(p, prior, alpha, tau=0.25):
    k = (p > tau).sum(-1)
    if alpha == 0.0:
        return p > tau
    return st.rank(st.logit(p) - float(alpha) * prior, k)


def apply_n2_prot(p, prior, alpha, cap=0.45):
    b0 = p > 0.25
    k = b0.sum(-1)
    if alpha == 0.0:
        return b0
    s = st.logit(p) - float(alpha) * prior
    s = np.where(p >= cap, s + 100.0, s)
    return st.rank(s, k)


def apply_prior_thresh(p, prior, alpha, tau):
    pr_c = prior - np.mean(prior)
    s = st.logit(p) - float(alpha) * pr_c
    return s > st.logit(np.array(tau, dtype=np.float64))


def calc_fp_only(b, y):
    k = b.sum(-1)
    tp = (b & (y[None, None] > 0)).sum(-1)
    fp_pairs = k * (k - 1) * 0.5 - tp * (tp - 1) * 0.5
    return float(fp_pairs.sum(-1).mean())


def fit_all_methods_fold(p, y, prior):
    b0 = p > 0.25
    k0 = b0.sum(-1)
    mi0, ma0 = st.f1(b0, y)
    fp0 = calc_fp_only(b0, y)
    lg = st.logit(p)

    # 1) N2_tol00
    a_t0, best_ma_t0 = 0.0, ma0
    for a in ALPHA_GRID:
        if a == 0.0:
            continue
        b = st.rank(lg - float(a) * prior, k0)
        mi, ma = st.f1(b, y)
        if mi >= mi0 - 1e-12 and ma > best_ma_t0 + 1e-12:
            a_t0, best_ma_t0 = float(a), ma

    # 2) N2_prot45_tol00
    a_p45, best_ma_p45 = 0.0, ma0
    for a in ALPHA_GRID:
        if a == 0.0:
            continue
        b = apply_n2_prot(p, prior, a, cap=0.45)
        mi, ma = st.f1(b, y)
        if mi >= mi0 - 1e-12 and ma > best_ma_p45 + 1e-12:
            a_p45, best_ma_p45 = float(a), ma

    # 3) Single-pass N2_TauJoint (and TauOnly)
    best_tau_only = (0.25, mi0)
    j100_00 = (0.25, 0.0, ma0)
    j100_05 = (0.25, 0.0, ma0)
    j102_05 = (0.25, 0.0, ma0)

    # Pre-sort scores once per alpha! Huge speedup: argsort only 26 times instead of 806 times!
    # For each alpha, rank order is fixed; top-k simply checks rank_pos < k[..., None]!
    ks_by_tau = [(float(tau), (p > tau).sum(-1)) for tau in TAU_GRID]
    # TauOnly check
    for tau, k in ks_by_tau:
        bt = p > tau
        mi, _ = st.f1(bt, y)
        if mi > best_tau_only[1] + 1e-12:
            if calc_fp_only(bt, y) <= fp0 * 1.0001:
                best_tau_only = (tau, mi)

    L = p.shape[-1]
    for a in ALPHA_COARSE:
        s = lg - float(a) * prior
        # rank position of each class in descending order of s
        order = np.argsort(-s, axis=-1)
        ranks = np.argsort(order, axis=-1)
        for tau, k in ks_by_tau:
            b = ranks < k[..., None]
            mi, ma = st.f1(b, y)
            if mi >= mi0 - 1e-12:
                need1 = ma > j100_00[2] + 1e-12
                need2 = (mi >= mi0 + 0.05 - 1e-12) and (ma > j100_05[2] + 1e-12)
                need3 = (mi >= mi0 + 0.05 - 1e-12) and (ma > j102_05[2] + 1e-12)
                if need1 or need2 or need3:
                    fp = calc_fp_only(b, y)
                    if need1 and fp <= fp0 * 1.00 + 1e-6:
                        j100_00 = (tau, float(a), ma)
                    if need2 and fp <= fp0 * 1.00 + 1e-6:
                        j100_05 = (tau, float(a), ma)
                    if need3 and fp <= fp0 * 1.02 + 1e-6:
                        j102_05 = (tau, float(a), ma)

    # 4) Single-pass PriorThresh
    pr_c = prior - np.mean(prior)
    p100_00 = (0.25, 0.0, ma0)
    p100_05 = (0.25, 0.0, ma0)
    p102_05 = (0.25, 0.0, ma0)
    logit_taus = [(float(tau), float(st.logit(np.array(tau, dtype=np.float64)))) for tau in TAU_GRID]
    for a in ALPHA_COARSE:
        s = lg - float(a) * pr_c
        for tau, ltau in logit_taus:
            b = s > ltau
            mi, ma = st.f1(b, y)
            if mi >= mi0 - 1e-12:
                need1 = ma > p100_00[2] + 1e-12
                need2 = (mi >= mi0 + 0.05 - 1e-12) and (ma > p100_05[2] + 1e-12)
                need3 = (mi >= mi0 + 0.05 - 1e-12) and (ma > p102_05[2] + 1e-12)
                if need1 or need2 or need3:
                    fp = calc_fp_only(b, y)
                    if need1 and fp <= fp0 * 1.00 + 1e-6:
                        p100_00 = (tau, float(a), ma)
                    if need2 and fp <= fp0 * 1.00 + 1e-6:
                        p100_05 = (tau, float(a), ma)
                    if need3 and fp <= fp0 * 1.02 + 1e-6:
                        p102_05 = (tau, float(a), ma)

    return dict(
        a_t0=a_t0,
        a_p45=a_p45,
        tau_only=best_tau_only[0],
        j100_00=(j100_00[0], j100_00[1]),
        j100_05=(j100_05[0], j100_05[1]),
        j102_05=(j102_05[0], j102_05[1]),
        p100_00=(p100_00[0], p100_00[1]),
        p100_05=(p100_05[0], p100_05[1]),
        p102_05=(p102_05[0], p102_05[1]),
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
    assert len(settings) == len(folds)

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
        fp = fit_all_methods_fold(p_tr, y_tr, prior)
        fp['fold'] = j
        fp['a_orig'] = cf['alpha']
        fold_params.append(fp)

        b_oof['N0_fixed025'][:, :, te] = p_te > 0.25
        b_oof['N2_orig_tol10'][:, :, te] = apply_n2(p_te, prior, cf['alpha'], 0.25)
        b_oof['N2_tol00'][:, :, te] = apply_n2(p_te, prior, fp['a_t0'], 0.25)
        b_oof['N2_prot45_tol00'][:, :, te] = apply_n2_prot(p_te, prior, fp['a_p45'], cap=0.45)
        b_oof['TauOnly_fp100'][:, :, te] = p_te > fp['tau_only']
        b_oof['N2_TauJoint_fp100_m00'][:, :, te] = apply_n2(p_te, prior, fp['j100_00'][1], fp['j100_00'][0])
        b_oof['N2_TauJoint_fp100_m05'][:, :, te] = apply_n2(p_te, prior, fp['j100_05'][1], fp['j100_05'][0])
        b_oof['N2_TauJoint_fp102_m05'][:, :, te] = apply_n2(p_te, prior, fp['j102_05'][1], fp['j102_05'][0])
        b_oof['PriorThresh_fp100_m00'][:, :, te] = apply_prior_thresh(p_te, prior, fp['p100_00'][1], fp['p100_00'][0])
        b_oof['PriorThresh_fp100_m05'][:, :, te] = apply_prior_thresh(p_te, prior, fp['p100_05'][1], fp['p100_05'][0])
        b_oof['PriorThresh_fp102_m05'][:, :, te] = apply_prior_thresh(p_te, prior, fp['p102_05'][1], fp['p102_05'][0])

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

    out_csv = OUT_DIR / f'valid_cv_{version_name}.csv'
    with out_csv.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    (OUT_DIR / f'valid_cv_params_{version_name}.json').write_text(json.dumps(all_params, indent=2))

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
        for m in ['N2_orig_tol10', 'N2_tol00', 'N2_TauJoint_fp100_m00', 'N2_TauJoint_fp100_m05', 'PriorThresh_fp100_m00', 'PriorThresh_fp100_m05']:
            rm = grp_mean(sub_rows, m)
            print(f"    {m:24s}: dMi={rm['Micro']-b0['Micro']:+.3f}, dMa={rm['Macro']-b0['Macro']:+.3f}, dMu={rm['Multi']-b0['Multi']:+.3f}, dFP%={100*(rm['FalsePairs']-b0['FalsePairs'])/b0['FalsePairs']:+.2f}%")


if __name__ == '__main__':
    run_for_version('B10_010_010', 'r10p10', 'first')
    run_for_version('SchemeB_005_0025', 'r050p025', 'next')
