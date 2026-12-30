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
L025 = float(st.logit(np.array(0.25, dtype=np.float64)))


def apply_n2(p, prior, alpha, k_override=None):
    k = (p > 0.25).sum(-1) if k_override is None else k_override
    if alpha == 0.0:
        if k_override is None:
            return p > 0.25
        return st.rank(st.logit(p), k)
    return st.rank(st.logit(p) - float(alpha) * prior, k)


def apply_c4_srr(p, prior, mu_ml, gamma=0.5, beta=0.1, rr=0.15):
    # Exact C4_srr15 formula
    # mu_ml: (6, L)
    l_pi = prior[None, None, None, :]
    l_mu = st.logit(np.clip(mu_ml, 1e-6, 1.0 - 1e-6))[None, :, None, :]
    s = st.logit(p) + gamma * (l_pi - l_mu) + beta * (1.0 - p.sum(-1, keepdims=True))
    k = (s > L025).sum(-1)
    return st.rank(s - rr * l_pi, k)


def apply_sum_center_n2(p, prior, beta, alpha):
    # Pure sample-level sum-centering (NO mu_ml!) + N2 prior rerank
    s = st.logit(p) + beta * (1.0 - p.sum(-1, keepdims=True))
    k = (s > L025).sum(-1)
    return st.rank(s - float(alpha) * prior, k)


def apply_empty_rescue_n2(p, prior, tau_rescue, alpha):
    # Native-K, plus if K==0 and max(p) > tau_rescue -> K=1 (0 FalsePairs added!)
    k = (p > 0.25).sum(-1)
    rescue = (k == 0) & (p.max(-1) > tau_rescue)
    k = k + rescue.astype(k.dtype)
    return st.rank(st.logit(p) - float(alpha) * prior, k)


def fit_alpha_given_k(lg_score, k, y, prior, mi_target):
    best_a, best_ma = 0.0, -1.0
    for a in ALPHA_GRID:
        b = st.rank(lg_score - float(a) * prior, k)
        mi, ma = st.f1(b, y)
        if mi >= mi_target - 1e-12 and ma > best_ma + 1e-12:
            best_a, best_ma = float(a), ma
    return best_a


METHODS = [
    'N0_fixed025',
    'N2_orig_tol10',
    'C4_srr15',
    'EmptyRescue_015_only',
    'EmptyRescue_018_only',
    'EmptyRescue_020_only',
    'EmptyRescue_015_N2_mi0',
    'EmptyRescue_018_N2_mi0',
    'EmptyRescue_015_N2_a15',
    'EmptyRescue_015_N2_a20',
    'SumCtr_b10_only',
    'SumCtr_b20_only',
    'SumCtr_b30_only',
    'SumCtr_b20_N2_mi0',
    'SumCtr_b30_N2_mi0',
    'SumCtr_b20_N2_a15',
    'SumCtr_b30_N2_a15',
    'SumCtr_b30_N2_a20',
]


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

    for j, (tr, te) in enumerate(folds):
        cf = settings[j]
        pb = st.fuse((u, v, h), cf['lam'], [0] * 3)[0]
        wt = np.asarray(cf['w'], dtype='f')[:, None, None, None]
        p = (1.0 - wt) * pb + wt * h
        p_oof[:, :, te] = p[:, :, te]

        p_tr, y_tr, p_te = p[:, :, tr], y[tr], p[:, :, te]
        mi0_tr, _ = st.f1(p_tr > 0.25, y_tr)
        mu_ml = p_tr.mean(axis=(0, 2))  # (6, L)

        # N0 & N2_orig & C4_srr15
        b_oof['N0_fixed025'][:, :, te] = p_te > 0.25
        b_oof['N2_orig_tol10'][:, :, te] = apply_n2(p_te, prior, cf['alpha'])
        b_oof['C4_srr15'][:, :, te] = apply_c4_srr(p_te, prior, mu_ml, 0.5, 0.1, 0.15)

        # EmptyRescue only
        b_oof['EmptyRescue_015_only'][:, :, te] = apply_empty_rescue_n2(p_te, prior, 0.15, 0.0)
        b_oof['EmptyRescue_018_only'][:, :, te] = apply_empty_rescue_n2(p_te, prior, 0.18, 0.0)
        b_oof['EmptyRescue_020_only'][:, :, te] = apply_empty_rescue_n2(p_te, prior, 0.20, 0.0)

        # EmptyRescue + N2 (fit alpha s.t. Micro >= Micro(N0))
        lg_tr = st.logit(p_tr)
        for tau_r, m_name in [(0.15, 'EmptyRescue_015_N2_mi0'), (0.18, 'EmptyRescue_018_N2_mi0')]:
            k_tr = (p_tr > 0.25).sum(-1)
            k_tr = k_tr + ((k_tr == 0) & (p_tr.max(-1) > tau_r)).astype(k_tr.dtype)
            a_fit = fit_alpha_given_k(lg_tr, k_tr, y_tr, prior, mi0_tr)
            b_oof[m_name][:, :, te] = apply_empty_rescue_n2(p_te, prior, tau_r, a_fit)

        b_oof['EmptyRescue_015_N2_a15'][:, :, te] = apply_empty_rescue_n2(p_te, prior, 0.15, 0.15)
        b_oof['EmptyRescue_015_N2_a20'][:, :, te] = apply_empty_rescue_n2(p_te, prior, 0.15, 0.20)

        # SumCtr only
        b_oof['SumCtr_b10_only'][:, :, te] = apply_sum_center_n2(p_te, prior, 0.10, 0.0)
        b_oof['SumCtr_b20_only'][:, :, te] = apply_sum_center_n2(p_te, prior, 0.20, 0.0)
        b_oof['SumCtr_b30_only'][:, :, te] = apply_sum_center_n2(p_te, prior, 0.30, 0.0)

        # SumCtr + N2 (fit alpha s.t. Micro >= Micro(N0))
        for beta, m_name in [(0.20, 'SumCtr_b20_N2_mi0'), (0.30, 'SumCtr_b30_N2_mi0')]:
            s_tr = lg_tr + beta * (1.0 - p_tr.sum(-1, keepdims=True))
            k_tr = (s_tr > L025).sum(-1)
            a_fit = fit_alpha_given_k(s_tr, k_tr, y_tr, prior, mi0_tr)
            b_oof[m_name][:, :, te] = apply_sum_center_n2(p_te, prior, beta, a_fit)

        b_oof['SumCtr_b20_N2_a15'][:, :, te] = apply_sum_center_n2(p_te, prior, 0.20, 0.15)
        b_oof['SumCtr_b30_N2_a15'][:, :, te] = apply_sum_center_n2(p_te, prior, 0.30, 0.15)
        b_oof['SumCtr_b30_N2_a20'][:, :, te] = apply_sum_center_n2(p_te, prior, 0.30, 0.20)

    rows = []
    for m in METHODS:
        z = measure(b_oof[m], y, p_oof)
        rows.append(dict(version=version_name, cell=cells[k], proto=proto(k), method=m, **z))
    return k, rows


def run_for_version(version_name, arm_code, src_prefix):
    print(f'\n================ {version_name} ({arm_code}) ================')
    t0 = time.time()
    tasks = [(version_name, arm_code, src_prefix, k) for k in cells]
    all_rows = []
    with ProcessPoolExecutor(max_workers=9) as ex:
        for k, rows in ex.map(eval_one_cell, tasks):
            all_rows.extend(rows)
    print(f'  All 9 cells finished in {time.time() - t0:.1f}s')

    out_csv = OUT_DIR / f'valid_cv_v3_{version_name}.csv'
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
        for m in ['N2_orig_tol10', 'C4_srr15', 'EmptyRescue_015_N2_mi0', 'EmptyRescue_015_N2_a20', 'SumCtr_b30_N2_mi0', 'SumCtr_b30_N2_a20']:
            rm = grp_mean(sub_rows, m)
            print(f"    {m:24s}: dMi={rm['Micro']-b0['Micro']:+.3f}, dMa={rm['Macro']-b0['Macro']:+.3f}, dMu={rm['Multi']-b0['Multi']:+.3f}, dFP%={100*(rm['FalsePairs']-b0['FalsePairs'])/b0['FalsePairs']:+.2f}%")


if __name__ == '__main__':
    run_for_version('B10_010_010', 'r10p10', 'first')
    run_for_version('SchemeB_005_0025', 'r050p025', 'next')
