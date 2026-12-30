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
L025 = float(st.logit(np.array(0.25, dtype=np.float64)))


def apply_c4_gen(p, prior, mu_ml, gamma=0.5, beta=0.1, rr=0.15, target_k=1.0):
    l_pi = prior[None, None, None, :]
    l_mu = st.logit(np.clip(mu_ml, 1e-6, 1.0 - 1e-6))[None, :, None, :]
    s = st.logit(p) + gamma * (l_pi - l_mu) + beta * (target_k - p.sum(-1, keepdims=True))
    k = (s > L025).sum(-1)
    if rr == 0.0:
        return s > L025
    return st.rank(s - rr * l_pi, k)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


METHODS = [
    'N0_fixed025',
    'N2_orig_tol10',
    'C4_srr15_orig',          # gamma=0.5, beta=0.1, rr=0.15, target=1.0 (already locked in our archive!)
    'C4_srr10',               # gamma=0.5, beta=0.1, rr=0.10, target=1.0
    'C4_srr20',               # gamma=0.5, beta=0.1, rr=0.20, target=1.0
    'C4_g03_b10_rr15',        # gamma=0.3, beta=0.1, rr=0.15, target=1.0
    'C4_g03_b10_rr20',        # gamma=0.3, beta=0.1, rr=0.20, target=1.0
    'C4_g05_b00_rr15',        # gamma=0.5, beta=0.0, rr=0.15 (ablate sum term)
    'C4_g03_b00_rr15',        # gamma=0.3, beta=0.0, rr=0.15
    'C4_Kbar_g05_b10_rr15',   # gamma=0.5, beta=0.1, rr=0.15, target=sum(pi_train)
    'C4_Kbar_g03_b10_rr15',   # gamma=0.3, beta=0.1, rr=0.15, target=sum(pi_train)
    'C4_Kbar_g05_b15_rr15',   # gamma=0.5, beta=0.15, rr=0.15, target=sum(pi_train)
]


def eval_one_cell(args):
    version_name, arm_code, src_prefix, k = args
    batch = '123'
    y, g, x = raw(k)
    u, v = m1pred(k, 'archive', 3)
    prior = x['prior']
    k_bar = float(sigmoid(prior).sum())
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

        p_tr, p_te = p[:, :, tr], p[:, :, te]
        mu_ml = p_tr.mean(axis=(0, 2))

        b_oof['N0_fixed025'][:, :, te] = p_te > 0.25
        b_oof['N2_orig_tol10'][:, :, te] = native(p_te, prior, cf['alpha'])
        b_oof['C4_srr15_orig'][:, :, te] = apply_c4_gen(p_te, prior, mu_ml, 0.5, 0.1, 0.15, 1.0)
        b_oof['C4_srr10'][:, :, te] = apply_c4_gen(p_te, prior, mu_ml, 0.5, 0.1, 0.10, 1.0)
        b_oof['C4_srr20'][:, :, te] = apply_c4_gen(p_te, prior, mu_ml, 0.5, 0.1, 0.20, 1.0)
        b_oof['C4_g03_b10_rr15'][:, :, te] = apply_c4_gen(p_te, prior, mu_ml, 0.3, 0.1, 0.15, 1.0)
        b_oof['C4_g03_b10_rr20'][:, :, te] = apply_c4_gen(p_te, prior, mu_ml, 0.3, 0.1, 0.20, 1.0)
        b_oof['C4_g05_b00_rr15'][:, :, te] = apply_c4_gen(p_te, prior, mu_ml, 0.5, 0.0, 0.15, 1.0)
        b_oof['C4_g03_b00_rr15'][:, :, te] = apply_c4_gen(p_te, prior, mu_ml, 0.3, 0.0, 0.15, 1.0)
        b_oof['C4_Kbar_g05_b10_rr15'][:, :, te] = apply_c4_gen(p_te, prior, mu_ml, 0.5, 0.1, 0.15, k_bar)
        b_oof['C4_Kbar_g03_b10_rr15'][:, :, te] = apply_c4_gen(p_te, prior, mu_ml, 0.3, 0.1, 0.15, k_bar)
        b_oof['C4_Kbar_g05_b15_rr15'][:, :, te] = apply_c4_gen(p_te, prior, mu_ml, 0.5, 0.15, 0.15, k_bar)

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

    out_csv = OUT_DIR / f'valid_cv_v4_{version_name}.csv'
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
        for m in ['N2_orig_tol10', 'C4_srr15_orig', 'C4_g03_b10_rr15', 'C4_g03_b10_rr20', 'C4_Kbar_g05_b10_rr15', 'C4_Kbar_g03_b10_rr15']:
            rm = grp_mean(sub_rows, m)
            print(f"    {m:24s}: dMi={rm['Micro']-b0['Micro']:+.3f}, dMa={rm['Macro']-b0['Macro']:+.3f}, dMu={rm['Multi']-b0['Multi']:+.3f}, dFP%={100*(rm['FalsePairs']-b0['FalsePairs'])/b0['FalsePairs']:+.2f}%")


if __name__ == '__main__':
    run_for_version('B10_010_010', 'r10p10', 'first')
    run_for_version('SchemeB_005_0025', 'r050p025', 'next')
