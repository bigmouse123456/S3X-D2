"""One-Factor-at-a-Time Hyperparameter Sensitivity Analysis for M3 (C4_g03_b10_rr20)
strictly on ALL-9 Out-of-Fold Validation GroupKFold CV (ZERO test-set access).

Default point: gamma=0.3, beta=0.10, rr=0.20 (threshold=0.25).
Sweeps:
  1) gamma in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]      (beta=0.10, rr=0.20)
  2) beta  in [0.0, 0.05, 0.10, 0.15, 0.20]       (gamma=0.3, rr=0.20)
  3) rr    in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30] (gamma=0.3, beta=0.10)
"""
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

DIR = Path(__file__).resolve().parent
ROOT = DIR.parent

sys.path.insert(0, str(ROOT / 'dser_loss_search_20261230'))
sys.path.insert(0, str(ROOT / 'dser_loss_search_20261230/positive_m2'))

from eval_m2 import *
from refit import GroupKFold

ARM_CODE = 'r050p025'
BATCH = '123'
L025 = float(st.logit(np.array(0.25, dtype=np.float64)))

SWEEPS = []
# Baseline N0 (@0.25)
SWEEPS.append(('baseline', 0.0, 0.0, 0.0, 0.0))
# 1) gamma sweep
for g_val in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
    SWEEPS.append(('gamma', g_val, g_val, 0.10, 0.20))
# 2) beta sweep
for b_val in [0.0, 0.05, 0.10, 0.15, 0.20]:
    SWEEPS.append(('beta', b_val, 0.30, b_val, 0.20))
# 3) rr sweep
for r_val in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]:
    SWEEPS.append(('rr', r_val, 0.30, 0.10, r_val))


def apply_c4(p, prior, mu_ml, gamma, beta, rr):
    l_pi = prior[None, None, None, :]
    l_mu = st.logit(np.clip(mu_ml, 1e-6, 1.0 - 1e-6))[None, :, None, :]
    s = st.logit(p) + float(gamma) * (l_pi - l_mu) + float(beta) * (1.0 - p.sum(-1, keepdims=True))
    k = (s > L025).sum(-1)
    if rr == 0.0:
        return s > L025
    return st.rank(s - float(rr) * l_pi, k)


def eval_cell(k):
    y, g, x = raw(k)
    u, v = m1pred(k, 'archive', 3)
    prior = x['prior']
    source = out / ('next' + BATCH) / k
    h = np.stack([np.load(folder(BATCH, proto(k), ARM_CODE) / f'{ARM_CODE}_s{s}_valid.npz')['p'] for s in BATCH])
    ix = np.arange(len(y))
    folds = list(GroupKFold(n_splits=len(np.unique(g)) if k.startswith('m') else 5).split(ix, groups=g))
    settings = [r for r in json.loads((source / 'calibration.json').read_text()) if r['arm'] == ARM_CODE and r['mode'] == 'cv']

    p_oof = np.zeros_like(u)
    b_oof = {i: np.zeros_like(u, dtype=bool) for i in range(len(SWEEPS))}

    for j, (tr, te) in enumerate(folds):
        cf = settings[j]
        pb = st.fuse((u, v, h), cf['lam'], [0] * 3)[0]
        wt = np.asarray(cf['w'], dtype='f')[:, None, None, None]
        p = (1.0 - wt) * pb + wt * h
        p_oof[:, :, te] = p[:, :, te]
        p_tr, p_te = p[:, :, tr], p[:, :, te]
        mu_ml = p_tr.mean(axis=(0, 2))

        for i, (pname, pval, gv, bv, rv) in enumerate(SWEEPS):
            if pname == 'baseline':
                b_oof[i][:, :, te] = p_te > 0.25
            else:
                b_oof[i][:, :, te] = apply_c4(p_te, prior, mu_ml, gv, bv, rv)

    rows = []
    for i, (pname, pval, gv, bv, rv) in enumerate(SWEEPS):
        z = measure(b_oof[i], y, p_oof)
        rows.append(dict(
            cell=cells[k], proto=proto(k),
            param=pname, value=pval, gamma=gv, beta=bv, rr=rv,
            **z,
        ))
    return rows


def main():
    t0 = time.time()
    all_rows = []
    with ProcessPoolExecutor(max_workers=9) as ex:
        for rows in ex.map(eval_cell, list(cells.keys())):
            all_rows.extend(rows)

    per_cell_csv = DIR / 'm3_sensitivity_valid_cv_per_cell.csv'
    with per_cell_csv.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    # Summarize ALL-9 + deltas vs baseline N0
    base_rows = [r for r in all_rows if r['param'] == 'baseline']
    base_mean = {col: float(np.mean([r[col] for r in base_rows])) for col in cols}

    sum_rows = []
    print(f'Completed ALL-9 M3 1D Sensitivity (Valid CV) in {time.time() - t0:.1f}s\n')
    print(f"{'Param':8s} {'Val':>5s} | {'Micro':>7s} {'dMi':>7s} | {'Macro':>7s} {'dMa':>7s} | {'Multi':>7s} {'dMu':>7s} | {'FP':>7s} {'dFP%':>7s}")
    print('-' * 82)
    for pname, pval, gv, bv, rv in SWEEPS:
        rr = [r for r in all_rows if r['param'] == pname and abs(r['value'] - pval) < 1e-9]
        m = {col: float(np.mean([r[col] for r in rr])) for col in cols}
        dmi = m['Micro'] - base_mean['Micro']
        dma = m['Macro'] - base_mean['Macro']
        dmu = m['Multi'] - base_mean['Multi']
        dfp_pct = 100.0 * (m['FalsePairs'] - base_mean['FalsePairs']) / base_mean['FalsePairs']
        sum_rows.append(dict(
            param=pname, value=pval, gamma=gv, beta=bv, rr=rv,
            **{k: round(v, 6) for k, v in m.items()},
            dMicro=round(dmi, 6), dMacro=round(dma, 6), dMulti=round(dmu, 6),
            dFalsePairsPct=round(dfp_pct, 4),
        ))
        print(f"{pname:8s} {pval:5.2f} | {m['Micro']:7.3f} {dmi:+7.3f} | {m['Macro']:7.3f} {dma:+7.3f} | {m['Multi']:7.3f} {dmu:+7.3f} | {m['FalsePairs']:7.1f} {dfp_pct:+6.2f}%")

    sum_csv = DIR / 'm3_sensitivity_valid_cv_summary.csv'
    with sum_csv.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)


if __name__ == '__main__':
    main()
