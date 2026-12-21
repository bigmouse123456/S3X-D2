"""Equal-FP and Equal-FalsePair Budget Fair Comparison across all 9 Unified Main Cells.

Zero retraining. Strictly validation-only threshold selection -> LOCK.json -> single-pass test evaluation
with 2,000-resample video/drama-grouped paired Bootstrap (seed=126).

For each of the 9 unified main cells (CARAT, LDDU, TAILOR x MOSEI Unaligned 768-d, MOSEI Aligned 768-d,
Utterance-level M3ED Strict Causal 7-cls; with Unaligned CARAT using unified B_standard):
  1. Compares S3-X + M3 fused probability (no extra training, no prior reranking) against:
       (a) C0 @ 0.25 (native U2 backbone)
       (b) C0 + M3 + Q0C (strong same-context, same-calibration baseline)
  2. On VALIDATION set only (per seed s in {1,2,3}, per condition c in FIX6):
       - EqFP:    largest threshold tau where val_FP(p_full > tau) <= val_FP(baseline) (Wait: smallest tau = most positives without exceeding budget!)
       - EqFPair: smallest threshold tau where val_FalsePairs(p_full > tau) <= val_FalsePairs(baseline)
  3. Writes val_thresholds.json and LOCK.json BEFORE loading test predictions.
  4. Evaluates on TEST with 2,000-resample paired Bootstrap (seed=126).
"""
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'equal_fp_budget_eval'
OUT.mkdir(parents=True, exist_ok=True)

sys.path[:0] = [
    str(ROOT / 's3x_all_matrix_audit/nine'),
    str(ROOT / 's3x_all_matrix_audit'),
]
import verify as vf
import stats as st


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def count_fp(pred: np.ndarray, y: np.ndarray) -> int:
    return int(((pred == 1) & (y == 0)).sum())


def count_false_pairs(pred: np.ndarray, y: np.ndarray) -> int:
    k_pred = pred.sum(axis=1)
    k_tp = (pred & (y == 1)).sum(axis=1)
    total_pairs = (k_pred * (k_pred - 1)) // 2
    true_pairs = (k_tp * (k_tp - 1)) // 2
    return int((total_pairs - true_pairs).sum())


def find_budget_threshold(probs: np.ndarray, y: np.ndarray, target_budget: int, mode: str) -> float:
    """Find smallest threshold tau in sorted unique probs such that metric(probs > tau, y) <= target_budget.

    Since FP and FalsePairs are monotonically non-increasing as tau increases, binary search over
    unique probability values finds the exact tightest threshold not exceeding target_budget.
    """
    vals = np.unique(probs)
    # Candidate thresholds: [-1.0, v_0, v_1, ..., v_{M-1}, 1.1]
    # Note: probs > 1.1 gives all-0 (budget=0 <= target_budget).
    lo, hi = 0, len(vals)  # index into vals; len(vals) means tau = 1.0 + 1e-6
    fn = count_fp if mode == 'fp' else count_false_pairs
    # Check if even tau = -1.0 (all 1s) is <= budget
    if fn(np.ones_like(y, dtype=np.int32), y) <= target_budget:
        return -1.0
    while lo < hi:
        mid = (lo + hi) // 2
        tau = float(vals[mid])
        val = fn((probs > tau).astype(np.int32), y)
        if val <= target_budget:
            hi = mid
        else:
            lo = mid + 1
    return float(vals[lo]) if lo < len(vals) else 1.0 + 1e-6


def load_cell_bundles(i: int, k: str, sp: str, y_ref: np.ndarray):
    """Return (s3_bundle, c0_bundle) for cell k on split sp ('valid' or 'test')."""
    ds = 'utt' if i >= 6 else 'mo'
    # S3-X bundle: for Unaligned CARAT (first), use unified B_standard!
    if k == vf.first:
        bdir = ROOT / 's3x_all_matrix_audit/nine/supplement/B_standard'
        a = np.stack([np.load(bdir / f's{s}_{sp}.npz')['core'] for s in (1, 2, 3)])
        b = np.stack([np.load(bdir / f's{s}_{sp}.npz')['prior'] for s in (1, 2, 3)])
        h = vf.dat(k, sp)[2]
        s3_bundle = (a, b, h)
    else:
        s3_bundle = vf.dat(k, sp)

    # C0 bundle (identical to fair.py)
    if k.endswith('tailor'):
        p = np.load((vf.A if k == vf.ak else vf.T / ds) / f'U2_{sp}.npz')['p'][:6][None]
    elif i < 6:
        split, bb = k[9:].split('_')
        z = np.load(vf.M / split / 'probs' / ('carat_c0_u2.npz' if bb == 'carat' else 'lddu_u2_rm.npz'))
        p = np.stack([z[sp + '_' + c] for c in vf.conds])[None]
        assert np.array_equal(z[sp + '_labels'], y_ref)
    else:
        p = np.load(vf.O / (k + '_c0_valid.npy')) if sp == 'valid' else np.load(vf.U / (k + '_data.npz'))['c0']
    c0_bundle = (np.repeat(p, 3, axis=0), np.zeros_like(p).repeat(3, axis=0), s3_bundle[2])
    return s3_bundle, c0_bundle


def main():
    t0 = time.time()
    fair_cfgs = json.loads((vf.O / 'fair_configs.json').read_text())
    val_thresholds = {}
    s3_cfgs = {}

    print('=== Phase 1: Validation-only Budget Threshold Matching (9 Unified Cells) ===', flush=True)
    for i, k in enumerate(vf.keys):
        ds = 'utt' if i >= 6 else 'mo'
        y_tr = np.load(vf.R / f'{ds}_train.npz')['y'].astype(int)
        y_va = np.load(vf.R / f'{ds}_valid.npz')['y'].astype(int)

        s3_va, c0_va = load_cell_bundles(i, k, 'valid', y_va)
        if k == vf.first:
            cfg_s3 = st.fit(s3_va, y_va, y_tr, True)
        else:
            cfg_s3 = vf.read(vf.O / (k + '.json'))['refit']
        s3_cfgs[k] = cfg_s3

        # Fused probabilities on valid: shape (3, 6, N_va, L)
        p_full_va = st.decode(s3_va, cfg_s3)['Q0B'][1]
        # Baseline 1: C0 @ 0.25
        b_c0_va = (c0_va[0] > 0.25).astype(np.int32)
        # Baseline 2: C0 + M3 + Q0C
        b_c0m3_va = st.decode(c0_va, fair_cfgs[k]['C0+M3+M4'])['Q0C'][0].astype(np.int32)

        cell_th = {}
        for ref_name, b_ref in (('C0', b_c0_va), ('C0+M3+Q0C', b_c0m3_va)):
            cell_th[ref_name] = {'fp': [], 'fpair': []}
            for s in range(3):
                fp_s, fpair_s = [], []
                for c_idx in range(6):
                    fp_tgt = count_fp(b_ref[s, c_idx], y_va)
                    fpair_tgt = count_false_pairs(b_ref[s, c_idx], y_va)
                    fp_s.append(find_budget_threshold(p_full_va[s, c_idx], y_va, fp_tgt, 'fp'))
                    fpair_s.append(find_budget_threshold(p_full_va[s, c_idx], y_va, fpair_tgt, 'fpair'))
                cell_th[ref_name]['fp'].append(fp_s)
                cell_th[ref_name]['fpair'].append(fpair_s)
        val_thresholds[k] = cell_th
        print(f'  [{k}] val thresholds matched for C0 & C0+M3+Q0C', flush=True)

    # Save locked validation thresholds & LOCK.json BEFORE touching test!
    (OUT / 'val_thresholds.json').write_text(json.dumps(dict(thresholds=val_thresholds, s3_cfgs=s3_cfgs), indent=2))
    lock = dict(
        timestamp=time.strftime('%Y-%m-%d %H:%M:%S'),
        files={
            'run_equal_fp.py': sha256(OUT / 'run_equal_fp.py'),
            'val_thresholds.json': sha256(OUT / 'val_thresholds.json'),
            'fair_configs.json': sha256(vf.O / 'fair_configs.json'),
        },
    )
    (OUT / 'LOCK.json').write_text(json.dumps(lock, indent=2))
    print(f'=== LOCK.json written before test evaluation ({time.time()-t0:.1f}s) ===', flush=True)

    print('=== Phase 2: Single-Pass Test Evaluation + 2,000-Resample Paired Bootstrap ===', flush=True)
    rows_fp, rows_fpair = [], []
    summary = {}
    for i, k in enumerate(vf.keys):
        ds = 'utt' if i >= 6 else 'mo'
        y_te = np.load(vf.R / f'{ds}_test.npz')['y'].astype(int)
        g_raw = np.load(vf.R / f'{ds}_test.npz')['g']
        grp = st.draw(g_raw, k == vf.first)

        s3_te, c0_te = load_cell_bundles(i, k, 'test', y_te)
        p_full_te = st.decode(s3_te, s3_cfgs[k])['Q0B'][1]
        b_c0_te = (c0_te[0] > 0.25)
        b_c0m3_te = st.decode(c0_te, fair_cfgs[k]['C0+M3+M4'])['Q0C'][0]

        m_c0 = st.boot(b_c0_te, c0_te[0], y_te, grp)
        m_c0m3 = st.boot(b_c0m3_te, st.decode(c0_te, fair_cfgs[k]['C0+M3+M4'])['Q0C'][1], y_te, grp)

        summary[k] = {}
        for ref_name, m_ref in (('C0', m_c0), ('C0+M3+Q0C', m_c0m3)):
            summary[k][ref_name] = {}
            for mode, out_list in (('fp', rows_fp), ('fpair', rows_fpair)):
                taus = np.array(val_thresholds[k][ref_name][mode])[:, :, None, None]  # (3, 6, 1, 1)
                b_eq = (p_full_te > taus)
                m_eq = st.boot(b_eq, p_full_te, y_te, grp)
                ci = st.delta(m_eq, m_ref)
                rec = dict(cell=k, ref=ref_name, budget=mode)
                for met in ('Micro', 'Macro', 'Multi', 'FP', 'FalsePairs', 'TruePairs', 'CoRec'):
                    rec[f'ref_{met}'] = float(m_ref[met][0])
                    rec[f'eq_{met}'] = float(m_eq[met][0])
                    rec[f'd_{met}'] = float(ci[met]['delta'])
                    rec[f'lo_{met}'] = float(ci[met]['lo'])
                    rec[f'hi_{met}'] = float(ci[met]['hi'])
                    rec[f'sig_{met}'] = bool(ci[met]['sig'])
                out_list.append(rec)
                summary[k][ref_name][mode] = rec

        r_fp = summary[k]['C0']['fp']
        r_fpair = summary[k]['C0']['fpair']
        print(
            f'  [{k:24s}] vs C0 | '
            f'EqFP: dMi={r_fp["d_Micro"]:+.3f}{"*" if r_fp["sig_Micro"] else " "} '
            f'dMa={r_fp["d_Macro"]:+.3f}{"*" if r_fp["sig_Macro"] else " "} '
            f'dTP={r_fp["d_TruePairs"]:+.1f}{"*" if r_fp["sig_TruePairs"] else " "} '
            f'dFP={r_fp["d_FP"]:+.1f} | '
            f'EqFPair: dMi={r_fpair["d_Micro"]:+.3f}{"*" if r_fpair["sig_Micro"] else " "} '
            f'dMa={r_fpair["d_Macro"]:+.3f}{"*" if r_fpair["sig_Macro"] else " "} '
            f'dTP={r_fpair["d_TruePairs"]:+.1f}{"*" if r_fpair["sig_TruePairs"] else " "} '
            f'dFPair={r_fpair["d_FalsePairs"]:+.1f}',
            flush=True,
        )

    for fname, rows in (('equal_fp_results.csv', rows_fp), ('equal_fpair_results.csv', rows_fpair)):
        with (OUT / fname).open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f'=== ALL DONE ({time.time()-t0:.1f}s) ===', flush=True)


if __name__ == '__main__':
    main()
