"""Stage A: Strict Validation-Only Parameter Fit & Pre-Test SHA256 Lock
for DSER Final Candidate: OrigM1 + SharedRaw M2 (Scheme B: 0.05 MultiRank / 0.025 PairCount) + C4_g03_b10_rr20.

ZERO test-set access in this script.
"""
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np

DIR = Path(__file__).resolve().parent
ROOT = DIR.parent

sys.path.insert(0, str(ROOT / 'dser_loss_search_20261230'))
sys.path.insert(0, str(ROOT / 'dser_loss_search_20261230/positive_m2'))
sys.path.insert(0, str(ROOT / 'm3_c4_final_confirmation'))

from eval_m2 import *
from refit import alpha_fit
from stageA_cv_and_lock import fit_lam_exact_stats

ARM_CODE = 'r050p025'
BATCH = '123'
C4_PARAMS = dict(gamma=0.3, beta=0.1, rr=0.20, threshold=0.25)
L025 = float(st.logit(np.array(C4_PARAMS['threshold'], dtype=np.float64)))

CELL_KEYS = list(cells.keys())  # ['uc','ul','ut','ac','al','at','mc','ml','mt']


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def apply_c4_g03_rr20(p, prior, mu_ml, gamma=0.3, beta=0.1, rr=0.20):
    l_pi = np.asarray(prior, dtype=np.float64)[None, None, None, :]
    l_mu = st.logit(np.clip(np.asarray(mu_ml, dtype=np.float64), 1e-6, 1.0 - 1e-6))[None, :, None, :]
    s = st.logit(p) + float(gamma) * (l_pi - l_mu) + float(beta) * (1.0 - p.sum(-1, keepdims=True))
    k = (s > L025).sum(-1)
    return st.rank(s - float(rr) * l_pi, k)


def write_csv_local(path: Path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    t0 = time.time()
    DIR.mkdir(parents=True, exist_ok=True)

    protocol = {
        'experiment_name': 'DSER_Final_SchemeB_C4g03rr20',
        'status': 'retrospective_exploratory_confirmation_on_official_9cell',
        'm1': 'Archived OrigM1 (CCA-48 Top-16 + Linear Recon + kNN Vote, 3 seeds)',
        'm2': 'SharedRaw M2 Scheme B (BCE + 0.05 MultiRank + 0.025 PairCount, 3 seeds 1-3)',
        'm3': 'C4_g03_b10_rr20 (gamma=0.3, beta=0.1, rr=0.20, threshold=0.25)',
        'c4_params': C4_PARAMS,
        'seeds': [1, 2, 3],
        'missing_conditions': ['TA', 'TV', 'AV', 'T', 'A', 'V'],
        'cells': [cells[k] for k in CELL_KEYS],
        'bootstrap_resamples': 20000,
        'bootstrap_seed': 126,
        'pre_registered_families': {
            'F1_module_ablation_15': 'M1 (A7-A6), M2 (A7-A5), M3 (A7-A3) x {Micro, Macro, Multi, TruePairs, FalsePairs} (15 tests)',
            'F2_main_comparisons_15': '{A7-A0, A7-P0D2, A7-B10N2} x {Micro, Macro, Multi, TruePairs, FalsePairs} (15 tests)',
        },
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    (DIR / 'PROTOCOL.json').write_text(json.dumps(protocol, indent=2, ensure_ascii=False))

    valid_configs = {}
    valid_rows = []

    for k in CELL_KEYS:
        cell_name = cells[k]
        pt = proto(k)
        y, g, x = raw(k)
        prior = x['prior']
        u, v = m1pred(k, 'archive', 3)
        c0 = fa.load_c0_split(cell_name, 'valid', y)
        h = np.stack([
            np.load(folder(BATCH, pt, ARM_CODE) / f'{ARM_CODE}_s{s}_valid.npz')['p']
            for s in BATCH
        ])
        assert u.shape == v.shape == c0.shape == h.shape

        # Fit lambda strictly on validation set (should match archived x['lam'])
        lam = fit_lam_exact_stats(u, v, y)
        lam_diff = float(np.max(np.abs(np.asarray(lam) - np.asarray(x['lam']))))
        pb = st.fuse((u, v, h), lam, [0] * 3)[0]

        # Fit w for C0+M2 (A2/A6) and M1+M2 (A3/A7) strictly on validation set
        w_c0_m2 = fa.fit_w_on_valid(c0, h, y)
        w_m1_m2 = fa.fit_w_on_valid(pb, h, y)

        p_a0 = c0
        p_a1 = pb
        wt2 = np.asarray(w_c0_m2, dtype='f')[:, None, None, None]
        p_a2 = (1.0 - wt2) * c0 + wt2 * h
        wt3 = np.asarray(w_m1_m2, dtype='f')[:, None, None, None]
        p_a3 = (1.0 - wt3) * pb + wt3 * h

        # Compute validation mu_ml (6, L) per upstream arm for M3 (C4_g03_b10_rr20)
        mu_a0 = p_a0.mean(axis=(0, 2))
        mu_a1 = p_a1.mean(axis=(0, 2))
        mu_a2 = p_a2.mean(axis=(0, 2))
        mu_a3 = p_a3.mean(axis=(0, 2))

        # Also fit N2 alpha on validation for reference arm SchemeB+N2
        alpha_n2 = float(alpha_fit(p_a3, y, prior))

        valid_configs[cell_name] = {
            'short_key': k,
            'proto': pt,
            'prior': np.asarray(prior, dtype=np.float64).tolist(),
            'lam': np.asarray(lam, dtype=np.float64).tolist(),
            'lam_max_diff_vs_archive': lam_diff,
            'w_c0_m2': [float(z) for z in w_c0_m2],
            'w_m1_m2': [float(z) for z in w_m1_m2],
            'mu_a0': mu_a0.tolist(),
            'mu_a1': mu_a1.tolist(),
            'mu_a2': mu_a2.tolist(),
            'mu_a3': mu_a3.tolist(),
            'alpha_n2_ref': alpha_n2,
        }

        arms_valid = [
            ('A0_C0', p_a0, p_a0 > 0.25),
            ('A1_M1', p_a1, p_a1 > 0.25),
            ('A2_M2', p_a2, p_a2 > 0.25),
            ('A3_M1_M2', p_a3, p_a3 > 0.25),
            ('A4_M3', p_a0, apply_c4_g03_rr20(p_a0, prior, mu_a0)),
            ('A5_M1_M3', p_a1, apply_c4_g03_rr20(p_a1, prior, mu_a1)),
            ('A6_M2_M3', p_a2, apply_c4_g03_rr20(p_a2, prior, mu_a2)),
            ('A7_Full', p_a3, apply_c4_g03_rr20(p_a3, prior, mu_a3)),
            ('Ref_SchemeB_N2', p_a3, native(p_a3, prior, alpha_n2)),
        ]
        for arm_name, p_arr, b_arr in arms_valid:
            z = measure(b_arr, y, p_arr)
            valid_rows.append(dict(cell=cell_name, proto=pt, arm=arm_name, **z))
        print(f'  [Valid Fit] {cell_name:26s} lam_diff={lam_diff:.2e} w_m1_m2={[round(v, 3) for v in w_m1_m2]} alpha_n2={alpha_n2:.2f}', flush=True)

    (DIR / 'valid_configs.json').write_text(json.dumps(valid_configs, indent=2))
    write_csv_local(DIR / 'valid_refit_per_cell.csv', valid_rows)

    # Summarize validation refit
    sum_rows = []
    arm_order = [a for a, _, _ in arms_valid]
    for grp in ['ALL_9', 'MOSEI_6', 'MOSEI_U', 'MOSEI_A', 'M3ED']:
        for arm_name in arm_order:
            rr = [r for r in valid_rows if r['arm'] == arm_name and (
                grp == 'ALL_9' or
                (grp == 'MOSEI_6' and r['proto'] in ('MOSEI_U', 'MOSEI_A')) or
                r['proto'] == grp
            )]
            row = dict(group=grp, arm=arm_name, n_cells=len(rr))
            for col in cols:
                row[col] = round(float(np.mean([r[col] for r in rr])), 6)
            sum_rows.append(row)
    write_csv_local(DIR / 'valid_refit_summary.csv', sum_rows)

    # Build strict pre-test SHA256 LOCK.json
    lock_files = {}
    for rel in ['PROTOCOL.json', 'valid_configs.json', 'valid_refit_per_cell.csv', 'valid_refit_summary.csv',
                'stageA_valid_fit_and_lock.py', 'stageB_locked_test.py']:
        fp = DIR / rel
        assert fp.is_file(), f'Missing file to lock: {fp}'
        lock_files[rel] = sha256_file(fp)

    # Lock all 9 Scheme B .pt weights + valid npzs + core local dependencies
    for pt in ('MOSEI_U', 'MOSEI_A', 'M3ED'):
        wdir = folder(BATCH, pt, ARM_CODE)
        for s in BATCH:
            for fname in (f'{ARM_CODE}_s{s}.pt', f'{ARM_CODE}_s{s}_valid.npz'):
                fp = wdir / fname
                assert fp.is_file(), f'Missing weight/cache: {fp}'
                lock_files['dep::' + str(fp.relative_to(ROOT))] = sha256_file(fp)

    for dep in [
        's3x_all_matrix/core.py',
        's3x_all_matrix_audit/stats.py',
        'm2_sharedraw_phase2/stage2_eval_locked_test.py',
        'b10_n2_final_ablation/stageA_train_valid_lock.py',
        'm3_c4_final_confirmation/stageA_cv_and_lock.py',
    ]:
        fp = ROOT / dep
        assert fp.is_file(), f'Missing dep: {fp}'
        lock_files['dep::' + dep] = sha256_file(fp)

    lock_obj = {
        'locked_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'n_files': len(lock_files),
        'files': lock_files,
    }
    (DIR / 'LOCK.json').write_text(json.dumps(lock_obj, indent=2))
    print(f'\n[STAGE A COMPLETE] Locked {len(lock_files)} files in {time.time() - t0:.1f}s -> {DIR / "LOCK.json"}', flush=True)


if __name__ == '__main__':
    main()
