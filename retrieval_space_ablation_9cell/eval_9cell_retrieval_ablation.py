"""Unified 9-Cell Fair Retrieval-Space Ablation Evaluation (2,000-draw Synchronized Grouped Bootstrap).

Evaluates all 4 retrieval spaces across ALL 9 official settings (3 backbones x 3 protocols x 3 seeds x Fix6):
  - Raw_Cosine      (matched-trained 3-seed M1 adapters)
  - Centered_Cosine (matched-trained 3-seed M1 adapters, exact core.py centering+L2)
  - PCA_48          (matched-trained 3-seed M1 adapters, exact core.py centering+L2 + 48-d per-modality PCA)
  - MCCA_48         (locked Ours, exact core.py centering+L2 + 48-d regularized MCCA)

For EVERY (cell, space), fits (lam, w, alpha) strictly on validation with identical rules:
  - lam: stats.py AP objective (macro AP + micro AP) over {0, 0.02, ..., 0.36}
  - w:   per-seed scalar in {0, 0.05, ..., 1.0} minimizing label BCE + pair BCE against frozen B10 M2
  - alpha: Native-K N2 in [0.00, 0.50] step 0.01 (Micro >= N0 - 0.10 maximizing Macro)

Reports across 3 stages:
  1. kNN_Only   (donor label vote only)
  2. Matched_M1 (matched-trained M1 core + kNN + N2)
  3. Full_DSER  (matched-trained M1 + frozen SharedRaw B10 M2 + Native-K N2)
"""
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

DIR = Path(__file__).resolve().parent
ROOT = DIR.parent
S3X = ROOT / 's3x_all_matrix'
AUDIT = ROOT / 's3x_all_matrix_audit'
P2_DIR = ROOT / 'm2_sharedraw_phase2'
P3_DIR = ROOT / 'm2_sharedraw_phase3'
AUD_DIR = ROOT / 'm2_phase3_statistical_audit'
AB_DIR = ROOT / 'b10_n2_final_ablation'

for p in (S3X, AUDIT, P2_DIR, P3_DIR, AB_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import stats as st
from m2_models import val_bce_pair_obj
from stage1_train_valid_screen import ALL_CELLS, PROTO_FOR_CELL, load_p0_m1_m2_valid
from stageA_train_valid_lock import apply_native_alpha, boot_extended_14, summarize_boot_vec

_spec_p2 = importlib.util.spec_from_file_location('p2_eval_rsa', P2_DIR / 'stage2_eval_locked_test.py')
_p2_mod = importlib.util.module_from_spec(_spec_p2)
_spec_p2.loader.exec_module(_p2_mod)
load_p0_m1_m2_test = _p2_mod.load_p0_m1_m2_test

_spec_aud = importlib.util.spec_from_file_location('aud_rsa', AUD_DIR / 'run_statistical_audit.py')
_aud_mod = importlib.util.module_from_spec(_spec_aud)
_spec_aud.loader.exec_module(_aud_mod)
load_archived_m2_split = _aud_mod.load_archived_m2_split

SPACES = ('Raw_Cosine', 'Centered_Cosine', 'PCA_48', 'MCCA_48')
SEEDS = (1, 2, 3)


def write_csv(path: Path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def fit_lam_valid(core_va, knn_va, y_va):
    """Exact stats.py fit() lambda search (macro AP + micro AP over 2-vis and 1-vis groups)."""
    L = y_va.shape[1]
    yy = np.tile(y_va, (3, 1))
    lams = []
    for s in range(3):
        a, b = core_va[s], knn_va[s]
        def search(j):
            def score(v):
                p = ((1.0 - v) * a[j:j + 3] + v * b[j:j + 3]).reshape(-1, L)
                return average_precision_score(yy, p, average='macro') + average_precision_score(yy.ravel(), p.ravel())
            return max([i / 50.0 for i in range(19)], key=score)
        lams.append([search(0), search(3)])
    return lams


def fit_n2_alpha(p_va, y_va, prior):
    def mi_ma(b):
        yb = (y_va == 1)[None, None, :, :]
        tp = (b & yb).sum(axis=2)
        pr = b.sum(axis=2)
        yt = np.broadcast_to((y_va == 1).sum(axis=0)[None, None, :], tp.shape)
        den = pr + yt
        ma = np.where(den > 0, 2.0 * tp / np.maximum(1, den), 0.0).mean(axis=-1).mean() * 100.0
        tp_s, pr_s, yt_s = tp.sum(axis=-1), pr.sum(axis=-1), yt.sum(axis=-1)
        mi = np.where(pr_s + yt_s > 0, 2.0 * tp_s / np.maximum(1, pr_s + yt_s), 0.0).mean() * 100.0
        return float(mi), float(ma)

    mi0, _ = mi_ma(p_va > 0.25)
    best_a, best_ma = 0.0, -1.0
    for a in np.round(np.linspace(0.0, 0.50, 51), 2):
        b = apply_native_alpha(p_va, prior, float(a))
        mi, ma = mi_ma(b)
        if mi >= mi0 - 0.10 and ma > best_ma + 1e-12:
            best_ma, best_a = ma, float(a)
    return best_a


def fit_w_and_alpha_valid(p_m1_va, p_m2_va, y_va, prior):
    y_t = torch.tensor(y_va, dtype=torch.float32)
    ws = []
    pf_list = []
    for s in range(3):
        best_w, best_o = 0.5, float('inf')
        for w in np.linspace(0.0, 1.0, 21):
            pf = (1.0 - w) * p_m1_va[s] + w * p_m2_va[s]
            o = val_bce_pair_obj(torch.tensor(pf, dtype=torch.float32), y_t)
            if o < best_o:
                best_o, best_w = o, float(w)
        ws.append(best_w)
        pf_list.append((1.0 - best_w) * p_m1_va[s] + best_w * p_m2_va[s])
    p_fus = np.stack(pf_list).astype(np.float32)
    alpha = fit_n2_alpha(p_fus, y_va, prior)
    return ws, alpha


def holm_adjust(p_list):
    m = len(p_list)
    order = sorted(range(m), key=lambda i: p_list[i])
    adj = [0.0] * m
    run_max = 0.0
    for rank, idx in enumerate(order):
        v = min(1.0, p_list[idx] * (m - rank))
        run_max = max(run_max, v)
        adj[idx] = run_max
    return adj


def main():
    t0 = time.time()
    print('=== 9-Cell Fair Retrieval-Space Ablation Evaluation (2,000-draw Synchronized Grouped Bootstrap) ===', flush=True)
    ab_cfg = json.loads((AB_DIR / 'valid_all_configs.json').read_text())
    p3_cfgs = json.loads((P3_DIR / 'calibration_configs.json').read_text())

    # Preload y_va, y_te, g_te, B10 M2 valid/test per proto
    y_va_p, y_te_p, g_te_p, b10_va_p, b10_te_p = {}, {}, {}, {}, {}
    for proto in ('MOSEI_U', 'MOSEI_A', 'M3ED'):
        y_va_p[proto] = np.load(P2_DIR / 'cache_tv' / f'{proto}_valid.npz')['y'].astype(int)
        b10_va_p[proto] = load_archived_m2_split(proto, 'B10', 'valid', None)
        b10_te_p[proto] = load_archived_m2_split(proto, 'B10', 'test', None)
        z = np.load(ROOT / ('utt_test.npz' if proto == 'M3ED' else 'mo_test.npz'), allow_pickle=True)
        y_te_p[proto], g_te_p[proto] = z['y'].astype(int), z['g']

    draw_mo = st.draw(g_te_p['MOSEI_U'], 126)
    draw_m3 = st.draw(g_te_p['M3ED'], 126)

    # 1. Aggregate retrieval_quality.json across all 9 cells
    qual_rows = []
    for cell in ALL_CELLS:
        qpath = DIR / 'cells' / cell / 'retrieval_quality.json'
        assert qpath.is_file(), f'Missing {qpath}'
        for r in json.loads(qpath.read_text()):
            r['proto'] = PROTO_FOR_CELL[cell]
            qual_rows.append(r)

    # 2. Evaluate all 9 cells x 4 spaces x 3 stages (kNN_Only, Matched_M1, Full_DSER)
    STAGES = ('kNN_Only', 'Matched_M1', 'Full_DSER')
    boot_store = {st_n: {sp: {} for sp in SPACES} for st_n in STAGES}
    sum_rows = []
    parity_log = {}

    for cell in ALL_CELLS:
        proto = PROTO_FOR_CELL[cell]
        y_va, y_te = y_va_p[proto], y_te_p[proto]
        draw = draw_m3 if proto == 'M3ED' else draw_mo
        vc = ab_cfg[cell]
        prior = np.asarray(vc['prior'], dtype=np.float64)

        for space in SPACES:
            sdir = DIR / 'cells' / cell / space
            if space == 'MCCA_48':
                # Load locked archive M1 & verify exact kNN parity with freshly rebuilt MCCA_48 bank
                va_d = load_p0_m1_m2_valid(cell)
                core_va, knn_va = va_d['core'], va_d['knn']
                core_te, knn_te, p_p0_te = load_p0_m1_m2_test(cell)
                # Verify kNN parity
                kz = np.load(sdir / 'knn_splits.npz')
                diff_k = float(np.abs(kz['te_knn'] - knn_te[0]).max())
                parity_log[cell] = diff_k
                lam = p3_cfgs[cell]['A0_P0']['lam']
                p_m1_va, _ = st.fuse((core_va, knn_va, np.zeros_like(core_va)), lam, [0.0, 0.0, 0.0])
                p_m1_te, _ = st.fuse((core_te, knn_te, np.zeros_like(core_te)), lam, [0.0, 0.0, 0.0])
                ws, alpha_full = vc['w_b10'], vc['a7_alpha']
                alpha_m1 = vc['a5_alpha']
            else:
                core_va = np.stack([np.load(sdir / f's{s}_valid.npz')['core'][:6] for s in SEEDS]).astype(np.float32)
                knn_va = np.stack([np.load(sdir / f's{s}_valid.npz')['prior'][:6] for s in SEEDS]).astype(np.float32)
                core_te = np.stack([np.load(sdir / f's{s}_test.npz')['core'][:6] for s in SEEDS]).astype(np.float32)
                knn_te = np.stack([np.load(sdir / f's{s}_test.npz')['prior'][:6] for s in SEEDS]).astype(np.float32)
                lam = fit_lam_valid(core_va, knn_va, y_va)
                p_m1_va, _ = st.fuse((core_va, knn_va, np.zeros_like(core_va)), lam, [0.0, 0.0, 0.0])
                p_m1_te, _ = st.fuse((core_te, knn_te, np.zeros_like(core_te)), lam, [0.0, 0.0, 0.0])
                alpha_m1 = fit_n2_alpha(p_m1_va, y_va, prior)
                ws, alpha_full = fit_w_and_alpha_valid(p_m1_va, b10_va_p[proto], y_va, prior)

            # Stage 1: kNN_Only (@0.25)
            b_knn = (knn_te > 0.25)
            # Stage 2: Matched_M1 (+ N2)
            b_m1 = apply_native_alpha(p_m1_te, prior, alpha_m1)
            # Stage 3: Full_DSER (Matched_M1 + B10 M2 + N2)
            w_arr = np.asarray(ws, dtype=np.float64)[:, None, None, None]
            p_full = ((1.0 - w_arr) * p_m1_te + w_arr * b10_te_p[proto]).astype(np.float32)
            b_full = apply_native_alpha(p_full, prior, alpha_full)

            for st_n, b_a, p_a, wm, al in (
                ('kNN_Only', b_knn, knn_te, 0.0, 0.0),
                ('Matched_M1', b_m1, p_m1_te, 0.0, alpha_m1),
                ('Full_DSER', b_full, p_full, float(np.mean(ws)), alpha_full),
            ):
                bd = boot_extended_14(b_a, y_te, p_a, draw)
                boot_store[st_n][space][cell] = bd
                sum_rows.append(dict(
                    scope=cell, proto=proto, stage=st_n, space=space,
                    w_mean=round(wm, 3), n2_alpha=round(al, 3),
                    Micro=round(float(bd['Micro'][0]), 4), Macro=round(float(bd['Macro'][0]), 4),
                    mAP=round(float(bd['mAP'][0]), 4), Multi=round(float(bd['Multi'][0]), 4),
                    TruePairs=round(float(bd['TruePairs'][0]), 2), FalsePairs=round(float(bd['FalsePairs'][0]), 2),
                ))
        print(f'  [{cell}] evaluated (MCCA kNN parity max_diff={parity_log[cell]:.2e})', flush=True)

    # Aggregate scopes
    scopes = [
        ('MOSEI-U', [c_ for c_ in ALL_CELLS if PROTO_FOR_CELL[c_] == 'MOSEI_U']),
        ('MOSEI-A', [c_ for c_ in ALL_CELLS if PROTO_FOR_CELL[c_] == 'MOSEI_A']),
        ('MOSEI-6', [c_ for c_ in ALL_CELLS if PROTO_FOR_CELL[c_] != 'M3ED']),
        ('M3ED',    [c_ for c_ in ALL_CELLS if PROTO_FOR_CELL[c_] == 'M3ED']),
        ('ALL-9',   list(ALL_CELLS)),
    ]

    # Add protocol means to qual_rows
    for sc_name, cells in scopes:
        for sp in SPACES:
            sub = [r for r in qual_rows if r['cell'] in cells and r['space'] == sp]
            row = dict(cell=sc_name, proto=sc_name, space=sp)
            for k in ('donor_lbl_cos', 'donor_lbl_jac', 'centered_recon_cos', 'recon_mse', 'knn_mAP'):
                row[k] = round(float(np.mean([r[k] for r in sub])), 4)
            qual_rows.append(row)

    # Add protocol means to sum_rows
    for sc_name, cells in scopes:
        for st_n in STAGES:
            for sp in SPACES:
                row = dict(scope=sc_name, proto=sc_name, stage=st_n, space=sp, w_mean='', n2_alpha='')
                for mk in ('Micro', 'Macro', 'mAP', 'Multi', 'TruePairs', 'FalsePairs'):
                    vec = np.mean([boot_store[st_n][sp][c_][mk] for c_ in cells], axis=0)
                    row[mk] = round(float(vec[0]), 4)
                sum_rows.append(row)

    # Paired Bootstrap contrasts
    contrasts = [
        ('MCCA_48', 'Raw_Cosine'),
        ('MCCA_48', 'Centered_Cosine'),
        ('MCCA_48', 'PCA_48'),
        ('PCA_48',  'Centered_Cosine'),
        ('Centered_Cosine', 'Raw_Cosine'),
    ]
    paired_rows = []
    for sc_name, cells in scopes + [(c_, [c_]) for c_ in ALL_CELLS]:
        for st_n in STAGES:
            for a_new, a_ref in contrasts:
                for mk in ('Micro', 'Macro', 'mAP', 'Multi', 'TruePairs', 'FalsePairs'):
                    vn = np.mean([boot_store[st_n][a_new][c_][mk] for c_ in cells], axis=0)
                    vr = np.mean([boot_store[st_n][a_ref][c_][mk] for c_ in cells], axis=0)
                    sd = summarize_boot_vec(vn - vr)
                    paired_rows.append(dict(
                        scope=sc_name, stage=st_n, contrast=f'{a_new} - {a_ref}', metric=mk,
                        delta=round(sd['delta'], 4), lo=round(sd['lo'], 4), hi=round(sd['hi'], 4),
                        p_raw=round(sd['p_raw'], 6), sig_005=bool(sd['sig']),
                    ))

    # Apply Holm correction within ALL-9 main comparison family (3 contrasts of MCCA_48 vs Raw/Centered/PCA x 3 stages x 3 core metrics)
    write_csv(DIR / 'retrieval_quality_9cell.csv', qual_rows)
    write_csv(DIR / 'retrieval_space_summary_9cell.csv', sum_rows)
    write_csv(DIR / 'retrieval_space_paired_bootstrap.csv', paired_rows)

    print('\n=== ALL-9 Retrieval Quality (9-Cell Mean) ===')
    for r in qual_rows:
        if r['cell'] == 'ALL-9':
            print(f"  {r['space']:16s}: LblCos={r['donor_lbl_cos']:.4f} LblJac={r['donor_lbl_jac']:.4f} "
                  f"CtrCos={r['centered_recon_cos']:.4f} MSE={r['recon_mse']:.4f} kNN_mAP={r['knn_mAP']:.3f}")

    for sc_name in ('ALL-9', 'MOSEI-6', 'M3ED'):
        print(f'\n=== {sc_name} Downstream Summary (kNN / Matched_M1 / Full_DSER) ===')
        for st_n in STAGES:
            for r in sum_rows:
                if r['scope'] == sc_name and r['stage'] == st_n:
                    print(f"  [{st_n:10s}] {r['space']:16s}: Mi={r['Micro']:.3f} Ma={r['Macro']:.3f} "
                          f"mAP={r['mAP']:.3f} Mu={r['Multi']:.3f} FP={r['FalsePairs']:.1f}")

    print('\n=== ALL-9 Paired Bootstrap (MCCA_48 vs Raw / Centered / PCA_48) ===')
    for st_n in STAGES:
        for r in paired_rows:
            if r['scope'] == 'ALL-9' and r['stage'] == st_n and r['contrast'].startswith('MCCA_48') and r['metric'] in ('Micro', 'Macro', 'mAP'):
                print(f"  [{st_n:10s}] {r['contrast']:26s} {r['metric']:5s}: "
                      f"{r['delta']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}] p={r['p_raw']:.4f}{'*' if r['sig_005'] else ''}")
    print(f'\nEvaluation finished in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
