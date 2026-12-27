"""Exp 1b (ICML v6 Decisive Follow-up): Coupled Baselines + Identical Probability Fusion & Complementarity Diagnostics.

Uses the EXACT 54 cached trained coupled predictions in exp1_models/ (ZERO retraining):
  3 representative settings: mosei768_unaligned_carat, mosei768_aligned_tailor, m3ed_tailor
  3 seeds x 6 Fix6 conditions.

1. Core Experiment (Coupled + ProbFusion):
   - Applies the EXACT same validation probability fusion (w in {0, 0.05, ..., 1.0} minimizing
     label BCE + pair BCE) with the frozen retrieval branch a_i:
       p_ens = (1 - w) * a_i + w * p_coupled
   - Applies the EXACT same Native-K N2 prior reranking calibration (alpha in [0, 0.50] step 0.01,
     Micro >= N0 - 0.10 maximizing Macro).
   - Evaluates with 2,000-draw video/drama-grouped paired Bootstrap (seed=126).

2. Zero-Cost Complementarity / Co-adaptation Diagnostics:
   - Computes Pearson r (prob & logit), binary prediction disagreement (@0.25),
     error-overlap Jaccard, and FP-overlap Jaccard between frozen M1 (a_i) and:
     DSER decoupled M2 (h_i) vs Early_Fusion / Serial_Recovery / Joint_Attention.

3. Bonus Homogeneous 2-Seed Ensemble:
   - Ensembles two independent seeds of Early_Fusion ((s1,s2), (s2,s3), (s3,s1)) with the exact
     same validation w-search + N2 calibration to test homogeneous ensembling vs dual-source decoupling.
"""
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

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
from stage1_train_valid_screen import PROTO_FOR_CELL, load_p0_m1_m2_valid
from stageA_train_valid_lock import apply_native_alpha, boot_extended_14, summarize_boot_vec

_spec_p2 = importlib.util.spec_from_file_location('p2_eval_e1b', P2_DIR / 'stage2_eval_locked_test.py')
_p2_mod = importlib.util.module_from_spec(_spec_p2)
_spec_p2.loader.exec_module(_p2_mod)
load_p0_m1_m2_test = _p2_mod.load_p0_m1_m2_test

_spec_aud = importlib.util.spec_from_file_location('aud_e1b', AUD_DIR / 'run_statistical_audit.py')
_aud_mod = importlib.util.module_from_spec(_spec_aud)
_spec_aud.loader.exec_module(_aud_mod)
load_archived_m2_split = _aud_mod.load_archived_m2_split

CELLS_3 = ('mosei768_unaligned_carat', 'mosei768_aligned_tailor', 'm3ed_tailor')
COUPLED = ('Early_Fusion', 'Serial_Recovery', 'Joint_Attention')
SEEDS = (1, 2, 3)


def write_csv(path: Path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def fit_w_and_n2_valid(p_a_va, p_b_va, y_va, prior):
    """Exact same validation fusion (per-seed w in {0,0.05,...,1}) + N2 alpha search as DSER."""
    y_t = torch.tensor(y_va, dtype=torch.float32)
    ws = []
    pf_list = []
    for s in range(3):
        best_w, best_o = 0.5, float('inf')
        for w in np.linspace(0.0, 1.0, 21):
            pf = (1.0 - w) * p_a_va[s] + w * p_b_va[s]
            o = val_bce_pair_obj(torch.tensor(pf, dtype=torch.float32), y_t)
            if o < best_o:
                best_o, best_w = o, float(w)
        ws.append(best_w)
        pf_list.append((1.0 - best_w) * p_a_va[s] + best_w * p_b_va[s])
    p_fus = np.stack(pf_list).astype(np.float32)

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

    mi0, _ = mi_ma(p_fus > 0.25)
    best_a, best_ma = 0.0, -1.0
    for a in np.round(np.linspace(0.0, 0.50, 51), 2):
        b = apply_native_alpha(p_fus, prior, float(a))
        mi, ma = mi_ma(b)
        if mi >= mi0 - 0.10 and ma > best_ma + 1e-12:
            best_ma, best_a = ma, float(a)
    return ws, best_a


def branch_diagnostics(p_a, p_b, y_te):
    """Compute correlation, disagreement, error-overlap Jaccard, and FP-overlap Jaccard on [3, 6, N, L]."""
    yb = (y_te == 1)[None, None, :, :]
    pa = np.clip(p_a.astype(np.float64), 1e-6, 1.0 - 1e-6)
    pb = np.clip(p_b.astype(np.float64), 1e-6, 1.0 - 1e-6)
    za = np.log(pa / (1.0 - pa))
    zb = np.log(pb / (1.0 - pb))

    pr_list, lr_list, dis_list, err_j_list, fp_j_list = [], [], [], [], []
    for s in range(3):
        for ci in range(6):
            a_f, b_f = pa[s, ci].ravel(), pb[s, ci].ravel()
            pr_list.append(float(np.corrcoef(a_f, b_f)[0, 1]))
            lr_list.append(float(np.corrcoef(za[s, ci].ravel(), zb[s, ci].ravel())[0, 1]))
            ba = (pa[s, ci] > 0.25)
            bb = (pb[s, ci] > 0.25)
            yy = yb[0, 0]
            dis_list.append(float((ba != bb).mean() * 100.0))
            ea = (ba != yy)
            eb = (bb != yy)
            err_j_list.append(float((ea & eb).sum() / max(1, (ea | eb).sum()) * 100.0))
            fpa = (ba & (~yy))
            fpb = (bb & (~yy))
            fp_j_list.append(float((fpa & fpb).sum() / max(1, (fpa | fpb).sum()) * 100.0))
    return dict(
        pearson_r=round(float(np.mean(pr_list)), 4),
        logit_pearson_r=round(float(np.mean(lr_list)), 4),
        pred_disagreement_pct=round(float(np.mean(dis_list)), 3),
        error_overlap_jaccard_pct=round(float(np.mean(err_j_list)), 3),
        fp_overlap_jaccard_pct=round(float(np.mean(fp_j_list)), 3),
    )


def main():
    t0 = time.time()
    print('=== Exp 1b: Coupled + Identical ProbFusion, Complementarity Diagnostics, and 2-Seed Homogeneous Ensemble ===', flush=True)
    ab_cfg = json.loads((AB_DIR / 'valid_all_configs.json').read_text())
    p3_cfgs = json.loads((P3_DIR / 'calibration_configs.json').read_text())
    cache_dir = DIR / 'exp1_models'

    # Load y_va, y_te, g_te and B10 M2 test preds per proto
    y_va_by_p, y_te_by_p, g_te_by_p, b10_te_by_p = {}, {}, {}, {}
    for p in ('MOSEI_U', 'MOSEI_A', 'M3ED'):
        y_va_by_p[p] = np.load(P2_DIR / 'cache_tv' / f'{p}_valid.npz')['y'].astype(int)
        b10_te_by_p[p] = load_archived_m2_split(p, 'B10', 'test', None)
        if p == 'M3ED':
            z = np.load(ROOT / 'utt_test.npz', allow_pickle=True)
        else:
            z = np.load(ROOT / 'mo_test.npz', allow_pickle=True)
        y_te_by_p[p] = z['y'].astype(int)
        g_te_by_p[p] = z['g']

    PARAM_MAP = {
        ('MOSEI_U', 'DSER_Ours'): 182098, ('MOSEI_A', 'DSER_Ours'): 182098, ('M3ED', 'DSER_Ours'): 343317,
        ('MOSEI_U', 'Early_Fusion'): 679686, ('MOSEI_A', 'Early_Fusion'): 679686, ('M3ED', 'Early_Fusion'): 874567,
        ('MOSEI_U', 'Serial_Recovery'): 658892, ('MOSEI_A', 'Serial_Recovery'): 658892, ('M3ED', 'Serial_Recovery'): 757390,
        ('MOSEI_U', 'Joint_Attention'): 634566, ('MOSEI_A', 'Joint_Attention'): 634566, ('M3ED', 'Joint_Attention'): 829255,
    }

    ALL_ARMS = (
        'DSER_Ours',
        'Early_Fusion', 'Early_Fusion_ProbFusion',
        'Serial_Recovery', 'Serial_Recovery_ProbFusion',
        'Joint_Attention', 'Joint_Attention_ProbFusion',
        'Early_Fusion_2SeedEns',
    )
    boot_by_cell = {cell: {} for cell in CELLS_3}
    summary_rows = []
    paired_rows = []
    diag_rows = []

    for cell in CELLS_3:
        proto = PROTO_FOR_CELL[cell]
        y_va, y_te, g_te = y_va_by_p[proto], y_te_by_p[proto], g_te_by_p[proto]
        vc = ab_cfg[cell]
        prior = np.asarray(vc['prior'], dtype=np.float64)
        draw = st.draw(g_te, 126)

        # Frozen M1 retrieval branch (a_i) valid & test
        p_m1_va = load_p0_m1_m2_valid(cell)['p_base']
        core_te, knn_te, p_p0_te = load_p0_m1_m2_test(cell)
        p_m1_te, _ = st.fuse((core_te, knn_te, p_p0_te), p3_cfgs[cell]['A0_P0']['lam'], p3_cfgs[cell]['A0_P0']['w'])

        # DSER (Ours): locked w_b10 and a7_alpha
        p_b10_te = b10_te_by_p[proto]
        w_dser = np.asarray(vc['w_b10'], dtype=np.float64)[:, None, None, None]
        p_dser_te = ((1.0 - w_dser) * p_m1_te + w_dser * p_b10_te).astype(np.float32)
        b_dser_te = apply_native_alpha(p_dser_te, prior, vc['a7_alpha'])

        arms_eval = {
            'DSER_Ours': (b_dser_te, p_dser_te, float(np.mean(vc['w_b10'])), vc['a7_alpha'], PARAM_MAP[(proto, 'DSER_Ours')]),
        }

        # Branch diagnostics for decoupled DSER M2 vs frozen M1 (a_i)
        diag_rows.append(dict(scope=cell, branch='DSER_Decoupled_M2', **branch_diagnostics(p_m1_te, p_b10_te, y_te)))

        # Coupled models + Coupled_ProbFusion
        ef_va_all, ef_te_all = None, None
        for m_name in COUPLED:
            p_va = np.stack([np.load(cache_dir / f'{cell}_{m_name}_s{s}_va.npy') for s in SEEDS]).astype(np.float32)
            p_te = np.stack([np.load(cache_dir / f'{cell}_{m_name}_s{s}_te.npy') for s in SEEDS]).astype(np.float32)
            if m_name == 'Early_Fusion':
                ef_va_all, ef_te_all = p_va, p_te

            # Standalone coupled (same N2 calibration as exp1)
            _, al_solo = fit_w_and_n2_valid(p_va, p_va, y_va, prior)  # w irrelevant when both are p_va
            b_solo = apply_native_alpha(p_te, prior, al_solo)
            arms_eval[m_name] = (b_solo, p_te, 1.0, al_solo, PARAM_MAP[(proto, m_name)])

            # Coupled + Identical ProbFusion with frozen M1 (a_i)
            ws_pf, al_pf = fit_w_and_n2_valid(p_m1_va, p_va, y_va, prior)
            w_arr = np.asarray(ws_pf, dtype=np.float64)[:, None, None, None]
            p_pf_te = ((1.0 - w_arr) * p_m1_te + w_arr * p_te).astype(np.float32)
            b_pf_te = apply_native_alpha(p_pf_te, prior, al_pf)
            arms_eval[f'{m_name}_ProbFusion'] = (b_pf_te, p_pf_te, float(np.mean(ws_pf)), al_pf, PARAM_MAP[(proto, m_name)])

            # Branch diagnostics: frozen M1 (a_i) vs coupled model
            diag_rows.append(dict(scope=cell, branch=m_name, **branch_diagnostics(p_m1_te, p_te, y_te)))

        # Bonus Item 3: Homogeneous 2-seed Early_Fusion ensemble ((s1,s2), (s2,s3), (s3,s1))
        ef_va_rot = np.roll(ef_va_all, -1, axis=0)
        ef_te_rot = np.roll(ef_te_all, -1, axis=0)
        ws_2s, al_2s = fit_w_and_n2_valid(ef_va_all, ef_va_rot, y_va, prior)
        w_2s = np.asarray(ws_2s, dtype=np.float64)[:, None, None, None]
        p_2s_te = ((1.0 - w_2s) * ef_te_all + w_2s * ef_te_rot).astype(np.float32)
        b_2s_te = apply_native_alpha(p_2s_te, prior, al_2s)
        arms_eval['Early_Fusion_2SeedEns'] = (b_2s_te, p_2s_te, float(np.mean(ws_2s)), al_2s, 2 * PARAM_MAP[(proto, 'Early_Fusion')])

        for arm_name in ALL_ARMS:
            b_a, p_a, wm, al, npar = arms_eval[arm_name]
            bd = boot_extended_14(b_a, y_te, p_a, draw)
            boot_by_cell[cell][arm_name] = bd
            summary_rows.append(dict(
                scope=cell, method=arm_name, m2_params=npar, w_mean=round(wm, 3), n2_alpha=round(al, 3),
                Micro=round(float(bd['Micro'][0]), 4), Macro=round(float(bd['Macro'][0]), 4),
                mAP=round(float(bd['mAP'][0]), 4), Multi=round(float(bd['Multi'][0]), 4),
                TruePairs=round(float(bd['TruePairs'][0]), 2), FalsePairs=round(float(bd['FalsePairs'][0]), 2),
            ))

    # MEAN_3CELL summary & diagnostics
    for arm_name in ALL_ARMS:
        sub = [r for r in summary_rows if r['method'] == arm_name]
        row = dict(scope='MEAN_3CELL', method=arm_name, m2_params='',
                   w_mean=round(float(np.mean([r['w_mean'] for r in sub])), 3),
                   n2_alpha=round(float(np.mean([r['n2_alpha'] for r in sub])), 3))
        for mk in ('Micro', 'Macro', 'mAP', 'Multi', 'TruePairs', 'FalsePairs'):
            vec = np.mean([boot_by_cell[c_][arm_name][mk] for c_ in CELLS_3], axis=0)
            row[mk] = round(float(vec[0]), 4)
        summary_rows.append(row)

    for br in ('DSER_Decoupled_M2', 'Early_Fusion', 'Serial_Recovery', 'Joint_Attention'):
        sub = [r for r in diag_rows if r['branch'] == br]
        row = dict(scope='MEAN_3CELL', branch=br)
        for k in ('pearson_r', 'logit_pearson_r', 'pred_disagreement_pct', 'error_overlap_jaccard_pct', 'fp_overlap_jaccard_pct'):
            row[k] = round(float(np.mean([r[k] for r in sub])), 4)
        diag_rows.append(row)

    # Paired Bootstrap contrasts
    contrasts = [
        ('DSER_Ours', 'Early_Fusion_ProbFusion'),
        ('DSER_Ours', 'Serial_Recovery_ProbFusion'),
        ('DSER_Ours', 'Joint_Attention_ProbFusion'),
        ('DSER_Ours', 'Early_Fusion_2SeedEns'),
        ('Early_Fusion_ProbFusion', 'Early_Fusion'),
        ('Serial_Recovery_ProbFusion', 'Serial_Recovery'),
        ('Joint_Attention_ProbFusion', 'Joint_Attention'),
    ]
    for sc_name, cells in [(c_, [c_]) for c_ in CELLS_3] + [('MEAN_3CELL', list(CELLS_3))]:
        for a_new, a_ref in contrasts:
            for mk in ('Micro', 'Macro', 'mAP', 'Multi', 'TruePairs', 'FalsePairs'):
                vn = np.mean([boot_by_cell[c_][a_new][mk] for c_ in cells], axis=0)
                vr = np.mean([boot_by_cell[c_][a_ref][mk] for c_ in cells], axis=0)
                sd = summarize_boot_vec(vn - vr)
                paired_rows.append(dict(
                    scope=sc_name, contrast=f'{a_new} - {a_ref}', metric=mk,
                    delta=round(sd['delta'], 4), lo=round(sd['lo'], 4), hi=round(sd['hi'], 4),
                    p_raw=round(sd['p_raw'], 6), sig_005=bool(sd['sig']),
                ))

    write_csv(DIR / 'exp1_coupled_probfusion_summary.csv', summary_rows)
    write_csv(DIR / 'exp1_coupled_probfusion_paired.csv', paired_rows)
    write_csv(DIR / 'exp1_branch_correlation_diagnostics.csv', diag_rows)

    print('\n=== Exp 1b Summary (MEAN_3CELL) ===')
    for r in summary_rows:
        if r['scope'] == 'MEAN_3CELL':
            print(f"  {r['method']:26s} (w={r['w_mean']:.2f}): Mi={r['Micro']:.3f} Ma={r['Macro']:.3f} "
                  f"mAP={r['mAP']:.3f} Mu={r['Multi']:.3f} TP={r['TruePairs']:.1f} FP={r['FalsePairs']:.1f}")
    print('\n=== Exp 1b Paired (DSER_Ours - Coupled_ProbFusion / 2SeedEns, MEAN_3CELL) ===')
    for r in paired_rows:
        if r['scope'] == 'MEAN_3CELL' and r['contrast'].startswith('DSER_Ours'):
            print(f"  {r['contrast']:40s} {r['metric']:10s}: {r['delta']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}] p={r['p_raw']:.4f}{'*' if r['sig_005'] else ''}")
    print('\n=== Exp 1b Branch Correlation & Error-Overlap Diagnostics vs Frozen M1 (MEAN_3CELL) ===')
    for r in diag_rows:
        if r['scope'] == 'MEAN_3CELL':
            print(f"  {r['branch']:18s}: r={r['pearson_r']:.4f} logit_r={r['logit_pearson_r']:.4f} "
                  f"Disagree={r['pred_disagreement_pct']:.2f}% ErrJac={r['error_overlap_jaccard_pct']:.2f}% FPJac={r['fp_overlap_jaccard_pct']:.2f}%")
    print(f'\nExp 1b finished in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
