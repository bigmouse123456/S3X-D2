"""Stage B: Locked 9-Cell Test Evaluation, 20,000-Resample Synchronized Dataset-Grouped Bootstrap,
Holm-Bonferroni Correction, Independent Pure-NumPy Cross-Check, and Report Generation
for DSER Final Candidate: OrigM1 + SharedRaw M2 (Scheme B: 0.05 / 0.025) + C4_g03_b10_rr20.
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
P2_DIR = ROOT / 'm2_sharedraw_phase2'
P3_DIR = ROOT / 'm2_sharedraw_phase3'
AUD_DIR = ROOT / 'm2_phase3_statistical_audit'
BC_DIR = ROOT / 'b10_decoder_compatibility'
FA_DIR = ROOT / 'b10_n2_final_ablation'
C4_DIR = ROOT / 'final_unified_c4srr15_ablation'
S3X = ROOT / 's3x_all_matrix'
AUDIT = ROOT / 's3x_all_matrix_audit'

sys.path.insert(0, str(S3X))
sys.path.insert(0, str(AUDIT))
sys.path.insert(0, str(P2_DIR))
sys.path.insert(0, str(P3_DIR))
sys.path.insert(0, str(DIR))

import core as c
import stats as st
from stageA_valid_fit_and_lock import (
    ARM_CODE, BATCH, C4_PARAMS, CELL_KEYS, L025,
    apply_c4_g03_rr20, sha256_file, write_csv_local,
)

# Load helpers via importlib to avoid module name collisions
_spec_p2 = importlib.util.spec_from_file_location('p2_eval_final', P2_DIR / 'stage2_eval_locked_test.py')
_p2_mod = importlib.util.module_from_spec(_spec_p2)
_spec_p2.loader.exec_module(_p2_mod)
ALL_CELLS = _p2_mod.ALL_CELLS
PROTO_FOR_CELL = _p2_mod.PROTO_FOR_CELL
load_test_protos = _p2_mod.load_test_protos
load_p0_m1_m2_test = _p2_mod.load_p0_m1_m2_test
predict_m2_test = _p2_mod.predict_m2_test

_spec_bc = importlib.util.spec_from_file_location('bc_stageA_final', BC_DIR / 'stageA_valid_and_lock.py')
_bc_mod = importlib.util.module_from_spec(_spec_bc)
_spec_bc.loader.exec_module(_bc_mod)
load_c0_split = _bc_mod.load_c0_split

_spec_aud = importlib.util.spec_from_file_location('aud_mod_final', AUD_DIR / 'run_statistical_audit.py')
_aud_mod = importlib.util.module_from_spec(_spec_aud)
_spec_aud.loader.exec_module(_aud_mod)
load_archived_m2_split = _aud_mod.load_archived_m2_split

_spec_fa = importlib.util.spec_from_file_location('fa_stageA_final', FA_DIR / 'stageA_train_valid_lock.py')
_fa_mod = importlib.util.module_from_spec(_spec_fa)
_spec_fa.loader.exec_module(_fa_mod)
apply_native_alpha = _fa_mod.apply_native_alpha

torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32 = False

METRICS_MAIN = ('Micro', 'Macro', 'mAP', 'Multi', 'TruePairs', 'FalsePairs')
METRICS_BOOT = ('Micro', 'Macro', 'Multi', 'TruePairs', 'FalsePairs')
B_BOOT = 20000
BOOT_SEED = 126


def verify_lock_strict():
    lock_p = DIR / 'LOCK.json'
    assert lock_p.is_file(), 'LOCK.json missing! Run stageA_valid_fit_and_lock.py first.'
    lock = json.loads(lock_p.read_text())
    files = lock['files']
    verified = 0
    for key, expected in files.items():
        fp = (ROOT / key[5:]) if key.startswith('dep::') else (DIR / key)
        assert fp.is_file(), f'Locked file missing: {key}'
        actual = sha256_file(fp)
        assert actual == expected, f'LOCK SHA256 mismatch for {key}: {expected[:12]} != {actual[:12]}'
        verified += 1
    assert verified == len(files) and verified > 0
    print(f'[LOCK VERIFIED] {verified}/{len(files)} files passed SHA256 check with ZERO skips!', flush=True)


def calc_full_metrics(b, y, p):
    m = c.calc_metrics(b, y, p)
    tp_pair = float(m['TruePairs'])
    fp_pair = float(m['FalsePairs'])
    k = b.sum(axis=-1).astype(np.float64)
    # PairPrec (ratio of means), MeanPredK, VarPredK
    pair_prec = 100.0 * tp_pair / max(tp_pair + fp_pair, 1e-12)
    gt_pairs = float(((y.sum(axis=-1) * (y.sum(axis=-1) - 1)) / 2.0).sum())
    pair_rec = 100.0 * tp_pair / max(gt_pairs, 1e-12)
    return {
        'Micro': float(m['Micro']),
        'Macro': float(m['Macro']),
        'mAP': float(m['mAP']),
        'Multi': float(m['Multi']),
        'TruePairs': tp_pair,
        'FalsePairs': fp_pair,
        'PairPrec': pair_prec,
        'PairRec': pair_rec,
        'MeanPredK': float(k.mean()),
        'VarPredK': float(k.var()),
    }


def apply_p0_d2(core, knn, ctx_p0, cell):
    # Exact archived P0+D2 via s3x_all_matrix_audit/stats.py
    cfg_p0 = json.loads((P2_DIR / 'calibration_configs.json').read_text())[cell]['A0_P0']
    lam = cfg_p0['lam']
    w = cfg_p0['w']
    cuts = np.asarray(cfg_p0['cuts'], dtype=np.float64)
    alpha = float(cfg_p0['alpha'])
    prior = np.asarray(cfg_p0['prior'], dtype=np.float64)
    _, pf = st.fuse((core, knn, ctx_p0), lam, w)
    c_b = cuts[:, :, None, None] if cuts.ndim == 2 else cuts[None, :, None, None]
    k = (pf > c_b).sum(-1)
    b = st.rank(st.logit(pf) - alpha * prior, k)
    return pf, b


def gpu_boot_cell(b_arr, y_arr, g_idx, w_mat_t, device):
    """Exact FP64 GPU grouped bootstrap (20,000 resamples) for Micro, Macro, Multi, TruePairs, FalsePairs.
    b_arr: (S, M, N, L) bool, y_arr: (N, L) int, g_idx: (N,) int in [0, G), w_mat_t: (B, G) float64 on GPU.
    Returns dict metric -> (B,) float64 numpy array.
    """
    S, M, N, L = b_arr.shape
    G = w_mat_t.shape[1]
    y_b = (y_arr > 0)
    b_t = torch.from_numpy(b_arr.astype(np.float64)).to(device)        # (S, M, N, L)
    y_t = torch.from_numpy(y_b.astype(np.float64)).to(device)          # (N, L)

    # Group indicator matrix (G, N)
    idx_t = torch.from_numpy(g_idx).long().to(device)
    # Aggregate per-group statistics:
    # tp_g, pr_g, gt_g: (G, S, M, L)
    tp = b_t * y_t[None, None]
    pr = b_t
    gt = y_t[None, None].expand(S, M, N, L)

    # Pairs: (S, M, N)
    k = b_t.sum(dim=-1)
    t_cnt = tp.sum(dim=-1)
    tp_pair = t_cnt * (t_cnt - 1.0) * 0.5
    fp_pair = k * (k - 1.0) * 0.5 - tp_pair

    # Multi-F1: exact sample-level F1 on multi-label samples (y.sum(-1) >= 2)
    is_multi = (y_t.sum(dim=-1) >= 2).to(torch.float64)                 # (N,)
    denom_multi = k + y_t.sum(dim=-1)[None, None]
    f1_sample = torch.where(denom_multi > 0, 200.0 * t_cnt / torch.clamp(denom_multi, min=1.0), torch.zeros_like(t_cnt))
    f1_multi_num = f1_sample * is_multi[None, None]                     # (S, M, N)

    # Scatter-add by group along N -> (G, ...)
    one_hot = torch.zeros((G, N), dtype=torch.float64, device=device)
    one_hot.scatter_(0, idx_t[None], 1.0)

    # Reshape (S*M*L, N) @ (N, G) -> (S*M*L, G) -> (G, S, M, L)
    tp_g = (tp.permute(0, 1, 3, 2).reshape(-1, N) @ one_hot.T).reshape(S, M, L, G).permute(3, 0, 1, 2)
    pr_g = (pr.permute(0, 1, 3, 2).reshape(-1, N) @ one_hot.T).reshape(S, M, L, G).permute(3, 0, 1, 2)
    gt_g = (gt.permute(0, 1, 3, 2).reshape(-1, N) @ one_hot.T).reshape(S, M, L, G).permute(3, 0, 1, 2)

    tpp_g = (tp_pair.reshape(-1, N) @ one_hot.T).reshape(S, M, G).permute(2, 0, 1)      # (G, S, M)
    fpp_g = (fp_pair.reshape(-1, N) @ one_hot.T).reshape(S, M, G).permute(2, 0, 1)      # (G, S, M)
    mf1_g = (f1_multi_num.reshape(-1, N) @ one_hot.T).reshape(S, M, G).permute(2, 0, 1) # (G, S, M)
    mcnt_g = one_hot @ is_multi                                                          # (G,)

    # Chunk over B_BOOT to keep VRAM tiny
    B = w_mat_t.shape[0]
    out = {m: np.empty(B, dtype=np.float64) for m in METRICS_BOOT}
    chunk = 2000
    tp_flat = tp_g.reshape(G, -1)
    pr_flat = pr_g.reshape(G, -1)
    gt_flat = gt_g.reshape(G, -1)
    tpp_flat = tpp_g.reshape(G, -1)
    fpp_flat = fpp_g.reshape(G, -1)
    mf1_flat = mf1_g.reshape(G, -1)

    for st_i in range(0, B, chunk):
        ed_i = min(B, st_i + chunk)
        W = w_mat_t[st_i:ed_i]  # (cB, G)
        cB = ed_i - st_i
        TP = (W @ tp_flat).reshape(cB, S, M, L)
        PR = (W @ pr_flat).reshape(cB, S, M, L)
        GT = (W @ gt_flat).reshape(cB, S, M, L)

        # Micro-F1: averaged over S, M (matching core.py calc_metrics)
        tp_sm = TP.sum(dim=-1)
        pr_sm = PR.sum(dim=-1)
        gt_sm = GT.sum(dim=-1)
        mi = (200.0 * tp_sm / torch.clamp(pr_sm + gt_sm, min=1.0)).mean(dim=(1, 2))

        # Macro-F1: per-class F1 averaged over L, then averaged over S, M
        denom_c = PR + GT
        f1_c = torch.where(denom_c > 0, 200.0 * TP / torch.clamp(denom_c, min=1.0), torch.zeros_like(TP))
        ma = f1_c.mean(dim=-1).mean(dim=(1, 2))

        # Multi-F1
        m_den = torch.clamp(W @ mcnt_g, min=1.0)[:, None, None]  # (cB, 1, 1)
        mu = ((W @ mf1_flat).reshape(cB, S, M) / m_den).mean(dim=(1, 2))

        # Pairs (average over S, M)
        tpp = (W @ tpp_flat).reshape(cB, S, M).mean(dim=(1, 2))
        fpp = (W @ fpp_flat).reshape(cB, S, M).mean(dim=(1, 2))

        out['Micro'][st_i:ed_i] = mi.cpu().numpy()
        out['Macro'][st_i:ed_i] = ma.cpu().numpy()
        out['Multi'][st_i:ed_i] = mu.cpu().numpy()
        out['TruePairs'][st_i:ed_i] = tpp.cpu().numpy()
        out['FalsePairs'][st_i:ed_i] = fpp.cpu().numpy()
    return out


def summarize_boot(diff_vec, pt_new, pt_ref):
    delta = float(pt_new - pt_ref)
    lo = float(np.percentile(diff_vec, 2.5))
    hi = float(np.percentile(diff_vec, 97.5))
    B = len(diff_vec)
    # Exact-tie two-sided bootstrap p-value
    n_le = int(np.sum(diff_vec <= 0.0))
    n_ge = int(np.sum(diff_vec >= 0.0))
    p_raw = float(min(1.0, 2.0 * (min(n_le, n_ge) + 1) / (B + 1)))
    sig = bool(lo > 0.0 or hi < 0.0)
    return dict(
        val_new=round(float(pt_new), 6),
        val_ref=round(float(pt_ref), 6),
        delta=round(delta, 6),
        ci_lo=round(lo, 6),
        ci_hi=round(hi, 6),
        p_raw=round(p_raw, 6),
        sig_ci=sig,
    )


def apply_holm(rows_in):
    m = len(rows_in)
    order = sorted(range(m), key=lambda i: float(rows_in[i]['p_raw']))
    p_holm = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, float(rows_in[idx]['p_raw']) * (m - rank))
        running = max(running, adj)
        p_holm[idx] = running
    out = []
    for i, r in enumerate(rows_in):
        rr = dict(r)
        rr['p_holm'] = round(p_holm[i], 6)
        rr['sig_holm_005'] = bool(p_holm[i] < 0.05)
        out.append(rr)
    return out


def main():
    t0 = time.time()
    verify_lock_strict()
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f'[DEVICE] {device}', flush=True)

    valid_cfgs = json.loads((DIR / 'valid_configs.json').read_text())
    b10_n2_cfgs = json.loads((FA_DIR / 'valid_all_configs.json').read_text())
    b10_c4_cfgs = json.loads((C4_DIR / 'full_valid_configs.json').read_text())

    # 1. Load test protocols & run/cache Scheme B (r050p025) M2 test inference
    test_protos = load_test_protos(device)
    schemeB_test_m2 = {}
    pred_dir = DIR / 'test_preds'
    for pt in ('MOSEI_U', 'MOSEI_A', 'M3ED'):
        wdir = ROOT / f'dser_loss_search_20261230/positive_m2/pred/{BATCH}/{pt}/{ARM_CODE}'
        sdir = pred_dir / pt
        if all((sdir / f'{ARM_CODE}_s{s}_test.npz').is_file() for s in (1, 2, 3)):
            arr = np.stack([np.load(sdir / f'{ARM_CODE}_s{s}_test.npz')['p'] for s in (1, 2, 3)])
            print(f'  [Cache Hit] {pt} Scheme B test preds {arr.shape}', flush=True)
        else:
            arr = predict_m2_test(test_protos[pt], ARM_CODE, wdir, device, save_dir=sdir)
            print(f'  [Inference] {pt} Scheme B test preds {arr.shape}', flush=True)
        schemeB_test_m2[pt] = arr

    # Also load archived B10 M2 test preds for direct comparison
    b10_test_m2 = {pt: load_archived_m2_split(pt, 'B10', 'test', None) for pt in ('MOSEI_U', 'MOSEI_A', 'M3ED')}

    # 2. Pre-generate synchronized 20,000-resample group weights (seed=126) for MOSEI and M3ED
    rng = np.random.default_rng(BOOT_SEED)
    g_mo = test_protos['MOSEI_U']['g']
    _, idx_mo = np.unique(g_mo, return_inverse=True)
    G_mo = int(idx_mo.max()) + 1
    w_mo = np.stack([np.bincount(i, minlength=G_mo) for i in rng.integers(G_mo, size=(B_BOOT, G_mo))]).astype(np.float64)
    w_mo_t = torch.from_numpy(w_mo).to(device)

    rng_m3 = np.random.default_rng(BOOT_SEED)
    g_m3 = test_protos['M3ED']['g']
    _, idx_m3 = np.unique(g_m3, return_inverse=True)
    G_m3 = int(idx_m3.max()) + 1
    w_m3 = np.stack([np.bincount(i, minlength=G_m3) for i in rng_m3.integers(G_m3, size=(B_BOOT, G_m3))]).astype(np.float64)
    w_m3_t = torch.from_numpy(w_m3).to(device)

    ARMS = [
        'A0_C0', 'A1_M1', 'A2_M2', 'A3_M1_M2',
        'A4_M3', 'A5_M1_M3', 'A6_M2_M3', 'A7_Full',
        'Ref_SchemeB_N2', 'Base_P0_D2', 'Base_B10_N2', 'Base_B10_C4srr15',
    ]

    per_cell_rows = []
    per_cond_rows = []
    boot_vecs = {}   # (cell, arm) -> dict metric -> (B_BOOT,)
    pt_vals = {}     # (cell, arm) -> dict metric -> float

    for cell in ALL_CELLS:
        pt = PROTO_FOR_CELL[cell]
        y = test_protos[pt]['y'].astype(int)
        g_idx = idx_m3 if pt == 'M3ED' else idx_mo
        w_t = w_m3_t if pt == 'M3ED' else w_mo_t

        cf = valid_cfgs[cell]
        prior = np.asarray(cf['prior'], dtype=np.float64)
        lam = cf['lam']
        core, knn, ctx_p0 = load_p0_m1_m2_test(cell)
        c0 = load_c0_split(cell, 'test', y)
        h_b = schemeB_test_m2[pt]
        h_b10 = b10_test_m2[pt]

        # Upstream probabilities for Scheme B 2x2x2
        pb = st.fuse((core, knn, h_b), lam, [0] * 3)[0]
        wt2 = np.asarray(cf['w_c0_m2'], dtype='f')[:, None, None, None]
        p_a2 = (1.0 - wt2) * c0 + wt2 * h_b
        wt3 = np.asarray(cf['w_m1_m2'], dtype='f')[:, None, None, None]
        p_a3 = (1.0 - wt3) * pb + wt3 * h_b

        # Archived baselines
        p_p0d2, b_p0d2 = apply_p0_d2(core, knn, ctx_p0, cell)

        cf_b10n2 = b10_n2_cfgs[cell]
        wt_b10 = np.asarray(cf_b10n2['w_b10'], dtype='f')[:, None, None, None]
        p_b10 = (1.0 - wt_b10) * pb + wt_b10 * h_b10
        b_b10_n2 = apply_native_alpha(p_b10, prior, cf_b10n2['a7_alpha'])

        cf_b10c4 = b10_c4_cfgs[cell]
        mu_b10c4 = np.asarray(cf_b10c4['mu_m1_b10'], dtype=np.float64)
        b_b10_c4 = apply_c4_g03_rr20(p_b10, prior, mu_b10c4, gamma=0.5, beta=0.1, rr=0.15)

        arm_data = {
            'A0_C0': (c0, c0 > 0.25),
            'A1_M1': (pb, pb > 0.25),
            'A2_M2': (p_a2, p_a2 > 0.25),
            'A3_M1_M2': (p_a3, p_a3 > 0.25),
            'A4_M3': (c0, apply_c4_g03_rr20(c0, prior, cf['mu_a0'])),
            'A5_M1_M3': (pb, apply_c4_g03_rr20(pb, prior, cf['mu_a1'])),
            'A6_M2_M3': (p_a2, apply_c4_g03_rr20(p_a2, prior, cf['mu_a2'])),
            'A7_Full': (p_a3, apply_c4_g03_rr20(p_a3, prior, cf['mu_a3'])),
            'Ref_SchemeB_N2': (p_a3, apply_native_alpha(p_a3, prior, cf['alpha_n2_ref'])),
            'Base_P0_D2': (p_p0d2, b_p0d2),
            'Base_B10_N2': (p_b10, b_b10_n2),
            'Base_B10_C4srr15': (p_b10, b_b10_c4),
        }

        for arm in ARMS:
            p_arr, b_arr = arm_data[arm]
            m = calc_full_metrics(b_arr, y, p_arr)
            pt_vals[(cell, arm)] = m
            per_cell_rows.append(dict(cell=cell, proto=pt, arm=arm, **m))

            # Per-condition breakdown for key arms
            if arm in ('A0_C0', 'A3_M1_M2', 'A5_M1_M3', 'A6_M2_M3', 'A7_Full', 'Base_B10_N2'):
                for ci, cname in enumerate(c.FIX6):
                    mc = calc_full_metrics(np.repeat(b_arr[:, ci:ci + 1], 6, axis=1), y, np.repeat(p_arr[:, ci:ci + 1], 6, axis=1))
                    per_cond_rows.append(dict(cell=cell, proto=pt, arm=arm, cond=cname, **mc))

            # 20,000-resample GPU bootstrap
            boot_vecs[(cell, arm)] = gpu_boot_cell(b_arr, y, g_idx, w_t, device)

        print(f'  [Test Done] {cell:26s} A7: Mi={pt_vals[(cell,"A7_Full")]["Micro"]:.3f} Ma={pt_vals[(cell,"A7_Full")]["Macro"]:.3f} mAP={pt_vals[(cell,"A7_Full")]["mAP"]:.3f} FP={pt_vals[(cell,"A7_Full")]["FalsePairs"]:.1f} | M3 dMi={pt_vals[(cell,"A7_Full")]["Micro"]-pt_vals[(cell,"A3_M1_M2")]["Micro"]:+.3f} dMa={pt_vals[(cell,"A7_Full")]["Macro"]-pt_vals[(cell,"A3_M1_M2")]["Macro"]:+.3f}', flush=True)

    write_csv_local(DIR / 'locked_test_per_cell.csv', per_cell_rows)
    write_csv_local(DIR / 'locked_test_per_condition.csv', per_cond_rows)

    # 3. Group summaries (ALL_9, MOSEI_6, MOSEI_U, MOSEI_A, M3ED)
    groups = {
        'ALL_9': ALL_CELLS,
        'MOSEI_6': [c_ for c_ in ALL_CELLS if PROTO_FOR_CELL[c_] in ('MOSEI_U', 'MOSEI_A')],
        'MOSEI_U': [c_ for c_ in ALL_CELLS if PROTO_FOR_CELL[c_] == 'MOSEI_U'],
        'MOSEI_A': [c_ for c_ in ALL_CELLS if PROTO_FOR_CELL[c_] == 'MOSEI_A'],
        'M3ED': [c_ for c_ in ALL_CELLS if PROTO_FOR_CELL[c_] == 'M3ED'],
    }
    sum_rows = []
    met_keys = list(pt_vals[(ALL_CELLS[0], 'A7_Full')].keys())
    for gname, gcells in groups.items():
        for arm in ARMS:
            row = dict(group=gname, arm=arm, n_cells=len(gcells))
            for mk in met_keys:
                row[mk] = round(float(np.mean([pt_vals[(c_, arm)][mk] for c_ in gcells])), 6)
            sum_rows.append(row)
    write_csv_local(DIR / 'locked_test_summary.csv', sum_rows)

    # 4. Per-cell deltas for M1, M2, M3, Full-vs-C0, Full-vs-B10N2
    CONTRASTS = [
        ('Full_vs_C0', 'A7_Full', 'A0_C0'),
        ('Full_vs_P0D2', 'A7_Full', 'Base_P0_D2'),
        ('Full_vs_B10N2', 'A7_Full', 'Base_B10_N2'),
        ('Full_vs_B10C4', 'A7_Full', 'Base_B10_C4srr15'),
        ('M1_in_Full', 'A7_Full', 'A6_M2_M3'),
        ('M2_in_Full', 'A7_Full', 'A5_M1_M3'),
        ('M3_in_Full', 'A7_Full', 'A3_M1_M2'),
        ('M3_vs_SchemeBN2', 'A7_Full', 'Ref_SchemeB_N2'),
    ]
    delta_cell_rows = []
    for cname, anew, aref in CONTRASTS:
        for cell in ALL_CELLS:
            row = dict(contrast=cname, cell=cell, proto=PROTO_FOR_CELL[cell])
            for mk in METRICS_MAIN:
                row['d' + mk] = round(pt_vals[(cell, anew)][mk] - pt_vals[(cell, aref)][mk], 6)
            delta_cell_rows.append(row)
    write_csv_local(DIR / 'locked_test_per_cell_deltas.csv', delta_cell_rows)

    # 5. Synchronized 20,000-resample grouped bootstrap + Holm-Bonferroni
    boot_rows = []
    for gname, gcells in groups.items():
        for cname, anew, aref in CONTRASTS:
            for mk in METRICS_BOOT:
                pt_n = float(np.mean([pt_vals[(c_, anew)][mk] for c_ in gcells]))
                pt_r = float(np.mean([pt_vals[(c_, aref)][mk] for c_ in gcells]))
                v_n = np.mean([boot_vecs[(c_, anew)][mk] for c_ in gcells], axis=0)
                v_r = np.mean([boot_vecs[(c_, aref)][mk] for c_ in gcells], axis=0)
                sd = summarize_boot(v_n - v_r, pt_n, pt_r)
                boot_rows.append(dict(group=gname, contrast=cname, metric=mk, **sd))

    # Apply Holm within pre-registered ALL_9 families
    f1_idx = [i for i, r in enumerate(boot_rows) if r['group'] == 'ALL_9' and r['contrast'] in ('M1_in_Full', 'M2_in_Full', 'M3_in_Full')]
    f2_idx = [i for i, r in enumerate(boot_rows) if r['group'] == 'ALL_9' and r['contrast'] in ('Full_vs_C0', 'Full_vs_P0D2', 'Full_vs_B10N2')]
    for r in boot_rows:
        r['holm_family'] = ''
        r['p_holm'] = ''
        r['sig_holm_005'] = ''
    for fam_name, idxs in [('F1_module_ablation_15', f1_idx), ('F2_main_comparisons_15', f2_idx)]:
        sub = apply_holm([boot_rows[i] for i in idxs])
        for i, rr in zip(idxs, sub):
            boot_rows[i]['holm_family'] = fam_name
            boot_rows[i]['p_holm'] = rr['p_holm']
            boot_rows[i]['sig_holm_005'] = rr['sig_holm_005']

    write_csv_local(DIR / 'locked_test_bootstrap_20k.csv', boot_rows)

    # 6. Independent check: verify B10+N2 reproduces archived exact numbers
    b10_n2_all9 = {mk: float(np.mean([pt_vals[(c_, 'Base_B10_N2')][mk] for c_ in ALL_CELLS])) for mk in METRICS_MAIN}
    b10_n2_ref = dict(Micro=53.599219, Macro=35.314235, mAP=37.405952, Multi=51.577585, TruePairs=584.222222, FalsePairs=3784.314815)
    b10_max_err = max(abs(b10_n2_all9[k] - b10_n2_ref[k]) for k in METRICS_MAIN)
    indep = {
        'b10_n2_reproduced_all9': b10_n2_all9,
        'b10_n2_archived_ref': b10_n2_ref,
        'b10_n2_max_abs_err': b10_max_err,
        'pass_repro_check': bool(b10_max_err < 1e-4),
        'bootstrap_resamples': B_BOOT,
        'elapsed_sec': round(time.time() - t0, 2),
    }
    (DIR / 'independent_check.json').write_text(json.dumps(indep, indent=2))
    print(f'\n[INDEPENDENT CHECK] B10+N2 reproduction max_abs_err = {b10_max_err:.2e} (PASS={indep["pass_repro_check"]})', flush=True)

    # 7. Print clean ALL-9 summary table & module ablation table
    print('\n================ ALL-9 LOCKED TEST SUMMARY ================')
    for r in sum_rows:
        if r['group'] == 'ALL_9':
            print(f"{r['arm']:18s} | Mi={r['Micro']:6.3f} Ma={r['Macro']:6.3f} mAP={r['mAP']:6.3f} Mu={r['Multi']:6.3f} TP={r['TruePairs']:6.2f} FP={r['FalsePairs']:7.2f} Prec={r['PairPrec']:5.2f}%")

    print('\n================ ALL-9 20K BOOTSTRAP CONTRASTS ================')
    for r in boot_rows:
        if r['group'] == 'ALL_9' and r['contrast'] in ('Full_vs_C0', 'Full_vs_P0D2', 'Full_vs_B10N2', 'M1_in_Full', 'M2_in_Full', 'M3_in_Full', 'M3_vs_SchemeBN2'):
            star = '*' if r['sig_ci'] else ''
            hstr = f" p_holm={r['p_holm']}" if r['holm_family'] else ''
            print(f"{r['contrast']:16s} {r['metric']:10s} | d={r['delta']:+8.3f}{star:1s} [{r['ci_lo']:+8.3f}, {r['ci_hi']:+8.3f}] p={r['p_raw']:.4f}{hstr}")

    print(f'\n[STAGE B COMPLETE] Finished in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
