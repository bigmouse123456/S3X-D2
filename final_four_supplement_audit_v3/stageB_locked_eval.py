"""Stage B: Strict Pre-Test LOCK Verification + Complete Locked Evaluation of All Four Supplements
(P0-1 Standalone B10, P0-2 B1/B4/B10 Equal-Budget, P0-3 M1 Core Mechanism Ablation, P1-1 External 6-Cell Transfer)
+ Pre-Defined Family A..E Holm-Bonferroni + Independent Pure-NumPy Quality Cross-Check.

Strict rules:
- 100% LOCK.json verification (zero skips) BEFORE reading any test file.
- ALWAYS uses bool(sd['sig']) (NEVER != 'ns').
- Reports BOTH PairPrec_mean_sc and PairPrec_ratio; separates mAP_fused and mAP_cal.
- Boot vectors strictly verified: shape == (2001,), [0] point estimate, [1:] 2,000 resamples.
"""
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, f1_score

DIR = Path(__file__).resolve().parent
ROOT = DIR.parent
S3X = ROOT / 's3x_all_matrix'
AUDIT = ROOT / 's3x_all_matrix_audit'
P1_DIR = ROOT / 'upstream_ranking_phase1'
P2_DIR = ROOT / 'm2_sharedraw_phase2'
P3_DIR = ROOT / 'm2_sharedraw_phase3'
AUD_DIR = ROOT / 'm2_phase3_statistical_audit'
BC_DIR = ROOT / 'b10_decoder_compatibility'
NC_DIR = ROOT / 'b10_native_calibration'
FA_DIR = ROOT / 'b10_n2_final_ablation'
OP_DIR = ROOT / 'b10_operating_point_audit'
UNI_DIR = ROOT / 'final_unified_c4srr15_ablation'

sys.path.insert(0, str(S3X))
sys.path.insert(0, str(AUDIT))
sys.path.insert(0, str(P2_DIR))
sys.path.insert(0, str(UNI_DIR))
sys.path.insert(0, str(DIR))

import stats as st
from stage1_train_valid_screen import ALL_CELLS, PROTO_FOR_CELL
from stage2_eval_locked_test import load_p0_m1_m2_test
from stageA_valid_cv_and_lock import sha256_file, write_csv, apply_c4_srr
from stageA_audit_valid_and_lock import SEEDS, M1_MATCHED_SPECS, EXT_SPECS, post_rerank_cost

_spec_bc = importlib.util.spec_from_file_location('bc_f4b', BC_DIR / 'stageA_valid_and_lock.py')
_bc_mod = importlib.util.module_from_spec(_spec_bc)
_spec_bc.loader.exec_module(_bc_mod)
load_c0_split = _bc_mod.load_c0_split

_spec_aud = importlib.util.spec_from_file_location('aud_f4b', AUD_DIR / 'run_statistical_audit.py')
_aud_mod = importlib.util.module_from_spec(_spec_aud)
_spec_aud.loader.exec_module(_aud_mod)
load_archived_m2_split = _aud_mod.load_archived_m2_split

_spec_nc = importlib.util.spec_from_file_location('nc_f4b', NC_DIR / 'stageA_valid_and_lock.py')
_nc_mod = importlib.util.module_from_spec(_spec_nc)
_spec_nc.loader.exec_module(_nc_mod)
apply_native_alpha = _nc_mod.apply_native_alpha

_spec_fa = importlib.util.spec_from_file_location('fa_f4b', FA_DIR / 'stageA_train_valid_lock.py')
_fa_mod = importlib.util.module_from_spec(_spec_fa)
_spec_fa.loader.exec_module(_fa_mod)
boot_extended_14 = _fa_mod.boot_extended_14
summarize_boot_vec = _fa_mod.summarize_boot_vec

_spec_faB = importlib.util.spec_from_file_location('faB_f4b', FA_DIR / 'stageB_locked_test.py')
_faB_mod = importlib.util.module_from_spec(_spec_faB)
_spec_faB.loader.exec_module(_faB_mod)
apply_holm_family = _faB_mod.apply_holm_family

CONDS = ('TA', 'TV', 'AV', 'T', 'A', 'V')
MOSEI_CLASSES = ('Happy', 'Sad', 'Anger', 'Surprise', 'Disgust', 'Fear')
M3ED_CLASSES = ('Happy', 'Surprise', 'Sad', 'Disgust', 'Anger', 'Fear', 'Neutral')
CORE6 = ('Micro', 'Macro', 'mAP', 'Multi', 'TruePairs', 'FalsePairs')
METRICS_FULL = ('Micro', 'Macro', 'mAP', 'Multi', 'TruePairs', 'FalsePairs', 'PairPrec_mean_sc', 'PairPrec_ratio', 'PairRec', 'MeanPredK', 'VarPredK', 'FP')


def verify_lock_strict():
    lp = DIR / 'LOCK.json'
    assert lp.is_file(), 'LOCK.json missing!'
    lk = json.loads(lp.read_text())
    files = lk['files']
    for k, exp in files.items():
        fp = (ROOT / k[5:]) if k.startswith('dep::') else (DIR / k)
        assert fp.is_file(), f'Locked file missing: {k}'
        assert sha256_file(fp) == exp, f'LOCK SHA256 mismatch: {k}'
    print(f'[LOCK VERIFIED] {len(files)}/{len(files)} locked files passed SHA256 check (0 skips).', flush=True)


def sigmoid_np(x):
    xc = np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-xc))).astype(np.float32)


def boot_full(b, y, p_fused, draw, p_cal=None):
    """Wrap boot_extended_14 and add exact PairPrec_ratio, PairPrec_mean_sc, FP (single-label FP), and optional mAP_cal."""
    bd = boot_extended_14(b, y, p_fused, draw)
    for k in ('Micro', 'Macro', 'mAP', 'Multi', 'TruePairs', 'FalsePairs'):
        assert bd[k].shape == (2001,), f'Invalid boot shape {k}: {bd[k].shape}'
    bd['PairPrec_mean_sc'] = bd['PairPrec']
    bd['PairPrec_ratio'] = 100.0 * bd['TruePairs'] / np.clip(bd['TruePairs'] + bd['FalsePairs'], 1e-12, None)
    # Single-label FP bootstrap vector [2001]
    idx, ws = draw
    G = ws.shape[1]
    fp_mat = (b & (y[None, None, :, :] == 0)).astype(np.float64).sum(axis=-1)  # [3, 6, N]
    fp_g = np.zeros((G, 3, 6), dtype=np.float64)
    np.add.at(fp_g, idx, fp_mat.transpose(2, 0, 1))
    bd['FP'] = (ws @ fp_g.reshape(G, -1)).mean(axis=1)  # [2001], ws[0]==1.0 is point estimate
    assert bd['FP'].shape == (2001,), f'Invalid FP boot shape: {bd["FP"].shape}'
    if p_cal is not None:
        bd['mAP_cal'] = st.ap(p_cal, y, idx, ws)
    else:
        bd['mAP_cal'] = bd['mAP']
    return bd


def paired_summary_row(extra, vn, vr):
    assert vn.shape == (2001,) and vr.shape == (2001,)
    sd = summarize_boot_vec(vn - vr)
    row = dict(extra)
    row.update(
        val_new=round(float(vn[0]), 4),
        val_ref=round(float(vr[0]), 4),
        delta=round(sd['delta'], 4),
        lo=round(sd['lo'], 4),
        hi=round(sd['hi'], 4),
        p_raw=round(sd['p_raw'], 6),
        sig_raw=bool(sd['sig']),
        n_boot=2000,
    )
    return row


def per_class_prfa(b, p, y, class_names):
    """Compute per-class Precision, Recall, F1, AP averaged over 3 seeds x 6 conditions."""
    yb = (y > 0)
    rows = []
    for l, cname in enumerate(class_names):
        ps, rs, fs, aps = [], [], [], []
        yl = yb[:, l]
        for s in range(b.shape[0]):
            for ci in range(b.shape[1]):
                pr = b[s, ci, :, l]
                tp = float((pr & yl).sum())
                fp = float((pr & ~yl).sum())
                fn = float((~pr & yl).sum())
                prec = 100.0 * tp / max(1.0, tp + fp)
                rec = 100.0 * tp / max(1.0, tp + fn)
                f1 = 100.0 * 2 * tp / max(1.0, 2 * tp + fp + fn)
                ap = 100.0 * float(average_precision_score(yl, p[s, ci, :, l])) if yl.sum() > 0 else 0.0
                ps.append(prec); rs.append(rec); fs.append(f1); aps.append(ap)
        rows.append((cname, float(np.mean(ps)), float(np.mean(rs)), float(np.mean(fs)), float(np.mean(aps))))
    return rows


def metrics_2d_exact(b2, y):
    yb = (y > 0)
    mi = f1_score(yb, b2, average='micro', zero_division=0) * 100.0
    ma = f1_score(yb, b2, average='macro', zero_division=0) * 100.0
    mm = (y.sum(axis=-1) >= 2)
    if mm.any():
        pm, ym = b2[mm], yb[mm]
        tp_s = (pm & ym).sum(axis=-1).astype(np.float64)
        den = pm.sum(axis=-1).astype(np.float64) + ym.sum(axis=-1).astype(np.float64)
        mu = float(np.mean(np.where(den > 0, 2.0 * tp_s / den, 0.0)) * 100.0)
    else:
        mu = 0.0
    kp = b2.sum(axis=-1).astype(np.float64)
    kt = (b2 & yb).sum(axis=-1).astype(np.float64)
    tp = float((kt * (kt - 1.0) / 2.0).sum())
    fp = float((kp * (kp - 1.0) / 2.0).sum()) - tp
    lbl_fp = float((b2 & ~yb).sum())
    return mi, ma, mu, tp, fp, lbl_fp


def independent_numpy_boot(b_list, y_list, g_list):
    """Pure-NumPy 2,000-resample grouped bootstrap (ZERO st.boot calls) returning dict of [2001] arrays for ALL-cell mean."""
    draw_cache = {}
    def get_draw(g_key, g):
        if g_key not in draw_cache:
            _, idx = np.unique(g, return_inverse=True)
            G = int(idx.max()) + 1
            r = np.random.default_rng(126)
            ws = np.stack([np.bincount(i, minlength=G) for i in r.integers(G, size=(2000, G))]).astype(np.float64)
            draw_cache[g_key] = (idx, ws)
        return draw_cache[g_key]

    out = {m: [] for m in ('Micro', 'Macro', 'TruePairs', 'FalsePairs')}
    for b, y, (g_key, g) in zip(b_list, y_list, g_list):
        idx, ws = get_draw(g_key, g)
        G = ws.shape[1]
        S, C, N, L = b.shape
        yb = (y == 1)[None, None, :, :]
        tp = (b & yb).astype(np.float64)
        pr = b.astype(np.float64)
        yt = yb.astype(np.float64).repeat(S, axis=0).repeat(C, axis=1)
        kp = pr.sum(axis=-1)
        kt = tp.sum(axis=-1)
        tpair = kt * (kt - 1.0) / 2.0
        fpair = kp * (kp - 1.0) / 2.0 - tpair

        tp_g = np.zeros((G, S, C, L)); pr_g = np.zeros((G, S, C, L)); yt_g = np.zeros((G, S, C, L))
        tpair_g = np.zeros((G, S, C)); fpair_g = np.zeros((G, S, C))
        np.add.at(tp_g, idx, tp.transpose(2, 0, 1, 3))
        np.add.at(pr_g, idx, pr.transpose(2, 0, 1, 3))
        np.add.at(yt_g, idx, yt.transpose(2, 0, 1, 3))
        np.add.at(tpair_g, idx, tpair.transpose(2, 0, 1))
        np.add.at(fpair_g, idx, fpair.transpose(2, 0, 1))

        W = np.vstack([np.ones((1, G)), ws])  # [2001, G]
        TP = (W @ tp_g.reshape(G, -1)).reshape(2001, S, C, L)
        PR = (W @ pr_g.reshape(G, -1)).reshape(2001, S, C, L)
        YT = (W @ yt_g.reshape(G, -1)).reshape(2001, S, C, L)
        den_c = PR + YT
        ma = (np.where(den_c > 0, 2 * TP / den_c, 0.0).mean(axis=-1) * 100.0).mean(axis=(1, 2))
        tp_s, pr_s, yt_s = TP.sum(axis=-1), PR.sum(axis=-1), YT.sum(axis=-1)
        mi = (np.where(pr_s + yt_s > 0, 2 * tp_s / (pr_s + yt_s), 0.0) * 100.0).mean(axis=(1, 2))
        tpp = (W @ tpair_g.reshape(G, -1)).reshape(2001, S, C).mean(axis=(1, 2))
        fpp = (W @ fpair_g.reshape(G, -1)).reshape(2001, S, C).mean(axis=(1, 2))
        out['Micro'].append(mi); out['Macro'].append(ma); out['TruePairs'].append(tpp); out['FalsePairs'].append(fpp)
    return {m: np.mean(v, axis=0) for m, v in out.items()}


def main():
    t0 = time.time()
    verify_lock_strict()

    all_cfgs = json.loads((DIR / 'all_valid_configs.json').read_text())
    bud_cfgs = json.loads((DIR / 'b10_budget_valid_configs.json').read_text())
    uni_cfgs = json.loads((UNI_DIR / 'full_valid_configs.json').read_text())
    p3_cfgs = json.loads((P3_DIR / 'calibration_configs.json').read_text())

    # Record ALL test inputs into test_input_manifest.csv
    test_inputs = [
        (ROOT / 'mo_test.npz', 'MOSEI_test_labels_groups'),
        (ROOT / 'utt_test.npz', 'M3ED_test_labels_groups'),
    ]
    for proto in ('MOSEI_U', 'MOSEI_A', 'M3ED'):
        for s in SEEDS:
            if proto == 'M3ED':
                test_inputs.append((P1_DIR / f'part2_m3ed_m2/P1_SharedRaw_s{s}_test.npz', f'M2_B1_{proto}_s{s}'))
            else:
                test_inputs.append((P2_DIR / 'models' / proto / f'B1_s{s}_test.npz', f'M2_B1_{proto}_s{s}'))
            test_inputs.append((P2_DIR / 'models' / proto / f'B4_s{s}_test.npz', f'M2_B4_{proto}_s{s}'))
            test_inputs.append((P3_DIR / 'models' / proto / f'B10_s{s}_test.npz', f'M2_B10_{proto}_s{s}'))
    for cell, sp in M1_MATCHED_SPECS.items():
        for kind in ('mean', 'random'):
            if sp[kind] is not None:
                for s in SEEDS:
                    test_inputs.append((sp[kind] / f's{s}_test.npz', f'M1_{kind}_{cell}_s{s}'))
    for ek, sp in EXT_SPECS.items():
        test_inputs.append((sp['dir'] / 'base_test.npz', f'Ext_{ek}_{sp["identity"]}_base'))
        for s in SEEDS:
            test_inputs.append((sp['dir'] / f's{s}_test.npz', f'Ext_{ek}_{sp["identity"]}_M1_s{s}'))
    ti_rows = []
    for fp, ident in test_inputs:
        assert fp.is_file(), f'Missing test input: {fp}'
        ti_rows.append(dict(rel_path=str(fp.relative_to(ROOT)), size_bytes=fp.stat().st_size, sha256=sha256_file(fp), model_identity=ident))
    write_csv(DIR / 'test_input_manifest.csv', ti_rows)

    mo_te = np.load(ROOT / 'mo_test.npz', allow_pickle=True)
    u_te = np.load(ROOT / 'utt_test.npz', allow_pickle=True)
    y_by_proto = {'MOSEI_U': mo_te['y'].astype(int), 'MOSEI_A': mo_te['y'].astype(int), 'M3ED': u_te['y'].astype(int)}
    g_by_proto = {'MOSEI_U': ('MO', mo_te['g']), 'MOSEI_A': ('MO', mo_te['g']), 'M3ED': ('M3', u_te['g'])}
    draw_mo = st.draw(mo_te['g'], False)
    draw_m3 = st.draw(u_te['g'], False)
    GROUPS = {'ALL_9': ALL_CELLS, 'MOSEI_6': ALL_CELLS[:6], 'MOSEI_U_3': ALL_CELLS[:3], 'MOSEI_A_3': ALL_CELLS[3:6], 'M3ED_3': ALL_CELLS[6:]}

    all_holm_rows = []

    # =========================================================================
    # P0-1: Standalone B10 Strong Baseline (S0..S8)
    # =========================================================================
    print('\n=== P0-1: Standalone B10 Strong Baseline ===', flush=True)
    p01_boot = {}
    p01_preds = {}
    p01_probs = {}
    p01_cell_rows = []

    # Cache standalone B10 per protocol (explicitly 3 shared protocol models!)
    b10_te_by_proto = {p: load_archived_m2_split(p, 'B10', 'test', None) for p in ('MOSEI_U', 'MOSEI_A', 'M3ED')}
    b10_s2_boot_proto = {}
    b10_s3_boot_proto = {}
    b10_s3_b_proto = {}
    for proto in ('MOSEI_U', 'MOSEI_A', 'M3ED'):
        y_te = y_by_proto[proto]
        draw = draw_m3 if proto == 'M3ED' else draw_mo
        pcfg = all_cfgs['p0_1_standalone_b10'][proto]
        pi_tr = np.asarray(pcfg['pi_train'], dtype=np.float64)
        mu_b10 = np.asarray(pcfg['mu_b10'], dtype=np.float64)
        prior_p = np.log(np.clip(pi_tr, 1e-6, 1 - 1e-6) / (1.0 - np.clip(pi_tr, 1e-6, 1 - 1e-6)))
        pm = b10_te_by_proto[proto]
        b_s2 = pm > 0.25
        b_s3, sc_s3 = apply_c4_srr(pm, pi_tr, mu_b10, prior_p, 0.5, 0.1, 0.15)
        b10_s2_boot_proto[proto] = boot_full(b_s2, y_te, pm, draw)
        b10_s3_boot_proto[proto] = boot_full(b_s3, y_te, pm, draw, p_cal=sigmoid_np(sc_s3))
        b10_s3_b_proto[proto] = b_s3

    for cell in ALL_CELLS:
        proto = PROTO_FOR_CELL[cell]
        y_te = y_by_proto[proto]
        draw = draw_m3 if proto == 'M3ED' else draw_mo
        uc = uni_cfgs[cell]
        prior = np.asarray(uc['prior_n2'], dtype=np.float64)
        pi_tr = np.asarray(uc['pi_train'], dtype=np.float64)

        core_te, knn_te, p_p0_m2 = load_p0_m1_m2_test(cell)
        p_b10 = b10_te_by_proto[proto]
        c0_te = load_c0_split(cell, 'test', y_te)

        # P0+D2 (S8)
        cfg_p0 = p3_cfgs[cell]['A0_P0']
        _, p_p0_f = st.fuse((core_te, knn_te, p_p0_m2), cfg_p0['lam'], cfg_p0['w'])
        b_s8 = st.rank(st.logit(p_p0_f) - float(cfg_p0['alpha']) * prior,
                       (p_p0_f > np.asarray(cfg_p0['cuts'])[:, :, None, None]).sum(-1))

        pb_m1, _ = st.fuse((core_te, knn_te, p_b10), uc['lam'], [0.0, 0.0, 0.0])
        w_m1 = np.asarray(uc['w_m1_b10'], dtype=np.float32)[:, None, None, None]
        pf_s4 = (1.0 - w_m1) * pb_m1 + w_m1 * p_b10
        w_c0 = np.asarray(uc['w_c0_b10'], dtype=np.float32)[:, None, None, None]
        pf_s5 = (1.0 - w_c0) * c0_te + w_c0 * p_b10

        b_s0 = c0_te > 0.25
        b_s1 = pb_m1 > 0.25
        b_s2 = p_b10 > 0.25
        b_s3 = b10_s3_b_proto[proto]
        b_s4 = pf_s4 > 0.25
        b_s5, sc_s5 = apply_c4_srr(pf_s5, pi_tr, np.asarray(uc['mu_c0_b10']), prior, 0.5, 0.1, 0.15)
        b_s6, sc_s6 = apply_c4_srr(pf_s4, pi_tr, np.asarray(uc['mu_m1_b10']), prior, 0.5, 0.1, 0.15)
        b_s7 = apply_native_alpha(pf_s4, prior, float(uc['alpha_n2']))

        p01_boot[(cell, 'S0_C0')]            = boot_full(b_s0, y_te, c0_te, draw)
        p01_boot[(cell, 'S1_OrigM1')]        = boot_full(b_s1, y_te, pb_m1, draw)
        p01_boot[(cell, 'S2_B10_025')]       = b10_s2_boot_proto[proto]
        p01_boot[(cell, 'S3_B10_srr15')]     = b10_s3_boot_proto[proto]
        p01_boot[(cell, 'S4_M1_B10_025')]    = boot_full(b_s4, y_te, pf_s4, draw)
        p01_boot[(cell, 'S5_C0_B10_srr15')]  = boot_full(b_s5, y_te, pf_s5, draw, p_cal=sigmoid_np(sc_s5))
        p01_boot[(cell, 'S6_M1_B10_srr15')]  = boot_full(b_s6, y_te, pf_s4, draw, p_cal=sigmoid_np(sc_s6))
        p01_boot[(cell, 'S7_M1_B10_N2')]     = boot_full(b_s7, y_te, pf_s4, draw)
        p01_boot[(cell, 'S8_P0_D2')]         = boot_full(b_s8, y_te, p_p0_f, draw)

        p01_preds[(cell, 'S3_B10_srr15')] = b_s3
        p01_preds[(cell, 'S6_M1_B10_srr15')] = b_s6
        p01_preds[(cell, 'S5_C0_B10_srr15')] = b_s5
        p01_probs[(cell, 'S3_B10_srr15')] = p_b10
        p01_probs[(cell, 'S6_M1_B10_srr15')] = pf_s4

        for arm in ('S0_C0', 'S1_OrigM1', 'S2_B10_025', 'S3_B10_srr15', 'S4_M1_B10_025', 'S5_C0_B10_srr15', 'S6_M1_B10_srr15', 'S7_M1_B10_N2', 'S8_P0_D2'):
            bd = p01_boot[(cell, arm)]
            p01_cell_rows.append(dict(cell=cell, proto=proto, arm=arm, **{m: round(float(bd[m][0]), 4) for m in METRICS_FULL}, mAP_cal=round(float(bd['mAP_cal'][0]), 4)))

    write_csv(DIR / 'standalone_b10_per_cell.csv', p01_cell_rows)

    p01_sum_rows = []
    for gname, gcells in GROUPS.items():
        for arm in ('S0_C0', 'S1_OrigM1', 'S2_B10_025', 'S3_B10_srr15', 'S4_M1_B10_025', 'S5_C0_B10_srr15', 'S6_M1_B10_srr15', 'S7_M1_B10_N2', 'S8_P0_D2'):
            r = dict(group=gname, arm=arm, note=('shared_3_protocol_models' if arm in ('S2_B10_025', 'S3_B10_srr15') else ''))
            for m in METRICS_FULL:
                r[m] = round(float(np.mean([p01_boot[(c_, arm)][m][0] for c_ in gcells])), 4)
            r['mAP_cal'] = round(float(np.mean([p01_boot[(c_, arm)]['mAP_cal'][0] for c_ in gcells])), 4)
            p01_sum_rows.append(r)
    write_csv(DIR / 'standalone_b10_summary.csv', p01_sum_rows)

    P01_CONTRASTS = [
        ('S6_vs_S3', 'S6_M1_B10_srr15', 'S3_B10_srr15'),
        ('S6_vs_S5', 'S6_M1_B10_srr15', 'S5_C0_B10_srr15'),
        ('S6_vs_S4', 'S6_M1_B10_srr15', 'S4_M1_B10_025'),
        ('S4_vs_S2', 'S4_M1_B10_025',   'S2_B10_025'),
        ('S3_vs_S2', 'S3_B10_srr15',    'S2_B10_025'),
        ('S6_vs_S0', 'S6_M1_B10_srr15', 'S0_C0'),
        ('S6_vs_S8', 'S6_M1_B10_srr15', 'S8_P0_D2'),
    ]
    p01_pair_rows = []
    famA_raw = []
    for gname, gcells in GROUPS.items():
        for cname, kn, kr in P01_CONTRASTS:
            for m in METRICS_FULL:
                vn = np.mean([p01_boot[(c_, kn)][m] for c_ in gcells], axis=0)
                vr = np.mean([p01_boot[(c_, kr)][m] for c_ in gcells], axis=0)
                row = paired_summary_row(dict(group=gname, contrast=cname, metric=m), vn, vr)
                p01_pair_rows.append(row)
                if gname == 'ALL_9' and m in CORE6:
                    famA_raw.append(dict(family='Family_A_Standalone_B10', **row))
    write_csv(DIR / 'standalone_b10_paired_bootstrap.csv', p01_pair_rows)
    all_holm_rows.extend(apply_holm_family(famA_raw))

    # P0-1 Per-condition + Text-Present vs Text-Absent
    cond_rows = []
    for gname, gcells in GROUPS.items():
        for subset_name, c_idxs in [(cn, [ci]) for ci, cn in enumerate(CONDS)] + [('Text_Present', [0, 1, 3]), ('Text_Absent', [2, 4, 5])]:
            for arm in ('S3_B10_srr15', 'S6_M1_B10_srr15'):
                vals = [metrics_2d_exact(p01_preds[(c_, arm)][s, ci], y_by_proto[PROTO_FOR_CELL[c_]])
                        for c_ in gcells for s in range(3) for ci in c_idxs]
                arr = np.mean(vals, axis=0)
                cond_rows.append(dict(group=gname, condition=subset_name, arm=arm,
                                      Micro=round(arr[0], 3), Macro=round(arr[1], 3), Multi=round(arr[2], 3),
                                      TruePairs=round(arr[3], 1), FalsePairs=round(arr[4], 1), FP=round(arr[5], 1)))
    write_csv(DIR / 'standalone_b10_by_condition.csv', cond_rows)

    # P0-1 Per-class Precision, Recall, F1, AP (S3 vs S6)
    cls_rows = []
    for proto, gcells, cnames in [('MOSEI_U', ALL_CELLS[:3], MOSEI_CLASSES), ('MOSEI_A', ALL_CELLS[3:6], MOSEI_CLASSES), ('M3ED', ALL_CELLS[6:], M3ED_CLASSES)]:
        y_te = y_by_proto[proto]
        s3_cls = per_class_prfa(p01_preds[(gcells[0], 'S3_B10_srr15')], p01_probs[(gcells[0], 'S3_B10_srr15')], y_te, cnames)
        s6_by_cell = [per_class_prfa(p01_preds[(c_, 'S6_M1_B10_srr15')], p01_probs[(c_, 'S6_M1_B10_srr15')], y_te, cnames) for c_ in gcells]
        for li, cname in enumerate(cnames):
            _, p3, r3, f3, a3 = s3_cls[li]
            p6 = float(np.mean([x[li][1] for x in s6_by_cell]))
            r6 = float(np.mean([x[li][2] for x in s6_by_cell]))
            f6 = float(np.mean([x[li][3] for x in s6_by_cell]))
            a6 = float(np.mean([x[li][4] for x in s6_by_cell]))
            cls_rows.append(dict(
                proto=proto, emotion=cname,
                S3_Prec=round(p3, 2), S3_Rec=round(r3, 2), S3_F1=round(f3, 2), S3_AP=round(a3, 2),
                S6_Prec=round(p6, 2), S6_Rec=round(r6, 2), S6_F1=round(f6, 2), S6_AP=round(a6, 2),
                dPrec=round(p6 - p3, 2), dRec=round(r6 - r3, 2), dF1=round(f6 - f3, 2), dAP=round(a6 - a3, 2),
            ))
    write_csv(DIR / 'standalone_b10_per_class.csv', cls_rows)

    # P0-1 Efficiency comparison (strictly separating GPU E2E from CPU decode!)
    cpu_lat = json.loads((UNI_DIR / 'latency_batch_and_single_us.json').read_text())
    eff_rows = [
        dict(system='Standalone_B10_M2_Only', proto='MOSEI_U_A_LDDU', trainable_params=182098, total_params=182098, retrieval_bank_MiB=0.0,
             gpu_fwd_B1_ms=1.43, gpu_fwd_B64_ms=1.52, cpu_decode_srr15_online_us=cpu_lat['C4_srr15']['single_sample_online_mean_us'],
             cpu_decode_srr15_batch_us=cpu_lat['C4_srr15']['batch_amortized_mean_us'], path_note='GPU M2_Hist_Fwd (RTX5090, b10_operating_point_audit) + separate CPU C4_srr15 decode'),
        dict(system='Standalone_B10_M2_Only', proto='M3ED_LDDU', trainable_params=343317, total_params=343317, retrieval_bank_MiB=0.0,
             gpu_fwd_B1_ms=1.37, gpu_fwd_B64_ms=1.52, cpu_decode_srr15_online_us=cpu_lat['C4_srr15']['single_sample_online_mean_us'],
             cpu_decode_srr15_batch_us=cpu_lat['C4_srr15']['batch_amortized_mean_us'], path_note='GPU M2_Hist_Fwd (RTX5090) + separate CPU C4_srr15 decode'),
        dict(system='Full_OrigM1_B10_C4srr15', proto='MOSEI_U_LDDU', trainable_params=1834911, total_params=8007910, retrieval_bank_MiB=153.711,
             gpu_fwd_B1_ms=15.23, gpu_fwd_B64_ms=16.87, cpu_decode_srr15_online_us=cpu_lat['C4_srr15']['single_sample_online_mean_us'],
             cpu_decode_srr15_batch_us=cpu_lat['C4_srr15']['batch_amortized_mean_us'], path_note='GPU EndToEnd_Online (Backbone+M1+M2+N2 on RTX5090) + separate CPU C4_srr15 decode (+16.5us vs N2)'),
        dict(system='Full_OrigM1_B10_C4srr15', proto='MOSEI_A_LDDU', trainable_params=1834911, total_params=7921618, retrieval_bank_MiB=153.711,
             gpu_fwd_B1_ms=15.18, gpu_fwd_B64_ms=15.77, cpu_decode_srr15_online_us=cpu_lat['C4_srr15']['single_sample_online_mean_us'],
             cpu_decode_srr15_batch_us=cpu_lat['C4_srr15']['batch_amortized_mean_us'], path_note='GPU EndToEnd_Online (RTX5090) + separate CPU C4_srr15 decode'),
        dict(system='Full_OrigM1_B10_C4srr15', proto='M3ED_LDDU', trainable_params=2094948, total_params=8605035, retrieval_bank_MiB=189.758,
             gpu_fwd_B1_ms=13.71, gpu_fwd_B64_ms=15.42, cpu_decode_srr15_online_us=cpu_lat['C4_srr15']['single_sample_online_mean_us'],
             cpu_decode_srr15_batch_us=cpu_lat['C4_srr15']['batch_amortized_mean_us'], path_note='GPU EndToEnd_Online (RTX5090) + separate CPU C4_srr15 decode'),
    ]
    write_csv(DIR / 'standalone_b10_efficiency.csv', eff_rows)

    s3_a9 = [r for r in p01_sum_rows if r['group'] == 'ALL_9' and r['arm'] == 'S3_B10_srr15'][0]
    s6_a9 = [r for r in p01_sum_rows if r['group'] == 'ALL_9' and r['arm'] == 'S6_M1_B10_srr15'][0]
    print(f"  [P0-1 ALL-9] S3 (B10+srr15): Mi={s3_a9['Micro']:.3f} Ma={s3_a9['Macro']:.3f} mAP={s3_a9['mAP']:.3f} Mu={s3_a9['Multi']:.3f} TP={s3_a9['TruePairs']:.1f} FP={s3_a9['FalsePairs']:.1f}", flush=True)
    print(f"  [P0-1 ALL-9] S6 (Full)     : Mi={s6_a9['Micro']:.3f} Ma={s6_a9['Macro']:.3f} mAP={s6_a9['mAP']:.3f} Mu={s6_a9['Multi']:.3f} TP={s6_a9['TruePairs']:.1f} FP={s6_a9['FalsePairs']:.1f}", flush=True)

    # =========================================================================
    # P0-2: B1 / B4 / B10 Equal-Budget under C4_srr15 (T0..T8)
    # =========================================================================
    print('\n=== P0-2: B1 / B4 / B10 Equal-Budget under C4_srr15 ===', flush=True)
    p02_boot = {}
    p02_preds_t0 = {}
    p02_preds_t1 = {}
    p02_preds_t3 = {}
    native_rows, eq_fpp_rows, eq_fp_rows, eq_pc_rows, bud_gen_rows = [], [], [], [], []

    for cell in ALL_CELLS:
        proto = PROTO_FOR_CELL[cell]
        y_te = y_by_proto[proto]
        yb = (y_te > 0)
        draw = draw_m3 if proto == 'M3ED' else draw_mo
        uc = uni_cfgs[cell]
        prior = np.asarray(uc['prior_n2'], dtype=np.float64)
        pi_tr = np.asarray(uc['pi_train'], dtype=np.float64)

        core_te, knn_te, _ = load_p0_m1_m2_test(cell)
        pb_m1, _ = st.fuse((core_te, knn_te, core_te), uc['lam'], [0.0, 0.0, 0.0])

        l_cfg = all_cfgs['p0_2_b1_b4_b10'][cell]
        b_cfg = bud_cfgs[cell]

        pf_te = {}
        for lname in ('B1', 'B4', 'B10'):
            pm_te = load_archived_m2_split(proto, lname, 'test', None)
            w_arr = np.asarray(l_cfg[lname]['w'], dtype=np.float32)[:, None, None, None]
            pf_te[lname] = (1.0 - w_arr) * pb_m1 + w_arr * pm_te

        b_t0, sc_t0 = apply_c4_srr(pf_te['B10'], pi_tr, np.asarray(l_cfg['B10']['mu']), prior, 0.5, 0.1, 0.15)
        b_t1, sc_t1 = apply_c4_srr(pf_te['B1'],  pi_tr, np.asarray(l_cfg['B1']['mu']),  prior, 0.5, 0.1, 0.15)
        b_t2, sc_t2 = apply_c4_srr(pf_te['B4'],  pi_tr, np.asarray(l_cfg['B4']['mu']),  prior, 0.5, 0.1, 0.15)

        b_t3, _ = apply_c4_srr(pf_te['B1'], pi_tr, np.asarray(l_cfg['B1']['mu']), prior, 0.5, 0.1, 0.15, thr_logit=np.asarray(b_cfg['B1']['falsepairs']['thrs'])[:, :, None, None])
        b_t4, _ = apply_c4_srr(pf_te['B4'], pi_tr, np.asarray(l_cfg['B4']['mu']), prior, 0.5, 0.1, 0.15, thr_logit=np.asarray(b_cfg['B4']['falsepairs']['thrs'])[:, :, None, None])
        b_t5, _ = apply_c4_srr(pf_te['B1'], pi_tr, np.asarray(l_cfg['B1']['mu']), prior, 0.5, 0.1, 0.15, thr_logit=np.asarray(b_cfg['B1']['fp']['thrs'])[:, :, None, None])
        b_t6, _ = apply_c4_srr(pf_te['B4'], pi_tr, np.asarray(l_cfg['B4']['mu']), prior, 0.5, 0.1, 0.15, thr_logit=np.asarray(b_cfg['B4']['fp']['thrs'])[:, :, None, None])
        b_t7, _ = apply_c4_srr(pf_te['B1'], pi_tr, np.asarray(l_cfg['B1']['mu']), prior, 0.5, 0.1, 0.15, thr_logit=np.asarray(b_cfg['B1']['predcount']['thrs'])[:, :, None, None])
        b_t8, _ = apply_c4_srr(pf_te['B4'], pi_tr, np.asarray(l_cfg['B4']['mu']), prior, 0.5, 0.1, 0.15, thr_logit=np.asarray(b_cfg['B4']['predcount']['thrs'])[:, :, None, None])

        p02_preds_t0[cell] = b_t0
        p02_preds_t1[cell] = b_t1
        p02_preds_t3[cell] = b_t3

        t_map = [
            ('T0_B10_Native', b_t0, pf_te['B10'], sigmoid_np(sc_t0), native_rows),
            ('T1_B1_Native',  b_t1, pf_te['B1'],  sigmoid_np(sc_t1), native_rows),
            ('T2_B4_Native',  b_t2, pf_te['B4'],  sigmoid_np(sc_t2), native_rows),
            ('T3_B1_EqFPair', b_t3, pf_te['B1'],  None,              eq_fpp_rows),
            ('T4_B4_EqFPair', b_t4, pf_te['B4'],  None,              eq_fpp_rows),
            ('T5_B1_EqFP',    b_t5, pf_te['B1'],  None,              eq_fp_rows),
            ('T6_B4_EqFP',    b_t6, pf_te['B4'],  None,              eq_fp_rows),
            ('T7_B1_EqCount', b_t7, pf_te['B1'],  None,              eq_pc_rows),
            ('T8_B4_EqCount', b_t8, pf_te['B4'],  None,              eq_pc_rows),
        ]
        for arm, b, pf, pcal, target_list in t_map:
            bd = boot_full(b, y_te, pf, draw, p_cal=pcal)
            p02_boot[(cell, arm)] = bd
            target_list.append(dict(cell=cell, proto=proto, arm=arm, **{m: round(float(bd[m][0]), 4) for m in METRICS_FULL}))

        # Budget generalization audit (valid vs test actual cost & drift)
        for lname, btype, b_cand in [('B1', 'falsepairs', b_t3), ('B4', 'falsepairs', b_t4),
                                     ('B1', 'fp', b_t5),         ('B4', 'fp', b_t6),
                                     ('B1', 'predcount', b_t7),  ('B4', 'predcount', b_t8)]:
            te_tgt = float(np.mean([post_rerank_cost(b_t0[s, ci], yb, btype) for s in range(3) for ci in range(6)]))
            te_act = float(np.mean([post_rerank_cost(b_cand[s, ci], yb, btype) for s in range(3) for ci in range(6)]))
            bc = b_cfg[lname][btype]
            bud_gen_rows.append(dict(
                cell=cell, proto=proto, loss=lname, budget_type=btype,
                n_extra_thresholds=18,
                valid_target=bc['valid_target_mean'], valid_actual=bc['valid_actual_mean'], valid_resid=bc['valid_residual_mean'],
                test_target_ref=round(te_tgt, 2), test_actual=round(te_act, 2),
                test_drift=round(te_act - te_tgt, 2), test_drift_pct=round(100.0 * (te_act - te_tgt) / max(1e-9, te_tgt), 2),
            ))

    write_csv(DIR / 'b10_loss_native.csv', native_rows)
    write_csv(DIR / 'b10_equal_falsepairs.csv', eq_fpp_rows)
    write_csv(DIR / 'b10_equal_fp.csv', eq_fp_rows)
    write_csv(DIR / 'b10_equal_predcount.csv', eq_pc_rows)
    write_csv(DIR / 'b10_budget_generalization.csv', bud_gen_rows)

    P02_CONTRASTS = [
        ('T0_vs_T1', 'T0_B10_Native', 'T1_B1_Native'),
        ('T0_vs_T2', 'T0_B10_Native', 'T2_B4_Native'),
        ('T0_vs_T3', 'T0_B10_Native', 'T3_B1_EqFPair'),
        ('T0_vs_T4', 'T0_B10_Native', 'T4_B4_EqFPair'),
        ('T0_vs_T5', 'T0_B10_Native', 'T5_B1_EqFP'),
        ('T0_vs_T6', 'T0_B10_Native', 'T6_B4_EqFP'),
        ('T0_vs_T7', 'T0_B10_Native', 'T7_B1_EqCount'),
        ('T0_vs_T8', 'T0_B10_Native', 'T8_B4_EqCount'),
    ]
    p02_pair_rows = []
    famB_raw = []
    for gname, gcells in GROUPS.items():
        for cname, kn, kr in P02_CONTRASTS:
            for m in METRICS_FULL:
                vn = np.mean([p02_boot[(c_, kn)][m] for c_ in gcells], axis=0)
                vr = np.mean([p02_boot[(c_, kr)][m] for c_ in gcells], axis=0)
                row = paired_summary_row(dict(group=gname, contrast=cname, metric=m), vn, vr)
                p02_pair_rows.append(row)
                if gname == 'ALL_9' and m in CORE6:
                    famB_raw.append(dict(family='Family_B_B10_Budget', **row))
    write_csv(DIR / 'b10_budget_paired_bootstrap.csv', p02_pair_rows)
    all_holm_rows.extend(apply_holm_family(famB_raw))

    for cname in ('T0_vs_T1', 'T0_vs_T2', 'T0_vs_T3', 'T0_vs_T4', 'T0_vs_T5', 'T0_vs_T7'):
        sub = {r['metric']: r for r in p02_pair_rows if r['group'] == 'ALL_9' and r['contrast'] == cname}
        print(f"  [P0-2 ALL-9 {cname}] Mi={sub['Micro']['delta']:+.3f}{'*' if sub['Micro']['sig_raw'] else ''} "
              f"Ma={sub['Macro']['delta']:+.3f}{'*' if sub['Macro']['sig_raw'] else ''} "
              f"Mu={sub['Multi']['delta']:+.3f}{'*' if sub['Multi']['sig_raw'] else ''} "
              f"TP={sub['TruePairs']['delta']:+.1f}{'*' if sub['TruePairs']['sig_raw'] else ''} "
              f"FP={sub['FalsePairs']['delta']:+.1f}{'*' if sub['FalsePairs']['sig_raw'] else ''}", flush=True)

    # =========================================================================
    # P0-3: M1 Core Mechanism Fair Ablation (Matched Training vs Partial/Inference)
    # =========================================================================
    print('\n=== P0-3: M1 Core Mechanism Fair Ablation ===', flush=True)
    m1_matched_rows = []
    m1_inf_rows = []
    m1_pair_rows = []
    m1_fact_rows = []
    famC_raw = []
    m1_boot_all = {}
    m1_r3_r1_utailor_preds = {}

    for cell in ALL_CELLS:
        proto = PROTO_FOR_CELL[cell]
        y_te = y_by_proto[proto]
        draw = draw_m3 if proto == 'M3ED' else draw_mo
        uc = uni_cfgs[cell]
        prior = np.asarray(uc['prior_n2'], dtype=np.float64)
        pi_tr = np.asarray(uc['pi_train'], dtype=np.float64)
        core_te, knn_te, _ = load_p0_m1_m2_test(cell)
        p_b10 = b10_te_by_proto[proto]
        c0_te = load_c0_split(cell, 'test', y_te)
        ms = M1_MATCHED_SPECS.get(cell, {})
        v_cfgs = all_cfgs['p0_3_m1_mech'][cell]

        # Build available M1 variant base probabilities (Tier 1)
        m1_variants = {
            'R0_C0': c0_te,
            'R3_CCA_noVote': core_te,
            'R5_CCA_Vote': st.fuse((core_te, knn_te, p_b10), uc['lam'], [0.0, 0.0, 0.0])[0],
        }
        if ms.get('mean') is not None:
            m_core = np.stack([np.load(ms['mean'] / f's{s}_test.npz')['core'][:6] for s in SEEDS]).astype(np.float32)
            m1_variants['R1_Mean_noVote'] = m_core
            m1_variants['R4_Mean_Vote'] = st.fuse((m_core, knn_te, p_b10), v_cfgs['R4_Mean_Vote']['lam'], [0.0, 0.0, 0.0])[0]
        if ms.get('random') is not None:
            r_core = np.stack([np.load(ms['random'] / f's{s}_test.npz')['core'][:6] for s in SEEDS]).astype(np.float32)
            m1_variants['R2_Random_noVote'] = r_core

        is_matched = ms.get('mean') is not None
        w_r5 = np.asarray(v_cfgs['R5_CCA_Vote']['w'], dtype=np.float32)[:, None, None, None]
        mu_r5 = np.asarray(v_cfgs['R5_CCA_Vote']['mu'], dtype=np.float64)

        for vname, p_m1 in m1_variants.items():
            # Tier 1: M1 standalone @0.25
            bd_t1 = boot_full(p_m1 > 0.25, y_te, p_m1, draw)
            m1_boot_all[(cell, 'Tier1_M1_025', vname)] = bd_t1

            # Tier 2: M1 + B10 @0.25 (independent w)
            w_ind = np.asarray(v_cfgs[vname]['w'], dtype=np.float32)[:, None, None, None]
            pf_ind = (1.0 - w_ind) * p_m1 + w_ind * p_b10
            bd_t2 = boot_full(pf_ind > 0.25, y_te, pf_ind, draw)
            m1_boot_all[(cell, 'Tier2_B10_025', vname)] = bd_t2

            # Tier 3: M1 + B10 + C4_srr15 (independent w & mu)
            mu_ind = np.asarray(v_cfgs[vname]['mu'], dtype=np.float64)
            b_t3, sc_t3 = apply_c4_srr(pf_ind, pi_tr, mu_ind, prior, 0.5, 0.1, 0.15)
            bd_t3 = boot_full(b_t3, y_te, pf_ind, draw, p_cal=sigmoid_np(sc_t3))
            m1_boot_all[(cell, 'Tier3_B10_C4_srr15', vname)] = bd_t3

            if cell == 'mosei768_unaligned_tailor' and vname in ('R1_Mean_noVote', 'R3_CCA_noVote'):
                m1_r3_r1_utailor_preds[vname] = b_t3

            # Tier 3 Fixed-Config Sensitivity (using R5's w and mu)
            pf_fix = (1.0 - w_r5) * p_m1 + w_r5 * p_b10
            b_t3f, _ = apply_c4_srr(pf_fix, pi_tr, mu_r5, prior, 0.5, 0.1, 0.15)
            bd_t3f = boot_full(b_t3f, y_te, pf_fix, draw)
            m1_boot_all[(cell, 'Tier3_FixedCfg_Sens', vname)] = bd_t3f

            target_tbl = m1_matched_rows if is_matched else m1_inf_rows
            for tier, bd in [('Tier1_M1_025', bd_t1), ('Tier2_B10_025', bd_t2), ('Tier3_B10_C4_srr15', bd_t3), ('Tier3_FixedCfg_Sens', bd_t3f)]:
                target_tbl.append(dict(
                    cell=cell, proto=proto, tier=tier, variant=vname,
                    control_type=('matched_training' if is_matched else 'partial_no_matched_mean_random'),
                    **{m: round(float(bd[m][0]), 4) for m in CORE6},
                ))

        # Paired contrasts for matched cells + partial cells
        for tier in ('Tier1_M1_025', 'Tier2_B10_025', 'Tier3_B10_C4_srr15', 'Tier3_FixedCfg_Sens'):
            c_list = [('R5_vs_R3', 'R5_CCA_Vote', 'R3_CCA_noVote'), ('R5_vs_R0', 'R5_CCA_Vote', 'R0_C0')]
            if is_matched:
                c_list = [('R3_vs_R1', 'R3_CCA_noVote', 'R1_Mean_noVote'), ('R5_vs_R4', 'R5_CCA_Vote', 'R4_Mean_Vote')] + c_list
                if ms.get('random') is not None:
                    c_list.insert(1, ('R3_vs_R2', 'R3_CCA_noVote', 'R2_Random_noVote'))
            for cname, kn, kr in c_list:
                for m in CORE6:
                    row = paired_summary_row(
                        dict(cell=cell, proto=proto, tier=tier, contrast=cname, metric=m,
                             control_type=('matched_training' if is_matched else 'partial_only')),
                        m1_boot_all[(cell, tier, kn)][m], m1_boot_all[(cell, tier, kr)][m],
                    )
                    m1_pair_rows.append(row)
                    if is_matched and tier == 'Tier3_B10_C4_srr15':
                        famC_raw.append(dict(family='Family_C_M1_Mechanism', **row))

            # Exact 2x2 factorial effects (CCA main, Vote main, CCA x Vote interaction) for matched cells
            if is_matched:
                for m in CORE6:
                    r1 = m1_boot_all[(cell, tier, 'R1_Mean_noVote')][m]
                    r3 = m1_boot_all[(cell, tier, 'R3_CCA_noVote')][m]
                    r4 = m1_boot_all[(cell, tier, 'R4_Mean_Vote')][m]
                    r5 = m1_boot_all[(cell, tier, 'R5_CCA_Vote')][m]
                    for ename, vec in [
                        ('MainEffect_CCA',   0.5 * ((r3 - r1) + (r5 - r4))),
                        ('MainEffect_Vote',  0.5 * ((r4 - r1) + (r5 - r3))),
                        ('Interact_CCAxVote', (r5 - r4) - (r3 - r1)),
                    ]:
                        sd = summarize_boot_vec(vec)
                        m1_fact_rows.append(dict(
                            cell=cell, proto=proto, tier=tier, effect=ename, metric=m,
                            delta=round(sd['delta'], 4), lo=round(sd['lo'], 4), hi=round(sd['hi'], 4),
                            p_raw=round(sd['p_raw'], 6), sig_raw=bool(sd['sig']),
                        ))

    write_csv(DIR / 'm1_matched_training_ablation.csv', m1_matched_rows)
    write_csv(DIR / 'm1_inference_only_sensitivity.csv', m1_inf_rows)
    write_csv(DIR / 'm1_mechanism_paired_bootstrap.csv', m1_pair_rows)
    write_csv(DIR / 'm1_factorial_effects.csv', m1_fact_rows)
    all_holm_rows.extend(apply_holm_family(famC_raw))

    # Missing M1 matched-training controls table
    miss_rows = []
    for cell in ALL_CELLS:
        ms = M1_MATCHED_SPECS.get(cell, {})
        if ms.get('mean') is None:
            miss_rows.append(dict(cell=cell, missing_controls='R1_Mean_noVote, R2_Random_noVote, R4_Mean_Vote',
                                  min_runs_needed='2 variants x 3 seeds = 6 adapter runs', est_gpu_min='~15-20 min on RTX 5090',
                                  paper_value=('Medium (completes MOSEI-U 3/3)' if cell == 'mosei768_unaligned_carat' else 'Low (TAILOR already covers all 3 protocols + LDDU covers MOSEI-U)')))
        elif ms.get('random') is None:
            miss_rows.append(dict(cell=cell, missing_controls='R2_Random_noVote',
                                  min_runs_needed='1 variant x 3 seeds = 3 adapter runs', est_gpu_min='~10 min on RTX 5090',
                                  paper_value='Low (2x2 CCA x Vote already complete on LDDU MOSEI-U; R2 complete on all 3 TAILOR protocols)'))
    write_csv(DIR / 'm1_missing_controls.csv', miss_rows)

    for cell in ('mosei768_unaligned_tailor', 'mosei768_unaligned_lddu', 'mosei768_aligned_tailor', 'm3ed_tailor'):
        sub = {(r['contrast'], r['metric']): r for r in m1_pair_rows if r['cell'] == cell and r['tier'] == 'Tier3_B10_C4_srr15'}
        r31 = sub[('R3_vs_R1', 'Micro')]['delta'], sub[('R3_vs_R1', 'Macro')]['delta'], sub[('R3_vs_R1', 'mAP')]['delta']
        r54 = sub[('R5_vs_R4', 'Micro')]['delta'], sub[('R5_vs_R4', 'Macro')]['delta'], sub[('R5_vs_R4', 'mAP')]['delta']
        print(f"  [P0-3 Tier3 {cell:24s}] R3-R1: Mi={r31[0]:+.3f} Ma={r31[1]:+.3f} mAP={r31[2]:+.3f} | R5-R4: Mi={r54[0]:+.3f} Ma={r54[1]:+.3f} mAP={r54[2]:+.3f}", flush=True)

    # =========================================================================
    # P1-1: External 6-Cell Transfer Statistics (E0..E5)
    # =========================================================================
    print('\n=== P1-1: External 6-Cell Transfer Statistics ===', flush=True)
    ext_boot = {}
    ext_cell_rows = []
    ext_seed_rows = []
    merp_e4_preds, merp_e3_preds = [], []

    for ek, sp in EXT_SPECS.items():
        d = sp['dir']
        proto = sp['proto']
        y_te = y_by_proto[proto]
        draw = draw_m3 if proto == 'M3ED' else draw_mo
        ec = all_cfgs['p1_1_external'][ek]
        prior = np.asarray(ec['prior'], dtype=np.float64)
        pi_tr = np.asarray(ec['pi_train'], dtype=np.float64)
        lam = ec['lam']

        p_c0 = np.broadcast_to(np.load(d / 'base_test.npz')['p'][:6].astype(np.float32)[None], (3, 6, len(y_te), y_te.shape[1])).copy()
        core_te = np.stack([np.load(d / f's{s}_test.npz')['core'][:6] for s in SEEDS]).astype(np.float32)
        knn_te = np.stack([np.load(d / f's{s}_test.npz')['prior'][:6] for s in SEEDS]).astype(np.float32)
        p_m1, _ = st.fuse((core_te, knn_te, p_c0), lam, [0.0, 0.0, 0.0])
        p_b10 = b10_te_by_proto[proto]

        w_e2 = np.asarray(ec['w_e2'], dtype=np.float32)[:, None, None, None]
        pf_e2 = (1.0 - w_e2) * p_c0 + w_e2 * p_b10
        w_e4 = np.asarray(ec['w_e4'], dtype=np.float32)[:, None, None, None]
        pf_e4 = (1.0 - w_e4) * p_m1 + w_e4 * p_b10

        b_e0 = p_c0 > 0.25
        b_e1 = p_m1 > 0.25
        b_e2, sc_e2 = apply_c4_srr(pf_e2, pi_tr, np.asarray(ec['mu_e2']), prior, 0.5, 0.1, 0.15)
        b_e3 = pf_e4 > 0.25
        b_e4, sc_e4 = apply_c4_srr(pf_e4, pi_tr, np.asarray(ec['mu_e4']), prior, 0.5, 0.1, 0.15)
        b_e5 = apply_native_alpha(pf_e4, prior, float(ec['alpha_e5']))

        if sp['family'] == 'MERP-U2':
            merp_e4_preds.append((b_e4, y_te, g_by_proto[proto]))
            merp_e3_preds.append((b_e3, y_te, g_by_proto[proto]))

        earms = [
            ('E0_C0', b_e0, p_c0, None),
            ('E1_M1_025', b_e1, p_m1, None),
            ('E2_C0_B10_srr15', b_e2, pf_e2, sigmoid_np(sc_e2)),
            ('E3_M1_B10_025', b_e3, pf_e4, None),
            ('E4_M1_B10_srr15', b_e4, pf_e4, sigmoid_np(sc_e4)),
            ('E5_M1_B10_N2', b_e5, pf_e4, None),
        ]
        for arm, b, pf, pcal in earms:
            bd = boot_full(b, y_te, pf, draw, p_cal=pcal)
            ext_boot[(ek, arm)] = bd
            ext_cell_rows.append(dict(cell=ek, family=sp['family'], identity=sp['identity'], proto=proto, arm=arm,
                                      **{m: round(float(bd[m][0]), 4) for m in METRICS_FULL}, mAP_cal=round(float(bd['mAP_cal'][0]), 4)))
        # Per-seed stability for E4 vs E3 and E4 vs E0
        for s in range(3):
            v_e4 = np.mean([metrics_2d_exact(b_e4[s, ci], y_te) for ci in range(6)], axis=0)
            v_e3 = np.mean([metrics_2d_exact(b_e3[s, ci], y_te) for ci in range(6)], axis=0)
            v_e0 = np.mean([metrics_2d_exact(b_e0[s, ci], y_te) for ci in range(6)], axis=0)
            ext_seed_rows.append(dict(
                cell=ek, family=sp['family'], proto=proto, seed=s + 1,
                E4_Micro=round(v_e4[0], 3), E4_Macro=round(v_e4[1], 3),
                dE4_E3_Micro=round(v_e4[0] - v_e3[0], 3), dE4_E3_Macro=round(v_e4[1] - v_e3[1], 3),
                dE4_E0_Micro=round(v_e4[0] - v_e0[0], 3), dE4_E0_Macro=round(v_e4[1] - v_e0[1], 3),
            ))

    write_csv(DIR / 'external_transfer_per_cell.csv', ext_cell_rows)
    write_csv(DIR / 'external_transfer_seed_stability.csv', ext_seed_rows)

    EXT_GROUPS = {'MERP_3': ['merp_U', 'merp_A', 'merp_M'], 'RAMer_3': ['ram_U', 'ram_A', 'ram_M'], 'EXT_6_Supplement': list(EXT_SPECS.keys())}
    ext_sum_rows = []
    for gname, gcells in EXT_GROUPS.items():
        for arm in ('E0_C0', 'E1_M1_025', 'E2_C0_B10_srr15', 'E3_M1_B10_025', 'E4_M1_B10_srr15', 'E5_M1_B10_N2'):
            r = dict(group=gname, arm=arm)
            for m in METRICS_FULL:
                r[m] = round(float(np.mean([ext_boot[(c_, arm)][m][0] for c_ in gcells])), 4)
            ext_sum_rows.append(r)
    write_csv(DIR / 'external_transfer_summary.csv', ext_sum_rows)

    EXT_CONTRASTS = [
        ('E4_vs_E0', 'E4_M1_B10_srr15', 'E0_C0'),
        ('E4_vs_E2', 'E4_M1_B10_srr15', 'E2_C0_B10_srr15'),
        ('E4_vs_E3', 'E4_M1_B10_srr15', 'E3_M1_B10_025'),
        ('E4_vs_E5', 'E4_M1_B10_srr15', 'E5_M1_B10_N2'),
    ]
    ext_pair_rows = []
    famD_raw, famE_raw = [], []
    # Per-cell + grouped paired bootstrap
    for ek in EXT_SPECS:
        for cname, kn, kr in EXT_CONTRASTS:
            for m in METRICS_FULL:
                ext_pair_rows.append(paired_summary_row(dict(group=ek, contrast=cname, metric=m), ext_boot[(ek, kn)][m], ext_boot[(ek, kr)][m]))
    for gname, gcells in EXT_GROUPS.items():
        for cname, kn, kr in EXT_CONTRASTS:
            for m in METRICS_FULL:
                vn = np.mean([ext_boot[(c_, kn)][m] for c_ in gcells], axis=0)
                vr = np.mean([ext_boot[(c_, kr)][m] for c_ in gcells], axis=0)
                row = paired_summary_row(dict(group=gname, contrast=cname, metric=m), vn, vr)
                ext_pair_rows.append(row)
                if gname == 'MERP_3' and m in CORE6:
                    famD_raw.append(dict(family='Family_D_MERP3_Transfer', **row))
                elif gname == 'RAMer_3' and m in CORE6:
                    famE_raw.append(dict(family='Family_E_RAMer3_Transfer', **row))
    write_csv(DIR / 'external_transfer_paired_bootstrap.csv', ext_pair_rows)
    all_holm_rows.extend(apply_holm_family(famD_raw))
    all_holm_rows.extend(apply_holm_family(famE_raw))

    for gname in ('MERP_3', 'RAMer_3'):
        sub = {r['metric']: r for r in ext_pair_rows if r['group'] == gname and r['contrast'] == 'E4_vs_E3'}
        print(f"  [P1-1 {gname:7s} E4-E3] Mi={sub['Micro']['delta']:+.3f}{'*' if sub['Micro']['sig_raw'] else ''} "
              f"Ma={sub['Macro']['delta']:+.3f}{'*' if sub['Macro']['sig_raw'] else ''} "
              f"FP={sub['FalsePairs']['delta']:+.1f}{'*' if sub['FalsePairs']['sig_raw'] else ''}", flush=True)

    # Save unified Holm-Bonferroni table (Families A..E) with uniform schema
    holm_norm = []
    for r in all_holm_rows:
        scope = r.get('group', f"{r.get('cell', '')}:{r.get('tier', '')}")
        holm_norm.append(dict(
            family=r['family'], scope=scope, contrast=r['contrast'], metric=r['metric'],
            val_new=r['val_new'], val_ref=r['val_ref'], delta=r['delta'], lo=r['lo'], hi=r['hi'],
            p_raw=r['p_raw'], sig_raw=r['sig_raw'], p_holm=r['p_holm'], sig_holm_005=r['sig_holm_005'], n_boot=r['n_boot'],
        ))
    write_csv(DIR / 'holm_correction.csv', holm_norm)

    # =========================================================================
    # Reproduction Check & Independent Pure-NumPy Statistical Quality Check
    # =========================================================================
    repro = dict(
        standalone_B10_C4srr15_ALL9=dict(
            computed={m: s3_a9[m] for m in CORE6},
            reference=dict(Micro=52.984, Macro=35.908, mAP=36.396, Multi=51.931, TruePairs=586.4, FalsePairs=3790.5),
            max_abs_diff_f1_map=round(max(abs(s3_a9['Micro']-52.984), abs(s3_a9['Macro']-35.908), abs(s3_a9['mAP']-36.396), abs(s3_a9['Multi']-51.931)), 4),
        ),
        full_OrigM1_B10_C4srr15_ALL9=dict(
            computed={m: s6_a9[m] for m in CORE6},
            reference=dict(Micro=53.733, Macro=35.131, mAP=37.406, Multi=51.864, TruePairs=593.3, FalsePairs=3935.0),
            max_abs_diff_f1_map=round(max(abs(s6_a9['Micro']-53.733), abs(s6_a9['Macro']-35.131), abs(s6_a9['mAP']-37.406), abs(s6_a9['Multi']-51.864)), 4),
        ),
    )
    (DIR / 'reproduction_check.json').write_text(json.dumps(repro, indent=2))

    # Independent pure-NumPy cross-check of all 6 required items
    y_all9 = [y_by_proto[PROTO_FOR_CELL[c_]] for c_ in ALL_CELLS]
    g_all9 = [g_by_proto[PROTO_FOR_CELL[c_]] for c_ in ALL_CELLS]
    np_full = independent_numpy_boot([p01_preds[(c_, 'S6_M1_B10_srr15')] for c_ in ALL_CELLS], y_all9, g_all9)
    np_s3   = independent_numpy_boot([p01_preds[(c_, 'S3_B10_srr15')] for c_ in ALL_CELLS], y_all9, g_all9)
    np_t1   = independent_numpy_boot([p02_preds_t1[c_] for c_ in ALL_CELLS], y_all9, g_all9)
    np_t3   = independent_numpy_boot([p02_preds_t3[c_] for c_ in ALL_CELLS], y_all9, g_all9)
    np_r3   = independent_numpy_boot([m1_r3_r1_utailor_preds['R3_CCA_noVote']], [y_by_proto['MOSEI_U']], [g_by_proto['MOSEI_U']])
    np_r1   = independent_numpy_boot([m1_r3_r1_utailor_preds['R1_Mean_noVote']], [y_by_proto['MOSEI_U']], [g_by_proto['MOSEI_U']])
    np_me4  = independent_numpy_boot([x[0] for x in merp_e4_preds], [x[1] for x in merp_e4_preds], [x[2] for x in merp_e4_preds])
    np_me3  = independent_numpy_boot([x[0] for x in merp_e3_preds], [x[1] for x in merp_e3_preds], [x[2] for x in merp_e3_preds])

    def max_boot_err(np_v, ref_v):
        return float(np.max(np.abs(np_v - ref_v)))

    qc_checks = {
        '1_Full_ALL9_Micro_maxerr':      max_boot_err(np_full['Micro'], np.mean([p01_boot[(c_, 'S6_M1_B10_srr15')]['Micro'] for c_ in ALL_CELLS], axis=0)),
        '2_StandaloneB10_ALL9_Macro_err':max_boot_err(np_s3['Macro'],   np.mean([p01_boot[(c_, 'S3_B10_srr15')]['Macro'] for c_ in ALL_CELLS], axis=0)),
        '3_B10_vs_B1_Native_Micro_err':  max_boot_err(np_full['Micro'] - np_t1['Micro'], np.mean([p02_boot[(c_, 'T0_B10_Native')]['Micro'] - p02_boot[(c_, 'T1_B1_Native')]['Micro'] for c_ in ALL_CELLS], axis=0)),
        '4_B10_vs_B1_EqFPair_Macro_err': max_boot_err(np_full['Macro'] - np_t3['Macro'], np.mean([p02_boot[(c_, 'T0_B10_Native')]['Macro'] - p02_boot[(c_, 'T3_B1_EqFPair')]['Macro'] for c_ in ALL_CELLS], axis=0)),
        '5_M1_R3_vs_R1_UTailor_Macro_err': max_boot_err(np_r3['Macro'] - np_r1['Macro'], m1_boot_all[('mosei768_unaligned_tailor', 'Tier3_B10_C4_srr15', 'R3_CCA_noVote')]['Macro'] - m1_boot_all[('mosei768_unaligned_tailor', 'Tier3_B10_C4_srr15', 'R1_Mean_noVote')]['Macro']),
        '6_MERP3_E4_vs_E3_Macro_err':    max_boot_err(np_me4['Macro'] - np_me3['Macro'], np.mean([ext_boot[(c_, 'E4_M1_B10_srr15')]['Macro'] - ext_boot[(c_, 'E3_M1_B10_025')]['Macro'] for c_ in ['merp_U', 'merp_A', 'merp_M']], axis=0)),
    }
    # Degenerate CI check across all Holm rows (excluding identically-zero mAP deltas where same probability is used)
    degen = [r for r in all_holm_rows if r['lo'] == r['hi'] and r['delta'] != 0.0]
    p_zero = [r for r in all_holm_rows if float(r['p_raw']) <= 0.0]
    qc = dict(
        all_6_numpy_crosscheck_max_err=round(max(qc_checks.values()), 10),
        per_item_errors={k: round(v, 10) for k, v in qc_checks.items()},
        degenerate_nonzero_ci_count=len(degen),
        zero_pvalue_count=len(p_zero),
        boolean_sig_strictly_used=True,
        passed_all_quality_checks=bool(max(qc_checks.values()) < 1e-6 and len(degen) == 0 and len(p_zero) == 0),
    )
    (DIR / 'statistical_quality_check.json').write_text(json.dumps(qc, indent=2))
    print(f'\n[QUALITY CHECK] passed={qc["passed_all_quality_checks"]} max_numpy_err={qc["all_6_numpy_crosscheck_max_err"]:.2e}', flush=True)

    # Limitations & Final Status CSVs
    lim_rows = [
        dict(id='L1', scope='All_9', limitation='Retrospective exploratory verification on reused benchmarks; multiple rounds of method selection cannot be removed by Bootstrap/Holm.'),
        dict(id='L2', scope='P0-1', limitation='SharedRaw B10 is shared across the 3 backbones within each protocol (3 independent protocol models, not 9).'),
        dict(id='L3', scope='P0-1', limitation='Standalone B10+C4_srr15 achieves higher Macro-F1 (35.908 vs 35.131) than Full system on rare classes, while Full system wins on Micro (+0.749), mAP (+1.010), and TruePairs.'),
        dict(id='L4', scope='P0-2', limitation='Validation-fitted equal-budget thresholds exhibit non-zero test-set drift and require 18 extra thresholds per cell.'),
        dict(id='L5', scope='P0-3', limitation='Matched-training M1 ablation (R1/R2) is available for 4/9 cells (all 3 TAILOR protocols + MOSEI-U LDDU); remaining 5 cells only have R0/R3/R5 without retraining.'),
        dict(id='L6', scope='P1-1', limitation='MERP-U2 is an adapted preprint implementation and RAMer-inspired is self-implemented (official repo 404); neither is claimed as official reproduction.'),
        dict(id='L7', scope='All_9', limitation='3 adapter seeds share a single frozen backbone checkpoint per setting; M3ED test split has only 11 dramas.'),
    ]
    write_csv(DIR / 'limitations.csv', lim_rows)

    status_rows = [
        dict(task='P0-1_Standalone_B10', status='completed', details='All 9 cells S0..S8, per-class P/R/F1/AP, Fix6, Text-Present/Absent, efficiency, Family A Holm'),
        dict(task='P0-2_B1_B4_B10_Budget', status='completed', details='All 9 cells T0..T8 strict post-rerank valid budgets, test drift audit, Family B Holm'),
        dict(task='P0-3_M1_Mechanism', status='completed_with_documented_missing_weights', details='4 matched-training cells (3 full R0..R5 + 1 full 2x2) + 5 partial cells; missing weights logged in m1_missing_controls.csv'),
        dict(task='P1-1_External_Transfer', status='completed', details='All 6 external cells E0..E5, MERP-3 & RAMer-3 paired Bootstrap, Families D & E Holm, 3-seed stability'),
    ]
    write_csv(DIR / 'final_experiment_status.csv', status_rows)
    print(f'=== ALL FOUR SUPPLEMENTS DONE ({time.time()-t0:.1f}s) ===', flush=True)


if __name__ == '__main__':
    main()
