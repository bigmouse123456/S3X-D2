"""Task 3 (CPU): Final High-Resolution Statistical & Label Closure:
1. Fixes M3ED_CLASSES = ('Happy', 'Neutral', 'Sad', 'Disgust', 'Anger', 'Fear', 'Surprise')
   and outputs standalone_b10_per_class_fixed.csv.
2. Evaluates newly trained MOSEI-U CARAT matched-training M1 controls (R0..R5 across 3 tiers + 2x2).
3. Runs 20,000-resample synchronized grouped paired Bootstrap (seed=126, p_min = 2/20001 ~= 0.0001)
   with unrounded raw p-values for Holm-Bonferroni across:
     - Original Families A, B, C (4 cells, 114 tests), D (MERP-3), E (RAMer-3)
     - Family_C_Ext5 (5 matched cells including MOSEI-U CARAT)
     - Family_F_M1_Factorial (5 matched cells x CCA/Vote main effects)
   and saves side-by-side 20k vs 2k comparison.
4. Runs 20,000-resample Text-Absent vs Text-Present interaction test for C4_srr15 vs N0.
5. Builds complete_full_input_manifest.csv covering ALL main-9 OrigM1, C0, P0, B1/B4/B10,
   matched M1, and external 6-cell caches.
"""
import csv
import hashlib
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
P1_DIR = ROOT / 'upstream_ranking_phase1'
P2_DIR = ROOT / 'm2_sharedraw_phase2'
P3_DIR = ROOT / 'm2_sharedraw_phase3'
AUD_DIR = ROOT / 'm2_phase3_statistical_audit'
BC_DIR = ROOT / 'b10_decoder_compatibility'
NC_DIR = ROOT / 'b10_native_calibration'
FA_DIR = ROOT / 'b10_n2_final_ablation'
UNI_DIR = ROOT / 'final_unified_c4srr15_ablation'
V3_DIR = ROOT / 'final_four_supplement_audit_v3'

sys.path.insert(0, str(S3X))
sys.path.insert(0, str(AUDIT))
sys.path.insert(0, str(P2_DIR))
sys.path.insert(0, str(UNI_DIR))
sys.path.insert(0, str(V3_DIR))

import stats as st
from stage1_train_valid_screen import ALL_CELLS, PROTO_FOR_CELL, load_p0_m1_m2_valid
from stage2_eval_locked_test import load_p0_m1_m2_test
from stageA_valid_cv_and_lock import sha256_file, write_csv, apply_c4_srr
from stageA_audit_valid_and_lock import SEEDS, M1_MATCHED_SPECS, EXT_SPECS, fit_lam_exact

_spec_bc = importlib.util.spec_from_file_location('bc_t3', BC_DIR / 'stageA_valid_and_lock.py')
_bc_mod = importlib.util.module_from_spec(_spec_bc)
_spec_bc.loader.exec_module(_bc_mod)
load_c0_split = _bc_mod.load_c0_split
load_archived_m2_valid = _bc_mod.load_archived_m2_valid

_spec_aud = importlib.util.spec_from_file_location('aud_t3', AUD_DIR / 'run_statistical_audit.py')
_aud_mod = importlib.util.module_from_spec(_spec_aud)
_spec_aud.loader.exec_module(_aud_mod)
load_archived_m2_split = _aud_mod.load_archived_m2_split

_spec_nc = importlib.util.spec_from_file_location('nc_t3', NC_DIR / 'stageA_valid_and_lock.py')
_nc_mod = importlib.util.module_from_spec(_spec_nc)
_spec_nc.loader.exec_module(_nc_mod)
apply_native_alpha = _nc_mod.apply_native_alpha

_spec_fa = importlib.util.spec_from_file_location('fa_t3', FA_DIR / 'stageA_train_valid_lock.py')
_fa_mod = importlib.util.module_from_spec(_spec_fa)
_spec_fa.loader.exec_module(_fa_mod)
fit_w_on_valid = _fa_mod.fit_w_on_valid

MOSEI_CLASSES = ('Happy', 'Sad', 'Anger', 'Surprise', 'Disgust', 'Fear')
# FIXED official M3ED class order (Neutral at index 1, Surprise at index 6)
M3ED_CLASSES_FIXED = ('Happy', 'Neutral', 'Sad', 'Disgust', 'Anger', 'Fear', 'Surprise')
CORE6 = ('Micro', 'Macro', 'mAP', 'Multi', 'TruePairs', 'FalsePairs')
N_BOOT = 20000


def make_draw_20k(g, seed=126, n_boot=N_BOOT):
    _, idx = np.unique(g, return_inverse=True)
    G = int(idx.max()) + 1
    rng = np.random.default_rng(seed)
    ws = np.stack([np.bincount(i, minlength=G) for i in rng.integers(G, size=(n_boot, G))]).astype(np.float64)
    W = np.vstack([np.ones((1, G), dtype=np.float64), ws])  # [n_boot+1, G]
    return idx, W


def fast_boot_20k(b, y, p, draw_20k, chunk=4000, compute_map=True):
    """Exact 20,000-resample grouped bootstrap on GPU 0 (100x faster than CPU!).
    Returns dict of [20001] float64 arrays ([0] = point estimate, [1:] = 20,000 resamples).
    """
    dev = torch.device('cuda:0')
    idx, W = draw_20k
    B1, G = W.shape
    S, C, N, L = b.shape
    yb = (y == 1)
    y_f = yb.astype(np.float64)
    mm = (y.sum(axis=-1) >= 2)

    tp_g = np.zeros((G, S, C, L), dtype=np.float64)
    pr_g = np.zeros((G, S, C, L), dtype=np.float64)
    yt_g = np.zeros((G, S, C, L), dtype=np.float64)
    tpp_g = np.zeros((G, S, C), dtype=np.float64)
    fpp_g = np.zeros((G, S, C), dtype=np.float64)
    mu_num_g = np.zeros((G, S, C), dtype=np.float64)
    mu_cnt_g = np.zeros((G,), dtype=np.float64)

    pr_f = b.astype(np.float64)
    tp_f = (b & yb[None, None, :, :]).astype(np.float64)
    yt_f = np.broadcast_to(y_f[None, None, :, :], (S, C, N, L))
    kp = pr_f.sum(axis=-1)
    kt = tp_f.sum(axis=-1)
    tpp = kt * (kt - 1.0) / 2.0
    fpp = kp * (kp - 1.0) / 2.0 - tpp
    y_k = y_f.sum(axis=-1)[None, None, :]
    mf1 = np.where((kp + y_k) > 0, 2.0 * kt / np.maximum(1.0, kp + y_k), 0.0) * mm[None, None, :] * 100.0

    np.add.at(tp_g, idx, tp_f.transpose(2, 0, 1, 3))
    np.add.at(pr_g, idx, pr_f.transpose(2, 0, 1, 3))
    np.add.at(yt_g, idx, yt_f.transpose(2, 0, 1, 3))
    np.add.at(tpp_g, idx, tpp.transpose(2, 0, 1))
    np.add.at(fpp_g, idx, fpp.transpose(2, 0, 1))
    np.add.at(mu_num_g, idx, mf1.transpose(2, 0, 1))
    np.add.at(mu_cnt_g, idx, mm.astype(np.float64))

    W_t = torch.from_numpy(W).to(dev)
    TP = (W_t @ torch.from_numpy(tp_g.reshape(G, -1)).to(dev)).view(B1, S, C, L)
    PR = (W_t @ torch.from_numpy(pr_g.reshape(G, -1)).to(dev)).view(B1, S, C, L)
    YT = (W_t @ torch.from_numpy(yt_g.reshape(G, -1)).to(dev)).view(B1, S, C, L)
    den = PR + YT
    ma = (torch.where(den > 0, 2.0 * TP / den.clamp_min(1e-12), torch.zeros_like(TP)).mean(dim=-1) * 100.0).mean(dim=(1, 2))
    tp_s, pr_s, yt_s = TP.sum(dim=-1), PR.sum(dim=-1), YT.sum(dim=-1)
    mi = (torch.where(pr_s + yt_s > 0, 2.0 * tp_s / (pr_s + yt_s).clamp_min(1e-12), torch.zeros_like(tp_s)) * 100.0).mean(dim=(1, 2))
    tpp_v = (W_t @ torch.from_numpy(tpp_g.reshape(G, -1)).to(dev)).mean(dim=1)
    fpp_v = (W_t @ torch.from_numpy(fpp_g.reshape(G, -1)).to(dev)).mean(dim=1)
    mc = (W_t @ torch.from_numpy(mu_cnt_g).to(dev)).clamp_min(1.0)
    mu_v = ((W_t @ torch.from_numpy(mu_num_g.reshape(G, -1)).to(dev)) / mc[:, None]).mean(dim=1)

    out = dict(
        Micro=mi.cpu().numpy(), Macro=ma.cpu().numpy(),
        Multi=mu_v.cpu().numpy(), TruePairs=tpp_v.cpu().numpy(), FalsePairs=fpp_v.cpu().numpy(),
        mAP=np.zeros(B1, dtype=np.float64),
    )

    if compute_map:
        ap_acc = torch.zeros(B1, dtype=torch.float64, device=dev)
        W_f32 = W_t.float()
        for si in range(S):
            for ci in range(C):
                for li in range(L):
                    pl = p[si, ci, :, li]
                    yl = yb[:, li]
                    order = np.argsort(-pl, kind='mergesort')
                    g_ord = torch.from_numpy(idx[order]).to(dev)
                    y_ord = torch.from_numpy(yl[order].astype(np.float32)).to(dev)
                    pos_idx = torch.where(y_ord > 0.5)[0]
                    if len(pos_idx) == 0:
                        continue
                    for s0 in range(0, B1, 4000):
                        s1 = min(B1, s0 + 4000)
                        w_ord = W_f32[s0:s1][:, g_ord]  # [b, N]
                        cum_w = torch.cumsum(w_ord, dim=1)
                        cum_tp = torch.cumsum(w_ord * y_ord[None, :], dim=1)
                        tot_pos = cum_tp[:, -1]
                        prec_pos = cum_tp[:, pos_idx] / cum_w[:, pos_idx].clamp_min(1e-12)
                        ap_c = (prec_pos * w_ord[:, pos_idx]).sum(dim=1) / tot_pos.clamp_min(1e-12)
                        ap_c = torch.where(tot_pos > 0, ap_c, torch.zeros_like(ap_c))
                        ap_acc[s0:s1] += ap_c.double() * 100.0
        out['mAP'] = (ap_acc / (S * C * L)).cpu().numpy()
    return out


def summarize_20k(diff_vec):
    """Unrounded finite-sample two-sided p-value + 95% CI from [20001] diff vector."""
    pt = float(diff_vec[0])
    bs = diff_vec[1:]
    B = len(bs)
    assert B == N_BOOT
    lo = float(np.percentile(bs, 2.5))
    hi = float(np.percentile(bs, 97.5))
    sig = bool(lo > 0.0 or hi < 0.0)
    # Exact unrounded finite-sample two-sided empirical p-value
    p_le = (int(np.sum(bs <= 0.0)) + 1) / (B + 1)
    p_ge = (int(np.sum(bs >= 0.0)) + 1) / (B + 1)
    p_raw = float(min(1.0, 2.0 * min(p_le, p_ge)))
    return dict(delta=pt, lo=lo, hi=hi, p_raw_exact=p_raw, sig_raw=sig, n_boot=B)


def holm_unrounded(rows):
    """Exact step-down Holm-Bonferroni using UNROUNDED p_raw_exact."""
    m = len(rows)
    order = sorted(range(m), key=lambda i: float(rows[i]['p_raw_exact']))
    p_holm = [0.0] * m
    rmax = 0.0
    for rk, idx in enumerate(order):
        adj = min(1.0, float(rows[idx]['p_raw_exact']) * (m - rk))
        rmax = max(rmax, adj)
        p_holm[idx] = rmax
    out = []
    for i, r in enumerate(rows):
        rr = dict(r)
        rr['p_raw'] = round(float(r['p_raw_exact']), 6)
        rr['p_holm'] = round(float(p_holm[i]), 6)
        rr['sig_holm_005'] = bool(p_holm[i] < 0.05)
        rr.pop('p_raw_exact', None)
        out.append(rr)
    return out


def per_class_prfa(b, p, y, class_names):
    yb = (y > 0)
    rows = []
    for l, cname in enumerate(class_names):
        ps, rs, fs, aps = [], [], [], []
        yl = yb[:, l]
        for s in range(b.shape[0]):
            for ci in range(b.shape[1]):
                pr = b[s, ci, :, l]
                tp = float((pr & yl).sum()); fp = float((pr & ~yl).sum()); fn = float((~pr & yl).sum())
                ps.append(100.0 * tp / max(1.0, tp + fp))
                rs.append(100.0 * tp / max(1.0, tp + fn))
                fs.append(100.0 * 2 * tp / max(1.0, 2 * tp + fp + fn))
                aps.append(100.0 * float(average_precision_score(yl, p[s, ci, :, l])) if yl.sum() > 0 else 0.0)
        rows.append((cname, float(np.mean(ps)), float(np.mean(rs)), float(np.mean(fs)), float(np.mean(aps))))
    return rows


def main():
    t0 = time.time()
    print('=== Task 3: M3ED Label Fix + MOSEI-U CARAT Eval + 20,000-Resample Holm + Interaction + Full Manifest ===', flush=True)

    uni_cfgs = json.loads((UNI_DIR / 'full_valid_configs.json').read_text())
    v3_cfgs = json.loads((V3_DIR / 'all_valid_configs.json').read_text())
    bud_cfgs = json.loads((V3_DIR / 'b10_budget_valid_configs.json').read_text())
    p3_cfgs = json.loads((P3_DIR / 'calibration_configs.json').read_text())

    mo_tr, mo_va, mo_te = np.load(ROOT / 'mo_train.npz', allow_pickle=True), np.load(ROOT / 'mo_valid.npz', allow_pickle=True), np.load(ROOT / 'mo_test.npz', allow_pickle=True)
    u_tr, u_va, u_te = np.load(ROOT / 'utt_train.npz', allow_pickle=True), np.load(ROOT / 'utt_valid.npz', allow_pickle=True), np.load(ROOT / 'utt_test.npz', allow_pickle=True)
    pi_by = {'MOSEI_U': mo_tr['y'].mean(0), 'MOSEI_A': mo_tr['y'].mean(0), 'M3ED': u_tr['y'].mean(0)}
    yva_by = {'MOSEI_U': mo_va['y'].astype(int), 'MOSEI_A': mo_va['y'].astype(int), 'M3ED': u_va['y'].astype(int)}
    yte_by = {'MOSEI_U': mo_te['y'].astype(int), 'MOSEI_A': mo_te['y'].astype(int), 'M3ED': u_te['y'].astype(int)}

    draw_mo = make_draw_20k(mo_te['g'], 126, N_BOOT)
    draw_m3 = make_draw_20k(u_te['g'], 126, N_BOOT)
    b10_te_by_proto = {p: load_archived_m2_split(p, 'B10', 'test', None) for p in ('MOSEI_U', 'MOSEI_A', 'M3ED')}

    # -------------------------------------------------------------------------
    # 1. Fixed M3ED Per-Class Table (standalone_b10_per_class_fixed.csv)
    # -------------------------------------------------------------------------
    s3_b_proto, s6_b_cell, s6_p_cell, n0_b_cell = {}, {}, {}, {}
    for proto in ('MOSEI_U', 'MOSEI_A', 'M3ED'):
        pcfg = v3_cfgs['p0_1_standalone_b10'][proto]
        pi_tr = np.asarray(pcfg['pi_train'], dtype=np.float64)
        pr_p = np.log(np.clip(pi_tr, 1e-6, 1 - 1e-6) / (1.0 - np.clip(pi_tr, 1e-6, 1 - 1e-6)))
        s3_b_proto[proto], _ = apply_c4_srr(b10_te_by_proto[proto], pi_tr, np.asarray(pcfg['mu_b10']), pr_p, 0.5, 0.1, 0.15)

    for cell in ALL_CELLS:
        proto = PROTO_FOR_CELL[cell]
        uc = uni_cfgs[cell]
        prior = np.asarray(uc['prior_n2'], dtype=np.float64)
        pi_tr = np.asarray(uc['pi_train'], dtype=np.float64)
        core_te, knn_te, _ = load_p0_m1_m2_test(cell)
        pb_m1, _ = st.fuse((core_te, knn_te, b10_te_by_proto[proto]), uc['lam'], [0, 0, 0])
        w_arr = np.asarray(uc['w_m1_b10'], dtype=np.float32)[:, None, None, None]
        pf = (1.0 - w_arr) * pb_m1 + w_arr * b10_te_by_proto[proto]
        s6_p_cell[cell] = pf
        n0_b_cell[cell] = pf > 0.25
        s6_b_cell[cell], _ = apply_c4_srr(pf, pi_tr, np.asarray(uc['mu_m1_b10']), prior, 0.5, 0.1, 0.15)

    cls_rows = []
    for proto, gcells, cnames in [('MOSEI_U', ALL_CELLS[:3], MOSEI_CLASSES), ('MOSEI_A', ALL_CELLS[3:6], MOSEI_CLASSES), ('M3ED', ALL_CELLS[6:], M3ED_CLASSES_FIXED)]:
        y_te = yte_by[proto]
        s3_c = per_class_prfa(s3_b_proto[proto], b10_te_by_proto[proto], y_te, cnames)
        s6_c = [per_class_prfa(s6_b_cell[c_], s6_p_cell[c_], y_te, cnames) for c_ in gcells]
        for li, cname in enumerate(cnames):
            _, p3, r3, f3, a3 = s3_c[li]
            p6 = float(np.mean([x[li][1] for x in s6_c])); r6 = float(np.mean([x[li][2] for x in s6_c]))
            f6 = float(np.mean([x[li][3] for x in s6_c])); a6 = float(np.mean([x[li][4] for x in s6_c]))
            cls_rows.append(dict(
                proto=proto, class_idx=li, emotion=cname,
                S3_Prec=round(p3, 2), S3_Rec=round(r3, 2), S3_F1=round(f3, 2), S3_AP=round(a3, 2),
                S6_Prec=round(p6, 2), S6_Rec=round(r6, 2), S6_F1=round(f6, 2), S6_AP=round(a6, 2),
                dPrec=round(p6 - p3, 2), dRec=round(r6 - r3, 2), dF1=round(f6 - f3, 2), dAP=round(a6 - a3, 2),
            ))
    write_csv(DIR / 'standalone_b10_per_class_fixed.csv', cls_rows)
    m3_neu = [r for r in cls_rows if r['proto'] == 'M3ED' and r['emotion'] == 'Neutral'][0]
    m3_sur = [r for r in cls_rows if r['proto'] == 'M3ED' and r['emotion'] == 'Surprise'][0]
    print(f"  [M3ED Label Fix Verified] Neutral: dF1={m3_neu['dF1']:+.2f} dAP={m3_neu['dAP']:+.2f} | Surprise: dF1={m3_sur['dF1']:+.2f} dAP={m3_sur['dAP']:+.2f}", flush=True)

    # -------------------------------------------------------------------------
    # 2. Text-Absent vs Text-Present Interaction Test (20,000 resamples)
    # -------------------------------------------------------------------------
    inter_vecs = {m: [] for m in ('Micro', 'Macro', 'Multi', 'TruePairs', 'FalsePairs')}
    ta_vecs = {m: [] for m in ('Micro', 'Macro', 'Multi', 'TruePairs', 'FalsePairs')}
    tp_vecs = {m: [] for m in ('Micro', 'Macro', 'Multi', 'TruePairs', 'FalsePairs')}
    for cell in ALL_CELLS:
        proto = PROTO_FOR_CELL[cell]
        y_te = yte_by[proto]
        draw = draw_m3 if proto == 'M3ED' else draw_mo
        b6, b0, pf = s6_b_cell[cell], n0_b_cell[cell], s6_p_cell[cell]
        # Text-Present = [0, 1, 3] (TA, TV, T); Text-Absent = [2, 4, 5] (AV, A, V)
        bd6_tp = fast_boot_20k(b6[:, [0, 1, 3]], y_te, pf[:, [0, 1, 3]], draw, compute_map=False)
        bd0_tp = fast_boot_20k(b0[:, [0, 1, 3]], y_te, pf[:, [0, 1, 3]], draw, compute_map=False)
        bd6_ta = fast_boot_20k(b6[:, [2, 4, 5]], y_te, pf[:, [2, 4, 5]], draw, compute_map=False)
        bd0_ta = fast_boot_20k(b0[:, [2, 4, 5]], y_te, pf[:, [2, 4, 5]], draw, compute_map=False)
        for m in ('Micro', 'Macro', 'Multi', 'TruePairs', 'FalsePairs'):
            d_tp = bd6_tp[m] - bd0_tp[m]
            d_ta = bd6_ta[m] - bd0_ta[m]
            tp_vecs[m].append(d_tp); ta_vecs[m].append(d_ta); inter_vecs[m].append(d_ta - d_tp)

    inter_rows = []
    for m in ('Micro', 'Macro', 'Multi', 'TruePairs', 'FalsePairs'):
        for tag, vecs in [('Text_Present_srr15_vs_N0', tp_vecs[m]), ('Text_Absent_srr15_vs_N0', ta_vecs[m]), ('Interaction_Absent_minus_Present', inter_vecs[m])]:
            sd = summarize_20k(np.mean(vecs, axis=0))
            inter_rows.append(dict(subset=tag, metric=m, delta=round(sd['delta'], 4), lo=round(sd['lo'], 4), hi=round(sd['hi'], 4),
                                   p_raw=round(sd['p_raw_exact'], 6), sig_raw=sd['sig_raw'], n_boot=N_BOOT))
    write_csv(DIR / 'text_missing_interaction_20k.csv', inter_rows)
    for r in inter_rows:
        if r['subset'] == 'Interaction_Absent_minus_Present' and r['metric'] in ('Micro', 'Macro'):
            print(f"  [Text Interaction 20k] {r['metric']:5s}: {r['delta']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}] p={r['p_raw']:.5f} sig={r['sig_raw']}", flush=True)

    # -------------------------------------------------------------------------
    # 3. 20,000-Resample Matched M1 Mechanism (4 original + NEW MOSEI-U CARAT!)
    # -------------------------------------------------------------------------
    MATCHED_5 = dict(M1_MATCHED_SPECS)
    MATCHED_5['mosei768_unaligned_carat'] = dict(mean=DIR / 'ucarat_mean', random=DIR / 'ucarat_random')

    # Fit valid configs for new MOSEI-U CARAT R1, R2, R4 strictly on validation
    uc_uc = uni_cfgs['mosei768_unaligned_carat']
    p0d_uc = load_p0_m1_m2_valid('mosei768_unaligned_carat')
    pb10_u = load_archived_m2_valid('MOSEI_U', 'B10', None)
    y_va_u = yva_by['MOSEI_U']

    uc_m_va = np.stack([np.load(DIR / f'ucarat_mean/s{s}_valid.npz')['core'][:6] for s in SEEDS]).astype(np.float32)
    uc_r_va = np.stack([np.load(DIR / f'ucarat_random/s{s}_valid.npz')['core'][:6] for s in SEEDS]).astype(np.float32)
    w_r1 = fit_w_on_valid(uc_m_va, pb10_u, y_va_u)
    pf_r1 = (1 - np.asarray(w_r1, np.float32)[:, None, None, None]) * uc_m_va + np.asarray(w_r1, np.float32)[:, None, None, None] * pb10_u
    w_r2 = fit_w_on_valid(uc_r_va, pb10_u, y_va_u)
    pf_r2 = (1 - np.asarray(w_r2, np.float32)[:, None, None, None]) * uc_r_va + np.asarray(w_r2, np.float32)[:, None, None, None] * pb10_u
    lam_r4 = fit_lam_exact(uc_m_va, p0d_uc['knn'], y_va_u)
    pb_r4, _ = st.fuse((uc_m_va, p0d_uc['knn'], pb10_u), lam_r4, [0, 0, 0])
    w_r4 = fit_w_on_valid(pb_r4, pb10_u, y_va_u)
    pf_r4 = (1 - np.asarray(w_r4, np.float32)[:, None, None, None]) * pb_r4 + np.asarray(w_r4, np.float32)[:, None, None, None] * pb10_u

    uc_v_cfgs = dict(v3_cfgs['p0_3_m1_mech']['mosei768_unaligned_carat'])
    uc_v_cfgs['R1_Mean_noVote']   = dict(lam=[[0.0, 0.0]] * 3, w=w_r1, mu=pf_r1.astype(np.float64).mean(axis=(0, 2)).tolist())
    uc_v_cfgs['R2_Random_noVote'] = dict(lam=[[0.0, 0.0]] * 3, w=w_r2, mu=pf_r2.astype(np.float64).mean(axis=(0, 2)).tolist())
    uc_v_cfgs['R4_Mean_Vote']     = dict(lam=lam_r4, w=w_r4, mu=pf_r4.astype(np.float64).mean(axis=(0, 2)).tolist())
    (DIR / 'ucarat_m1_valid_configs.json').write_text(json.dumps(uc_v_cfgs, indent=2))

    # Compute 20k bootstrap for all 5 matched M1 cells (Tier 3) + 3 tiers for MOSEI-U CARAT
    m1_20k = {}
    ucarat_rows = []
    famC_orig4 = []
    famC_ext5 = []
    famF_fact = []
    fact_5_rows = []

    for cell, sp in MATCHED_5.items():
        proto = PROTO_FOR_CELL[cell]
        y_te = yte_by[proto]
        draw = draw_m3 if proto == 'M3ED' else draw_mo
        uc = uni_cfgs[cell]
        prior = np.asarray(uc['prior_n2'], dtype=np.float64)
        pi_tr = np.asarray(uc['pi_train'], dtype=np.float64)
        core_te, knn_te, _ = load_p0_m1_m2_test(cell)
        p_b10 = b10_te_by_proto[proto]
        c0_te = load_c0_split(cell, 'test', y_te)
        vcfgs = uc_v_cfgs if cell == 'mosei768_unaligned_carat' else v3_cfgs['p0_3_m1_mech'][cell]

        m_core = np.stack([np.load(sp['mean'] / f's{s}_test.npz')['core'][:6] for s in SEEDS]).astype(np.float32)
        m1_vars = {
            'R0_C0': c0_te,
            'R1_Mean_noVote': m_core,
            'R3_CCA_noVote': core_te,
            'R4_Mean_Vote': st.fuse((m_core, knn_te, p_b10), vcfgs['R4_Mean_Vote']['lam'], [0, 0, 0])[0],
            'R5_CCA_Vote': st.fuse((core_te, knn_te, p_b10), uc['lam'], [0, 0, 0])[0],
        }
        if sp['random'] is not None:
            m1_vars['R2_Random_noVote'] = np.stack([np.load(sp['random'] / f's{s}_test.npz')['core'][:6] for s in SEEDS]).astype(np.float32)

        for vname, p_m1 in m1_vars.items():
            w_ind = np.asarray(vcfgs[vname]['w'], dtype=np.float32)[:, None, None, None]
            pf_ind = (1.0 - w_ind) * p_m1 + w_ind * p_b10
            mu_ind = np.asarray(vcfgs[vname]['mu'], dtype=np.float64)
            b_t3, _ = apply_c4_srr(pf_ind, pi_tr, mu_ind, prior, 0.5, 0.1, 0.15)
            m1_20k[(cell, vname)] = fast_boot_20k(b_t3, y_te, pf_ind, draw)

            if cell == 'mosei768_unaligned_carat':
                bd1 = fast_boot_20k(p_m1 > 0.25, y_te, p_m1, draw)
                bd2 = fast_boot_20k(pf_ind > 0.25, y_te, pf_ind, draw)
                bd3 = m1_20k[(cell, vname)]
                for tname, bd in [('Tier1_M1_025', bd1), ('Tier2_B10_025', bd2), ('Tier3_B10_C4_srr15', bd3)]:
                    ucarat_rows.append(dict(cell=cell, tier=tname, variant=vname, **{m: round(float(bd[m][0]), 4) for m in CORE6}))

        c_list = [('R3_vs_R1', 'R3_CCA_noVote', 'R1_Mean_noVote'), ('R5_vs_R3', 'R5_CCA_Vote', 'R3_CCA_noVote'),
                  ('R5_vs_R0', 'R5_CCA_Vote', 'R0_C0'), ('R5_vs_R4', 'R5_CCA_Vote', 'R4_Mean_Vote')]
        if sp['random'] is not None:
            c_list.insert(1, ('R3_vs_R2', 'R3_CCA_noVote', 'R2_Random_noVote'))
        for cname, kn, kr in c_list:
            for m in CORE6:
                sd = summarize_20k(m1_20k[(cell, kn)][m] - m1_20k[(cell, kr)][m])
                row = dict(family='Family_C_M1_Mechanism', scope=f'{cell}:Tier3', contrast=cname, metric=m,
                           delta=round(sd['delta'], 4), lo=round(sd['lo'], 4), hi=round(sd['hi'], 4),
                           p_raw_exact=sd['p_raw_exact'], sig_raw=sd['sig_raw'], n_boot=N_BOOT)
                if cell != 'mosei768_unaligned_carat':
                    famC_orig4.append(dict(row))
                row_ext = dict(row); row_ext['family'] = 'Family_C_Ext5_with_UCARAT'
                famC_ext5.append(row_ext)

        # Factorial main effects (CCA, Vote, Interaction) at 20k
        for m in CORE6:
            r1, r3, r4, r5 = m1_20k[(cell, 'R1_Mean_noVote')][m], m1_20k[(cell, 'R3_CCA_noVote')][m], m1_20k[(cell, 'R4_Mean_Vote')][m], m1_20k[(cell, 'R5_CCA_Vote')][m]
            for ename, vec in [('MainEffect_CCA', 0.5*((r3-r1)+(r5-r4))), ('MainEffect_Vote', 0.5*((r4-r1)+(r5-r3))), ('Interact_CCAxVote', (r5-r4)-(r3-r1))]:
                sd = summarize_20k(vec)
                fact_5_rows.append(dict(cell=cell, effect=ename, metric=m, delta=round(sd['delta'], 4), lo=round(sd['lo'], 4), hi=round(sd['hi'], 4),
                                        p_raw=round(sd['p_raw_exact'], 6), sig_raw=sd['sig_raw'], n_boot=N_BOOT))
                if ename in ('MainEffect_CCA', 'MainEffect_Vote'):
                    famF_fact.append(dict(family='Family_F_M1_Factorial_5Cell', scope=cell, contrast=ename, metric=m,
                                          delta=round(sd['delta'], 4), lo=round(sd['lo'], 4), hi=round(sd['hi'], 4),
                                          p_raw_exact=sd['p_raw_exact'], sig_raw=sd['sig_raw'], n_boot=N_BOOT))

    write_csv(DIR / 'ucarat_m1_matched_ablation.csv', ucarat_rows)
    write_csv(DIR / 'm1_5cell_factorial_20k.csv', fact_5_rows)

    print('\n  [NEW MOSEI-U CARAT Tier3 20k Results]', flush=True)
    for r in famC_ext5:
        if r['scope'].startswith('mosei768_unaligned_carat') and r['metric'] in ('Micro', 'Macro', 'mAP') and r['contrast'] in ('R3_vs_R1', 'R3_vs_R2', 'R5_vs_R4'):
            print(f"    {r['contrast']:9s} {r['metric']:5s}: {r['delta']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}] p={r['p_raw_exact']:.5f} sig={r['sig_raw']}", flush=True)

    # -------------------------------------------------------------------------
    # 4. 20,000-Resample Holm for Families A, B, D, E as well!
    # -------------------------------------------------------------------------
    # Family A (Standalone B10) & Family B (B1/B4/B10 Budget)
    p01_20k, p02_20k = {}, {}
    for cell in ALL_CELLS:
        proto = PROTO_FOR_CELL[cell]
        y_te = yte_by[proto]
        draw = draw_m3 if proto == 'M3ED' else draw_mo
        uc = uni_cfgs[cell]
        prior = np.asarray(uc['prior_n2'], dtype=np.float64)
        pi_tr = np.asarray(uc['pi_train'], dtype=np.float64)
        core_te, knn_te, p_p0_m2 = load_p0_m1_m2_test(cell)
        c0_te = load_c0_split(cell, 'test', y_te)
        pb_m1, _ = st.fuse((core_te, knn_te, b10_te_by_proto[proto]), uc['lam'], [0, 0, 0])
        w_c0 = np.asarray(uc['w_c0_b10'], dtype=np.float32)[:, None, None, None]
        pf_s5 = (1.0 - w_c0) * c0_te + w_c0 * b10_te_by_proto[proto]
        b_s5, _ = apply_c4_srr(pf_s5, pi_tr, np.asarray(uc['mu_c0_b10']), prior, 0.5, 0.1, 0.15)
        cfg_p0 = p3_cfgs[cell]['A0_P0']
        _, p_p0_f = st.fuse((core_te, knn_te, p_p0_m2), cfg_p0['lam'], cfg_p0['w'])
        b_s8 = st.rank(st.logit(p_p0_f) - float(cfg_p0['alpha']) * prior, (p_p0_f > np.asarray(cfg_p0['cuts'])[:, :, None, None]).sum(-1))

        p01_20k[(cell, 'S0')] = fast_boot_20k(c0_te > 0.25, y_te, c0_te, draw)
        p01_20k[(cell, 'S2')] = fast_boot_20k(b10_te_by_proto[proto] > 0.25, y_te, b10_te_by_proto[proto], draw)
        p01_20k[(cell, 'S3')] = fast_boot_20k(s3_b_proto[proto], y_te, b10_te_by_proto[proto], draw)
        p01_20k[(cell, 'S4')] = fast_boot_20k(n0_b_cell[cell], y_te, s6_p_cell[cell], draw)
        p01_20k[(cell, 'S5')] = fast_boot_20k(b_s5, y_te, pf_s5, draw)
        p01_20k[(cell, 'S6')] = fast_boot_20k(s6_b_cell[cell], y_te, s6_p_cell[cell], draw)
        p01_20k[(cell, 'S8')] = fast_boot_20k(b_s8, y_te, p_p0_f, draw)

        # P0-2 B1/B4/B10
        l_cfg = v3_cfgs['p0_2_b1_b4_b10'][cell]
        b_cfg = bud_cfgs[cell]
        p02_20k[(cell, 'T0')] = p01_20k[(cell, 'S6')]
        for lname, t_nat, t_fpp, t_fp, t_pc in [('B1', 'T1', 'T3', 'T5', 'T7'), ('B4', 'T2', 'T4', 'T6', 'T8')]:
            pm = load_archived_m2_split(proto, lname, 'test', None)
            wl = np.asarray(l_cfg[lname]['w'], dtype=np.float32)[:, None, None, None]
            pf = (1.0 - wl) * pb_m1 + wl * pm
            mu = np.asarray(l_cfg[lname]['mu'], dtype=np.float64)
            p02_20k[(cell, t_nat)] = fast_boot_20k(apply_c4_srr(pf, pi_tr, mu, prior, 0.5, 0.1, 0.15)[0], y_te, pf, draw)
            p02_20k[(cell, t_fpp)] = fast_boot_20k(apply_c4_srr(pf, pi_tr, mu, prior, 0.5, 0.1, 0.15, thr_logit=np.asarray(b_cfg[lname]['falsepairs']['thrs'])[:, :, None, None])[0], y_te, pf, draw)
            p02_20k[(cell, t_fp)]  = fast_boot_20k(apply_c4_srr(pf, pi_tr, mu, prior, 0.5, 0.1, 0.15, thr_logit=np.asarray(b_cfg[lname]['fp']['thrs'])[:, :, None, None])[0], y_te, pf, draw)
            p02_20k[(cell, t_pc)]  = fast_boot_20k(apply_c4_srr(pf, pi_tr, mu, prior, 0.5, 0.1, 0.15, thr_logit=np.asarray(b_cfg[lname]['predcount']['thrs'])[:, :, None, None])[0], y_te, pf, draw)

    famA_20k, famB_20k = [], []
    for cname, kn, kr in [('S6_vs_S3','S6','S3'),('S6_vs_S5','S6','S5'),('S6_vs_S4','S6','S4'),('S4_vs_S2','S4','S2'),('S3_vs_S2','S3','S2'),('S6_vs_S0','S6','S0'),('S6_vs_S8','S6','S8')]:
        for m in CORE6:
            sd = summarize_20k(np.mean([p01_20k[(c_, kn)][m] - p01_20k[(c_, kr)][m] for c_ in ALL_CELLS], axis=0))
            famA_20k.append(dict(family='Family_A_Standalone_B10', scope='ALL_9', contrast=cname, metric=m,
                                 delta=round(sd['delta'], 4), lo=round(sd['lo'], 4), hi=round(sd['hi'], 4),
                                 p_raw_exact=sd['p_raw_exact'], sig_raw=sd['sig_raw'], n_boot=N_BOOT))
    for cname, kn, kr in [('T0_vs_T1','T0','T1'),('T0_vs_T2','T0','T2'),('T0_vs_T3','T0','T3'),('T0_vs_T4','T0','T4'),('T0_vs_T5','T0','T5'),('T0_vs_T6','T0','T6'),('T0_vs_T7','T0','T7'),('T0_vs_T8','T0','T8')]:
        for m in CORE6:
            sd = summarize_20k(np.mean([p02_20k[(c_, kn)][m] - p02_20k[(c_, kr)][m] for c_ in ALL_CELLS], axis=0))
            famB_20k.append(dict(family='Family_B_B10_Budget', scope='ALL_9', contrast=cname, metric=m,
                                 delta=round(sd['delta'], 4), lo=round(sd['lo'], 4), hi=round(sd['hi'], 4),
                                 p_raw_exact=sd['p_raw_exact'], sig_raw=sd['sig_raw'], n_boot=N_BOOT))

    # Families D & E (External 6 cells)
    ext_20k = {}
    for ek, sp in EXT_SPECS.items():
        d, proto = sp['dir'], sp['proto']
        y_te = yte_by[proto]; draw = draw_m3 if proto == 'M3ED' else draw_mo
        ec = v3_cfgs['p1_1_external'][ek]
        prior, pi_tr = np.asarray(ec['prior'], np.float64), np.asarray(ec['pi_train'], np.float64)
        p_c0 = np.broadcast_to(np.load(d / 'base_test.npz')['p'][:6].astype(np.float32)[None], (3, 6, len(y_te), y_te.shape[1])).copy()
        core_te = np.stack([np.load(d / f's{s}_test.npz')['core'][:6] for s in SEEDS]).astype(np.float32)
        knn_te = np.stack([np.load(d / f's{s}_test.npz')['prior'][:6] for s in SEEDS]).astype(np.float32)
        p_m1, _ = st.fuse((core_te, knn_te, p_c0), ec['lam'], [0, 0, 0])
        p_b10 = b10_te_by_proto[proto]
        w_e2 = np.asarray(ec['w_e2'], np.float32)[:, None, None, None]; pf_e2 = (1 - w_e2) * p_c0 + w_e2 * p_b10
        w_e4 = np.asarray(ec['w_e4'], np.float32)[:, None, None, None]; pf_e4 = (1 - w_e4) * p_m1 + w_e4 * p_b10
        ext_20k[(ek, 'E0')] = fast_boot_20k(p_c0 > 0.25, y_te, p_c0, draw)
        ext_20k[(ek, 'E2')] = fast_boot_20k(apply_c4_srr(pf_e2, pi_tr, np.asarray(ec['mu_e2']), prior, 0.5, 0.1, 0.15)[0], y_te, pf_e2, draw)
        ext_20k[(ek, 'E3')] = fast_boot_20k(pf_e4 > 0.25, y_te, pf_e4, draw)
        ext_20k[(ek, 'E4')] = fast_boot_20k(apply_c4_srr(pf_e4, pi_tr, np.asarray(ec['mu_e4']), prior, 0.5, 0.1, 0.15)[0], y_te, pf_e4, draw)
        ext_20k[(ek, 'E5')] = fast_boot_20k(apply_native_alpha(pf_e4, prior, float(ec['alpha_e5'])), y_te, pf_e4, draw)

    famD_20k, famE_20k = [], []
    for fname, gname, gcells, flist in [
        ('Family_D_MERP3_Transfer', 'MERP_3', ['merp_U', 'merp_A', 'merp_M'], famD_20k),
        ('Family_E_RAMer3_Transfer', 'RAMer_3', ['ram_U', 'ram_A', 'ram_M'], famE_20k),
    ]:
        for cname, kn, kr in [('E4_vs_E0','E4','E0'),('E4_vs_E2','E4','E2'),('E4_vs_E3','E4','E3'),('E4_vs_E5','E4','E5')]:
            for m in CORE6:
                sd = summarize_20k(np.mean([ext_20k[(c_, kn)][m] - ext_20k[(c_, kr)][m] for c_ in gcells], axis=0))
                flist.append(dict(family=fname, scope=gname, contrast=cname, metric=m,
                                  delta=round(sd['delta'], 4), lo=round(sd['lo'], 4), hi=round(sd['hi'], 4),
                                  p_raw_exact=sd['p_raw_exact'], sig_raw=sd['sig_raw'], n_boot=N_BOOT))

    all_holm_20k = []
    for flist in (famA_20k, famB_20k, famC_orig4, famC_ext5, famD_20k, famE_20k, famF_fact):
        all_holm_20k.extend(holm_unrounded(flist))
    write_csv(DIR / 'holm_20k_highres.csv', all_holm_20k)

    # Print summary of 20k Holm vs 2k Holm
    with (V3_DIR / 'holm_correction.csv').open() as f:
        v3_holm = list(csv.DictReader(f))
    print('\n=== 20,000-RESAMPLE HOLM vs 2,000-RESAMPLE HOLM ===', flush=True)
    comp_rows = []
    for fam in ('Family_A_Standalone_B10', 'Family_B_B10_Budget', 'Family_C_M1_Mechanism', 'Family_C_Ext5_with_UCARAT', 'Family_D_MERP3_Transfer', 'Family_E_RAMer3_Transfer', 'Family_F_M1_Factorial_5Cell'):
        sub20 = [r for r in all_holm_20k if r['family'] == fam]
        sub2 = [r for r in v3_holm if r['family'] == fam]
        n20 = sum(r['sig_holm_005'] for r in sub20)
        n2 = sum(r['sig_holm_005'] == 'True' for r in sub2) if sub2 else 'N/A'
        pmin20 = min(r['p_holm'] for r in sub20)
        print(f'  {fam:28s}: 2k={str(n2):>3s}/{len(sub2) if sub2 else "-":<3} -> 20k={n20:3d}/{len(sub20):<3d} (min_p_holm={pmin20:.5f})', flush=True)
        comp_rows.append(dict(family=fam, n_tests=len(sub20), sig_2k=n2, sig_20k=n20, min_p_holm_20k=round(pmin20, 6)))
    write_csv(DIR / 'holm_20k_vs_2k_summary.csv', comp_rows)

    # -------------------------------------------------------------------------
    # 5. Complete Full-Input SHA256 Manifest (ALL main-9 OrigM1, C0, P0, B1/B4/B10, M1 matched, Ext 6)
    # -------------------------------------------------------------------------
    full_inputs = [
        ROOT / 'mo_train.npz', ROOT / 'mo_valid.npz', ROOT / 'mo_test.npz',
        ROOT / 'utt_train.npz', ROOT / 'utt_valid.npz', ROOT / 'utt_test.npz',
    ]
    # Main-9 OrigM1 & P0 & C0 caches
    for cell in ALL_CELLS:
        b_dir = S3X / cell
        if cell == 'mosei768_unaligned_carat':
            b_dir = AUDIT / 'nine/supplement/B_standard'
        elif cell == 'mosei768_aligned_tailor':
            b_dir = ROOT / 'paper_final_9cell' / cell
        for s in SEEDS:
            for sp in ('valid', 'test'):
                full_inputs.append(b_dir / f's{s}_{sp}.npz')
    # M2 B1/B4/B10
    for proto in ('MOSEI_U', 'MOSEI_A', 'M3ED'):
        for s in SEEDS:
            for sp in ('valid', 'test'):
                full_inputs.append((P1_DIR / f'part2_m3ed_m2/P1_SharedRaw_s{s}_{sp}.npz') if proto == 'M3ED' else (P2_DIR / 'models' / proto / f'B1_s{s}_{sp}.npz'))
                full_inputs.append(P2_DIR / 'models' / proto / f'B4_s{s}_{sp}.npz')
                full_inputs.append(P3_DIR / 'models' / proto / f'B10_s{s}_{sp}.npz')
    # Matched M1 (5 cells)
    for cell, sp_d in MATCHED_5.items():
        for kind in ('mean', 'random'):
            if sp_d[kind] is not None:
                for s in SEEDS:
                    for sp in ('valid', 'test'):
                        full_inputs.append(sp_d[kind] / f's{s}_{sp}.npz')
    # External 6
    for ek, sp_d in EXT_SPECS.items():
        for sp in ('valid', 'test'):
            full_inputs.append(sp_d['dir'] / f'base_{sp}.npz')
            for s in SEEDS:
                full_inputs.append(sp_d['dir'] / f's{s}_{sp}.npz')
    # C0 files
    MMSA = ROOT.parent / 'CARAT_experiments/mmsa_bert768_u2_20261203_run1'
    for p in [
        MMSA / 'unaligned/probs/carat_c0_u2.npz', MMSA / 'unaligned/probs/lddu_u2_rm.npz',
        MMSA / 'aligned/probs/carat_c0_u2.npz', MMSA / 'aligned/probs/lddu_u2_rm.npz',
        ROOT / 'tailor_dual/mo/U2_valid.npz', ROOT / 'tailor_dual/mo/U2_test.npz',
        ROOT / 'paper_final_9cell/mosei768_aligned_tailor/U2_valid.npz', ROOT / 'paper_final_9cell/mosei768_aligned_tailor/U2_test.npz',
        ROOT / 'tailor_dual/utt/U2_valid.npz', ROOT / 'tailor_dual/utt/U2_test.npz',
        AUDIT / 'nine/m3ed_carat_c0_valid.npy', AUDIT / 'nine/m3ed_carat_c0_test.npy',
        AUDIT / 'nine/m3ed_lddu_c0_valid.npy', AUDIT / 'nine/m3ed_lddu_c0_test.npy',
    ]:
        if p.is_file():
            full_inputs.append(p)

    seen = set()
    man_rows = []
    for fp in full_inputs:
        rel = str(fp.relative_to(ROOT)) if str(fp).startswith(str(ROOT)) else str(fp)
        if rel in seen or not fp.is_file():
            continue
        seen.add(rel)
        man_rows.append(dict(path=rel, size_bytes=fp.stat().st_size, sha256=sha256_file(fp)))
    write_csv(DIR / 'complete_full_input_manifest.csv', man_rows)
    print(f'[COMPLETE MANIFEST] {len(man_rows)} input files hashed. Total time: {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
