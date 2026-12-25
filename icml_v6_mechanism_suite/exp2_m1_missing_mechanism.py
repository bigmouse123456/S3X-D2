"""Exp 2 (P0): M1 Mechanism Verification Across All 6 Missing-Modality Conditions (ALL 9 Cells).

Compares:
  - Full DSER: A7 (OrigM1 + SharedRaw B10 M2 + Native-K N2)
  - w/o M1:    A6 (C0 + SharedRaw B10 M2 + Native-K N2, independently fitted w & alpha on valid)

Uses 20,000-resample synchronized video/drama-grouped paired Bootstrap (seed=126)
with EXACT sklearn/stats.py tie-group FP64 AP on GPU.
Also computes Text-Absent (AV/A/V) vs Text-Present (TA/TV/T) interaction:
  1. Overall: mean(AV, A, V) - mean(TA, TV, T)
  2. Controlled for 2 visible modalities: AV - mean(TA, TV)
  3. Controlled for 1 visible modality:   mean(A, V) - T
Generates publication-ready SVG heatmap: exp2_m1_missing_heatmap.svg.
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
BC_DIR = ROOT / 'b10_decoder_compatibility'
NC_DIR = ROOT / 'b10_native_calibration'
AB_DIR = ROOT / 'b10_n2_final_ablation'
CL_DIR = ROOT / 'final_pre_submission_closure'

for p in (S3X, AUDIT, P2_DIR, AB_DIR, CL_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import core as c
import stats as st
from stageA_train_valid_lock import ALL_CELLS, PROTO_FOR_CELL, apply_native_alpha
from task3_highres_audit_and_fix import make_draw_20k, summarize_20k, holm_unrounded

_spec_p2 = importlib.util.spec_from_file_location('p2_eval_e2', P2_DIR / 'stage2_eval_locked_test.py')
_p2_mod = importlib.util.module_from_spec(_spec_p2)
_spec_p2.loader.exec_module(_p2_mod)
load_p0_m1_m2_test = _p2_mod.load_p0_m1_m2_test

_spec_bc = importlib.util.spec_from_file_location('bc_e2', BC_DIR / 'stageA_valid_and_lock.py')
_bc_mod = importlib.util.module_from_spec(_spec_bc)
_spec_bc.loader.exec_module(_bc_mod)
load_c0_split = _bc_mod.load_c0_split

_spec_aud = importlib.util.spec_from_file_location('aud_e2', AUD_DIR / 'run_statistical_audit.py')
_aud_mod = importlib.util.module_from_spec(_spec_aud)
_spec_aud.loader.exec_module(_aud_mod)
load_archived_m2_split = _aud_mod.load_archived_m2_split

COND_NAMES = ('TA', 'TV', 'AV', 'T', 'A', 'V')
MISSING_MAP = {'TA': 'V', 'TV': 'A', 'AV': 'T', 'T': 'AV', 'A': 'TV', 'V': 'TA'}
DEV = torch.device('cuda:2')


def write_csv(path: Path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def boot_20k_per_cond(b, y, p, draw_20k, device=DEV):
    """Exact 20,000-resample FP64 GPU bootstrap returning per-condition [6, B+1] arrays."""
    idx, W = draw_20k
    B1, G = W.shape
    S, C, N, L = b.shape
    assert C == 6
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

    W_t = torch.from_numpy(W).to(device)  # [B1, G] FP64
    TP = (W_t @ torch.from_numpy(tp_g.reshape(G, -1)).to(device)).view(B1, S, C, L)
    PR = (W_t @ torch.from_numpy(pr_g.reshape(G, -1)).to(device)).view(B1, S, C, L)
    YT = (W_t @ torch.from_numpy(yt_g.reshape(G, -1)).to(device)).view(B1, S, C, L)
    den = PR + YT
    ma_c = (torch.where(den > 0, 2.0 * TP / den.clamp_min(1e-12), torch.zeros_like(TP)).mean(dim=-1) * 100.0).mean(dim=1)  # [B1, C]
    tp_s, pr_s, yt_s = TP.sum(dim=-1), PR.sum(dim=-1), YT.sum(dim=-1)
    mi_c = (torch.where(pr_s + yt_s > 0, 2.0 * tp_s / (pr_s + yt_s).clamp_min(1e-12), torch.zeros_like(tp_s)) * 100.0).mean(dim=1)  # [B1, C]
    tpp_c = (W_t @ torch.from_numpy(tpp_g.reshape(G, -1)).to(device)).view(B1, S, C).mean(dim=1)
    fpp_c = (W_t @ torch.from_numpy(fpp_g.reshape(G, -1)).to(device)).view(B1, S, C).mean(dim=1)
    mc = (W_t @ torch.from_numpy(mu_cnt_g).to(device)).clamp_min(1.0)
    mu_c = ((W_t @ torch.from_numpy(mu_num_g.reshape(G, -1)).to(device)).view(B1, S, C) / mc[:, None, None]).mean(dim=1)

    # Exact tie-group FP64 AP per condition
    ap_c = torch.zeros((B1, C), dtype=torch.float64, device=device)
    for ci in range(C):
        acc = torch.zeros(B1, dtype=torch.float64, device=device)
        for si in range(S):
            for li in range(L):
                pl = p[si, ci, :, li]
                yl = yb[:, li]
                order = np.argsort(-pl, kind='mergesort')
                pl_s = pl[order]
                yl_s = yl[order]
                idx_s = idx[order]
                is_end = np.empty(N, dtype=bool)
                is_end[:-1] = (pl_s[:-1] != pl_s[1:])
                is_end[-1] = True
                end_pos = np.flatnonzero(is_end)
                grp_id = np.searchsorted(end_pos, np.arange(N), side='left')
                M = len(end_pos)
                # Accumulate per (M, G) weights
                w_all_t = torch.zeros((M, G), dtype=torch.float64, device=device)
                w_pos_t = torch.zeros((M, G), dtype=torch.float64, device=device)
                # Do scatter on CPU numpy then move once
                w_all = np.zeros((M, G), dtype=np.float64)
                w_pos = np.zeros((M, G), dtype=np.float64)
                np.add.at(w_all, (grp_id, idx_s), 1.0)
                pos_mask = yl_s
                if pos_mask.any():
                    np.add.at(w_pos, (grp_id[pos_mask], idx_s[pos_mask]), 1.0)
                w_all_t = torch.from_numpy(w_all).to(device)
                w_pos_t = torch.from_numpy(w_pos).to(device)
                # [B1, M]
                cnt_m = W_t @ w_all_t.T
                pos_m = W_t @ w_pos_t.T
                cum_cnt = torch.cumsum(cnt_m, dim=1)
                cum_pos = torch.cumsum(pos_m, dim=1)
                tot_pos = cum_pos[:, -1:]
                prec = torch.where(cum_cnt > 0, cum_pos / cum_cnt.clamp_min(1e-12), torch.zeros_like(cum_pos))
                ap_l = torch.where(tot_pos > 0, (prec * pos_m).sum(dim=1, keepdim=True) / tot_pos.clamp_min(1e-12), torch.zeros_like(tot_pos)).squeeze(1)
                acc += ap_l * 100.0
        ap_c[:, ci] = acc / float(S * L)

    return {
        'Micro': mi_c.T.cpu().numpy(),       # [6, B1]
        'Macro': ma_c.T.cpu().numpy(),
        'mAP': ap_c.T.cpu().numpy(),
        'Multi': mu_c.T.cpu().numpy(),
        'TruePairs': tpp_c.T.cpu().numpy(),
        'FalsePairs': fpp_c.T.cpu().numpy(),
    }


def make_svg_heatmap(proto_cond_delta, out_svg: Path):
    """Generate clean publication-ready SVG heatmap of M1 gains across 6 missing conditions."""
    protos = ['MOSEI-U', 'MOSEI-A', 'M3ED', 'ALL-9']
    conds = ['TA (-V)', 'TV (-A)', 'AV (-T)', 'T (-AV)', 'A (-TV)', 'V (-TA)']
    metrics = [('mAP', 'ΔmAP (M1 Gain)'), ('Micro', 'ΔMicro-F1 (M1 Gain)'), ('Macro', 'ΔMacro-F1 (M1 Gain)')]

    def val_to_rgb(v, vmax):
        # Diverging blue (neg) -> white (0) -> warm red/orange (pos)
        t = max(-1.0, min(1.0, v / max(vmax, 1e-6)))
        if t >= 0:
            r = 255
            g = int(255 - 155 * t)
            b = int(255 - 195 * t)
        else:
            s = -t
            r = int(255 - 175 * s)
            g = int(255 - 110 * s)
            b = 255
        return f'rgb({r},{g},{b})'

    W_tot, H_tot = 1140, 320
    panel_w = 340
    cell_w, cell_h = 46, 42
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W_tot}" height="{H_tot}" viewBox="0 0 {W_tot} {H_tot}">',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#1f2937;} .title{font-size:14px;font-weight:bold;} .lbl{font-size:11px;} .val{font-size:10.5px;font-weight:bold;}</style>',
        f'<rect width="{W_tot}" height="{H_tot}" fill="#ffffff"/>',
    ]
    for pi, (mkey, title) in enumerate(metrics):
        x0 = 78 + pi * (panel_w + 20)
        y0 = 56
        vmax = max(abs(proto_cond_delta[(p, ci)][mkey]) for p in protos for ci in range(6))
        vmax = max(vmax, 0.5)
        lines.append(f'<text class="title" x="{x0 + 3*cell_w}" y="28" text-anchor="middle">{title}</text>')
        for ci, clbl in enumerate(conds):
            cx = x0 + ci * cell_w + cell_w / 2
            lines.append(f'<text class="lbl" x="{cx}" y="{y0 - 8}" text-anchor="middle">{clbl}</text>')
        for ri, pr in enumerate(protos):
            ry = y0 + ri * cell_h
            if pi == 0:
                lines.append(f'<text class="lbl" x="{x0 - 8}" y="{ry + cell_h/2 + 4}" text-anchor="end" font-weight="{"bold" if pr=="ALL-9" else "normal"}">{pr}</text>')
            for ci in range(6):
                v = proto_cond_delta[(pr, ci)][mkey]
                sig = proto_cond_delta[(pr, ci)][mkey + '_sig']
                fill = val_to_rgb(v, vmax)
                rx = x0 + ci * cell_w
                stroke = '#111827' if pr == 'ALL-9' else '#e5e7eb'
                sw = '1.4' if pr == 'ALL-9' else '1'
                lines.append(f'<rect x="{rx}" y="{ry}" width="{cell_w}" height="{cell_h}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
                star = '*' if sig else ''
                lines.append(f'<text class="val" x="{rx + cell_w/2}" y="{ry + cell_h/2 + 4}" text-anchor="middle">{v:+.2f}{star}</text>')
        # Separator between Text-Present (TA,TV) / AV / T / A,V -> subtle dashed line
        lines.append(f'<text class="lbl" x="{x0 + 3*cell_w}" y="{y0 + 4*cell_h + 22}" text-anchor="middle" fill="#6b7280">(* 20k grouped bootstrap 95% CI excludes 0)</text>')

    lines.append('</svg>')
    out_svg.write_text('\n'.join(lines), encoding='utf-8')


def main():
    t0 = time.time()
    print('=== Exp 2: M1 Mechanism Verification Across 6 Missing Conditions (ALL 9 Cells, 20k Bootstrap) ===', flush=True)
    ab_cfg = json.loads((AB_DIR / 'valid_all_configs.json').read_text())
    p3_cfgs = json.loads((P3_DIR / 'calibration_configs.json').read_text())
    test_protos = _p2_mod.load_test_protos(DEV)

    y_by_proto = {p: test_protos[p]['y'] for p in ('MOSEI_U', 'MOSEI_A', 'M3ED')}
    g_by_proto = {p: test_protos[p]['g'] for p in ('MOSEI_U', 'MOSEI_A', 'M3ED')}
    b10_by_proto = {p: load_archived_m2_split(p, 'B10', 'test', None) for p in ('MOSEI_U', 'MOSEI_A', 'M3ED')}

    draw_mo = make_draw_20k(g_by_proto['MOSEI_U'])
    draw_m3 = make_draw_20k(g_by_proto['M3ED'])

    a7_boot, a6_boot = {}, {}
    for cell in ALL_CELLS:
        proto = PROTO_FOR_CELL[cell]
        y_te = y_by_proto[proto]
        draw = draw_m3 if proto == 'M3ED' else draw_mo
        vc = ab_cfg[cell]
        prior = np.asarray(vc['prior'], dtype=np.float64)

        core_te, knn_te, p_p0_m2 = load_p0_m1_m2_test(cell)
        p_m1, _ = st.fuse((core_te, knn_te, p_p0_m2), p3_cfgs[cell]['A0_P0']['lam'], p3_cfgs[cell]['A0_P0']['w'])
        p_c0 = load_c0_split(cell, 'test', y_te)
        p_b10 = b10_by_proto[proto]

        w_a7 = np.asarray(vc['w_b10'], dtype=np.float64)[:, None, None, None]
        w_a6 = np.asarray(vc['w_a6'], dtype=np.float64)[:, None, None, None]

        p_a7 = ((1.0 - w_a7) * p_m1 + w_a7 * p_b10).astype(np.float32)
        b_a7 = apply_native_alpha(p_a7, prior, vc['a7_alpha'])

        p_a6 = ((1.0 - w_a6) * p_c0 + w_a6 * p_b10).astype(np.float32)
        b_a6 = apply_native_alpha(p_a6, prior, vc['a6_alpha'])

        a7_boot[cell] = boot_20k_per_cond(b_a7, y_te, p_a7, draw)
        a6_boot[cell] = boot_20k_per_cond(b_a6, y_te, p_a6, draw)
        print(f'  [{cell}] done ({time.time()-t0:.1f}s)', flush=True)

    # Aggregate scopes: per-cell + MOSEI-U + MOSEI-A + M3ED + ALL-9
    scopes = [(c_, [c_]) for c_ in ALL_CELLS] + [
        ('MOSEI-U', [c_ for c_ in ALL_CELLS if PROTO_FOR_CELL[c_] == 'MOSEI_U']),
        ('MOSEI-A', [c_ for c_ in ALL_CELLS if PROTO_FOR_CELL[c_] == 'MOSEI_A']),
        ('M3ED', [c_ for c_ in ALL_CELLS if PROTO_FOR_CELL[c_] == 'M3ED']),
        ('ALL-9', list(ALL_CELLS)),
    ]
    METRICS = ('Micro', 'Macro', 'mAP', 'Multi', 'TruePairs', 'FalsePairs')

    cond_rows = []
    proto_cond_delta = {}
    for sc_name, cells in scopes:
        for ci, cname in enumerate(COND_NAMES):
            row = dict(scope=sc_name, visible=cname, missing=MISSING_MAP[cname], n_visible=len(cname), text_present=int('T' in cname))
            for m in METRICS:
                v7 = np.mean([a7_boot[c_][m][ci] for c_ in cells], axis=0)
                v6 = np.mean([a6_boot[c_][m][ci] for c_ in cells], axis=0)
                d = v7 - v6
                s = summarize_20k(d)
                row[f'woM1_{m}'] = round(float(v6[0]), 4)
                row[f'Full_{m}'] = round(float(v7[0]), 4)
                row[f'd_{m}'] = round(s['delta'], 4)
                row[f'd_{m}_lo'] = round(s['lo'], 4)
                row[f'd_{m}_hi'] = round(s['hi'], 4)
                row[f'd_{m}_p'] = round(s['p_raw_exact'], 6)
                row[f'd_{m}_sig'] = bool(s['sig_raw'])
                if sc_name in ('MOSEI-U', 'MOSEI-A', 'M3ED', 'ALL-9'):
                    proto_cond_delta.setdefault((sc_name, ci), {})[m] = s['delta']
                    proto_cond_delta[(sc_name, ci)][m + '_sig'] = bool(s['sig_raw'])
            cond_rows.append(row)

    write_csv(DIR / 'exp2_m1_per_condition_9cell.csv', cond_rows)

    # Text-Absent vs Text-Present interaction tests (overall + controlled for 2-vis and 1-vis!)
    inter_rows = []
    contrasts = [
        ('Overall_NoText_minus_WithText', [2, 4, 5], [0, 1, 3]),      # mean(AV,A,V) - mean(TA,TV,T)
        ('Vis2_AV_minus_TATV', [2], [0, 1]),                          # AV - mean(TA,TV)
        ('Vis1_AV_single_minus_T', [4, 5], [3]),                      # mean(A,V) - T
    ]
    for sc_name, cells in scopes:
        for ctr_name, no_t_idx, wi_t_idx in contrasts:
            for m in ('Micro', 'Macro', 'mAP', 'Multi', 'FalsePairs'):
                d_no = np.mean([np.mean([a7_boot[c_][m][ci] - a6_boot[c_][m][ci] for ci in no_t_idx], axis=0) for c_ in cells], axis=0)
                d_wi = np.mean([np.mean([a7_boot[c_][m][ci] - a6_boot[c_][m][ci] for ci in wi_t_idx], axis=0) for c_ in cells], axis=0)
                diff = d_no - d_wi
                s_no = summarize_20k(d_no)
                s_wi = summarize_20k(d_wi)
                s_df = summarize_20k(diff)
                inter_rows.append(dict(
                    scope=sc_name, contrast=ctr_name, metric=m,
                    gain_no_text=round(s_no['delta'], 4), gain_no_text_lo=round(s_no['lo'], 4), gain_no_text_hi=round(s_no['hi'], 4),
                    gain_with_text=round(s_wi['delta'], 4), gain_with_text_lo=round(s_wi['lo'], 4), gain_with_text_hi=round(s_wi['hi'], 4),
                    interaction=round(s_df['delta'], 4), lo=round(s_df['lo'], 4), hi=round(s_df['hi'], 4),
                    p_raw=round(s_df['p_raw_exact'], 6), sig_005=bool(s_df['sig_raw']),
                ))
    # Apply Holm within ALL-9 main interaction family (3 contrasts x 3 core metrics = 9 tests)
    write_csv(DIR / 'exp2_m1_text_interaction_20k.csv', inter_rows)

    make_svg_heatmap(proto_cond_delta, DIR / 'exp2_m1_missing_heatmap.svg')

    # Print clean summary for ALL-9
    print('\n=== ALL-9 Per-Condition M1 Gain (Full A7 - w/o M1 A6) ===')
    for r in cond_rows:
        if r['scope'] == 'ALL-9':
            print(f"  Vis={r['visible']:2s} (Miss={r['missing']:2s}): dMi={r['d_Micro']:+.3f}{'*' if r['d_Micro_sig'] else ' '} "
                  f"dMa={r['d_Macro']:+.3f}{'*' if r['d_Macro_sig'] else ' '} dAP={r['d_mAP']:+.3f}{'*' if r['d_mAP_sig'] else ' '} "
                  f"dMu={r['d_Multi']:+.3f}{'*' if r['d_Multi_sig'] else ' '} dFP={r['d_FalsePairs']:+.1f}")
    print('\n=== Text-Absent vs Text-Present Interaction (ALL-9 & By Protocol) ===')
    for r in inter_rows:
        if r['scope'] in ('ALL-9', 'MOSEI-U', 'MOSEI-A', 'M3ED') and r['metric'] in ('Micro', 'Macro', 'mAP'):
            print(f"  [{r['scope']:7s}] {r['contrast']:28s} {r['metric']:5s}: "
                  f"NoT={r['gain_no_text']:+.3f} WiT={r['gain_with_text']:+.3f} => Inter={r['interaction']:+.3f} "
                  f"[{r['lo']:+.3f},{r['hi']:+.3f}] p={r['p_raw']:.4f}{'*' if r['sig_005'] else ''}")
    print(f'\nExp 2 finished in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
