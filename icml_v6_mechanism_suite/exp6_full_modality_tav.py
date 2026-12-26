"""Full-Modality (TAV, mask=[1,1,1]) Evaluation for Frozen DSER (OrigM1 + SharedRaw B10 M2 + Native-K N2)
across ALL 9 official settings (3 backbones x 3 protocols, 3 seeds).

Evaluates:
  - C0 (Backbone + RM @0.25, available on 6 MOSEI cells)
  - Orig (Original Backbone @0.25, available on 4 MOSEI CARAT/LDDU cells)
  - M1_Only (OrigM1 + N2 on TAV)
  - M2_Only (SharedRaw B10 M2 @0.25 on TAV)
  - DSER_Fix6Cfg (OrigM1 + B10 + N2 on TAV using locked Fix6 w & alpha, ZERO TAV refit)
  - DSER_TAVRefit (OrigM1 + B10 + N2 on TAV with lam, w, alpha refitted strictly on valid TAV)

Runs on GPU 1 (CUDA_VISIBLE_DEVICES=1).
"""
import csv
import json
import pickle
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
NINE = AUDIT / 'nine'
PF9 = ROOT / 'paper_final_9cell'
P2_DIR = ROOT / 'm2_sharedraw_phase2'
P3_DIR = ROOT / 'm2_sharedraw_phase3'
AB_DIR = ROOT / 'b10_n2_final_ablation'
SER_DIR = ROOT / 'serial_m1_m2_phase2'
MMSA = Path('/home/lyz/CARAT_experiments/mmsa_bert768_u2_20261203_run1')
MMSA_PROC = Path('/home/lyz/datasets/CMU-MOSEI/mmsa_bert/Processed')

for p in (S3X, AUDIT, P2_DIR, P3_DIR, AB_DIR, SER_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import core as c
import stats as st
from data_loader import build_mosei_history, build_m3ed_history
from m2_models import FlexibleParallelM2, val_bce_pair_obj
from raw_data_audit import mean_pool_nonzero
from stage1_train_valid_screen import ALL_CELLS, PROTO_FOR_CELL
from stageA_train_valid_lock import apply_native_alpha, boot_extended_14, summarize_boot_vec

DEV = torch.device('cuda:0')
SEEDS = (1, 2, 3)


def write_csv(path: Path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def fit_tav_lam(core_va, knn_va, y_va):
    """Fit per-seed M1 lambda on valid TAV using exact stats.py AP objective."""
    L = y_va.shape[1]
    lams = []
    for s in range(3):
        def score(v):
            p = (1.0 - v) * core_va[s] + v * knn_va[s]
            return average_precision_score(y_va, p, average='macro') + average_precision_score(y_va.ravel(), p.ravel())
        lams.append(max([i / 50.0 for i in range(19)], key=score))
    return lams


def fit_tav_w_and_alpha(p_m1_va, p_m2_va, y_va, prior):
    """Fit per-seed w via BCE+PairBCE on valid TAV, then N2 alpha in [0, 0.50] step 0.01."""
    y_t = torch.tensor(y_va, dtype=torch.float32)
    ws = []
    pf_list = []
    for s in range(3):
        best_w, best_o = 0.5, float('inf')
        for w in np.linspace(0.0, 1.0, 21):
            pf = (1.0 - w) * p_m1_va[s] + w * p_m2_va[s]
            o = val_bce_pair_obj(torch.tensor(pf[None], dtype=torch.float32), y_t)
            if o < best_o:
                best_o, best_w = o, float(w)
        ws.append(best_w)
        pf_list.append((1.0 - best_w) * p_m1_va[s] + best_w * p_m2_va[s])
    p_fus = np.stack(pf_list)[:, None, :, :].astype(np.float32)  # [3, 1, N, L]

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


@torch.no_grad()
def run_b10_m2_tav(proto: str):
    """Run frozen SharedRaw B10 M2 (3 seeds) on full modality TAV (mask=[1,1,1]) for valid & test."""
    norm = torch.load(P2_DIR / 'models' / f'{proto}_raw_norm.pt', map_location='cpu', weights_only=False)
    means, stds = norm['means'], norm['stds']
    tr_z = np.load(P2_DIR / 'cache_tv' / f'{proto}_train.npz', allow_pickle=True)
    va_z = np.load(P2_DIR / 'cache_tv' / f'{proto}_valid.npz', allow_pickle=True)
    prior_t = torch.tensor(tr_z['y'].mean(axis=0), dtype=torch.float32, device=DEV)

    X_va = [torch.tensor((va_z[m] - means[m]) / stds[m], dtype=torch.float32, device=DEV) for m in 'TAV']
    y_va = va_z['y'].astype(int)
    nb_vi = torch.tensor(va_z['nb_idx'], dtype=torch.long, device=DEV)
    nb_vv = torch.tensor(va_z['nb_val'], dtype=torch.float32, device=DEV)

    if proto in ('MOSEI_U', 'MOSEI_A'):
        nb_ei_np, nb_ev_np, g_te, y_te, _ = build_mosei_history('test')
        pkl_name = 'unaligned_50.pkl' if proto == 'MOSEI_U' else 'aligned_50.pkl'
        with (MMSA_PROC / pkl_name).open('rb') as f:
            raw_te = pickle.load(f)['test']
        T, A, V = mean_pool_nonzero(raw_te['text']), mean_pool_nonzero(raw_te['audio']), mean_pool_nonzero(raw_te['vision'])
        X_te = [torch.tensor((arr - means[m]) / stds[m], dtype=torch.float32, device=DEV) for m, arr in zip('TAV', (T, A, V))]
    else:
        nb_ei_np, nb_ev_np, g_te, y_te, _ = build_m3ed_history('test')
        u_te = np.load(ROOT / 'utt_test.npz', allow_pickle=True)
        X_te = [torch.tensor((u_te[m] - means[m]) / stds[m], dtype=torch.float32, device=DEV) for m in 'TAV']

    nb_ei = torch.tensor(nb_ei_np, dtype=torch.long, device=DEV)
    nb_ev = torch.tensor(nb_ev_np, dtype=torch.float32, device=DEV)
    dims = [int(t.shape[1]) for t in X_va]
    L = int(y_va.shape[1])

    va_out, te_out = [], []
    for s in SEEDS:
        net = FlexibleParallelM2(dims, L, prior_t).to(DEV)
        net.load_state_dict(torch.load(P3_DIR / 'models' / proto / f'B10_s{s}.pt', map_location=DEV, weights_only=True))
        net.eval()
        for X_sp, nb_i, nb_v, dst in ((X_va, nb_vi, nb_vv, va_out), (X_te, nb_ei, nb_ev, te_out)):
            N = X_sp[0].shape[0]
            m_ones = torch.ones((N, 3), dtype=torch.float32, device=DEV)
            chunks = []
            for ids in torch.arange(N, device=DEV).split(512):
                xb = [t[ids] for t in X_sp]
                nbx = [t[nb_i[ids]] for t in X_sp]
                chunks.append(torch.sigmoid(net(xb, nbx, m_ones[ids], nb_v[ids])))
            dst.append(torch.cat(chunks, dim=0).cpu().numpy().astype(np.float32))
    return dict(va=np.stack(va_out), te=np.stack(te_out), y_va=y_va, y_te=y_te, g_te=g_te)


def load_m1_tav(cell: str):
    """Load cached M1 TAV core [3, N, L] and knn [3, N, L] for valid & test."""
    z = np.load(NINE / 'aligned_core.npz' if cell == 'mosei768_aligned_tailor' else AUDIT / f'{cell}_tav.npz')
    out = {}
    for sp in ('valid', 'test'):
        core = np.stack([z[f'{sp}{s}'] for s in SEEDS]).astype(np.float32)
        knn = np.repeat(z[f'{sp}knn'][None].astype(np.float32), 3, axis=0)
        out[sp] = (core, knn)
    return out


def main():
    t0 = time.time()
    print('=== Full-Modality (TAV) Evaluation for Frozen DSER (OrigM1 + B10 + N2) Across ALL 9 Cells ===', flush=True)
    ab_cfg = json.loads((AB_DIR / 'valid_all_configs.json').read_text())
    p3_cfgs = json.loads((P3_DIR / 'calibration_configs.json').read_text())

    b10_tav = {p: run_b10_m2_tav(p) for p in ('MOSEI_U', 'MOSEI_A', 'M3ED')}
    draw_mo = st.draw(b10_tav['MOSEI_U']['g_te'], 126)
    draw_m3 = st.draw(b10_tav['M3ED']['g_te'], 126)

    rows = []
    paired_rows = []
    boot_by_cell = {c_: {} for c_ in ALL_CELLS}

    for cell in ALL_CELLS:
        proto = PROTO_FOR_CELL[cell]
        bd_p = b10_tav[proto]
        y_va, y_te = bd_p['y_va'], bd_p['y_te']
        draw = draw_m3 if proto == 'M3ED' else draw_mo
        vc = ab_cfg[cell]
        prior = np.asarray(vc['prior'], dtype=np.float64)

        m1_d = load_m1_tav(cell)
        core_va, knn_va = m1_d['valid']
        core_te, knn_te = m1_d['test']

        # 1. Refit lam, w, alpha strictly on valid TAV
        lams_tav = fit_tav_lam(core_va, knn_va, y_va)
        l_arr = np.asarray(lams_tav, dtype=np.float32)[:, None, None]
        p_m1_va_refit = (1.0 - l_arr) * core_va + l_arr * knn_va
        p_m1_te_refit = (1.0 - l_arr) * core_te + l_arr * knn_te
        ws_tav, alpha_tav = fit_tav_w_and_alpha(p_m1_va_refit, bd_p['va'], y_va, prior)
        w_tav_arr = np.asarray(ws_tav, dtype=np.float32)[:, None, None]
        p_dser_refit = ((1.0 - w_tav_arr) * p_m1_te_refit + w_tav_arr * bd_p['te'])[:, None, :, :]
        b_dser_refit = apply_native_alpha(p_dser_refit, prior, alpha_tav)

        # 2. Zero-refit using locked Fix6 (lam_2vis, w_b10, a7_alpha)
        lam_fix6 = np.asarray(p3_cfgs[cell]['A0_P0']['lam'], dtype=np.float32)[:, 0:1, None]
        p_m1_te_fix6 = (1.0 - lam_fix6) * core_te + lam_fix6 * knn_te
        w_fix6 = np.asarray(vc['w_b10'], dtype=np.float32)[:, None, None]
        p_dser_fix6 = ((1.0 - w_fix6) * p_m1_te_fix6 + w_fix6 * bd_p['te'])[:, None, :, :]
        b_dser_fix6 = apply_native_alpha(p_dser_fix6, prior, vc['a7_alpha'])

        # 3. M1_Only & M2_Only
        p_m1_only = p_m1_te_refit[:, None, :, :]
        b_m1_only = apply_native_alpha(p_m1_only, prior, vc['a5_alpha'])
        p_m2_only = bd_p['te'][:, None, :, :]
        b_m2_only = (p_m2_only > 0.25)

        arms = {
            'M1_Only': (b_m1_only, p_m1_only),
            'M2_Only_B10': (b_m2_only, p_m2_only),
            'DSER_Fix6Cfg': (b_dser_fix6, p_dser_fix6),
            'DSER_TAVRefit': (b_dser_refit, p_dser_refit),
        }

        # 4. C0 & Orig on MOSEI 6 cells
        if proto != 'M3ED':
            ds, bb = cell[9:].split('_')
            if bb == 'tailor':
                p_c0 = (np.load(PF9 / 'mosei768_aligned_tailor/U2_test.npz')['p'][6]
                        if cell == 'mosei768_aligned_tailor' else np.load(AUDIT / 'utailor.npz')['test'])
                p_c0_4 = np.repeat(p_c0[None, None].astype(np.float32), 3, axis=0)
                arms['C0_Backbone'] = (p_c0_4 > 0.25, p_c0_4)
            else:
                for nm, tag in (('C0_Backbone', 'carat_c0_u2' if bb == 'carat' else 'lddu_u2_rm'), ('Orig_Backbone', f'{bb}_orig')):
                    z = np.load(MMSA / ds / 'probs' / f'{tag}.npz')
                    assert np.array_equal(z['test_labels'].astype(int), y_te)
                    p4 = np.repeat(z['test_TAV'][None, None].astype(np.float32), 3, axis=0)
                    arms[nm] = (p4 > 0.25, p4)

        for arm_name, (b_a, p_a) in arms.items():
            bd = boot_extended_14(b_a, y_te, p_a, draw)
            boot_by_cell[cell][arm_name] = bd
            rows.append(dict(
                scope=cell, proto=proto, arm=arm_name,
                Micro=round(float(bd['Micro'][0]), 4), Macro=round(float(bd['Macro'][0]), 4),
                mAP=round(float(bd['mAP'][0]), 4), Multi=round(float(bd['Multi'][0]), 4),
                TruePairs=round(float(bd['TruePairs'][0]), 2), FalsePairs=round(float(bd['FalsePairs'][0]), 2),
            ))

    # Aggregate scopes: MOSEI-U, MOSEI-A, MOSEI-6, M3ED, ALL-9
    scopes = [
        ('MOSEI-U', [c_ for c_ in ALL_CELLS if PROTO_FOR_CELL[c_] == 'MOSEI_U']),
        ('MOSEI-A', [c_ for c_ in ALL_CELLS if PROTO_FOR_CELL[c_] == 'MOSEI_A']),
        ('MOSEI-6', [c_ for c_ in ALL_CELLS if PROTO_FOR_CELL[c_] != 'M3ED']),
        ('M3ED',    [c_ for c_ in ALL_CELLS if PROTO_FOR_CELL[c_] == 'M3ED']),
        ('ALL-9',   list(ALL_CELLS)),
    ]
    for sc_name, cells in scopes:
        common_arms = [a for a in ('C0_Backbone', 'Orig_Backbone', 'M1_Only', 'M2_Only_B10', 'DSER_Fix6Cfg', 'DSER_TAVRefit')
                       if all(a in boot_by_cell[c_] for c_ in cells)]
        for arm_name in common_arms:
            r = dict(scope=sc_name, proto=sc_name, arm=arm_name)
            for mk in ('Micro', 'Macro', 'mAP', 'Multi', 'TruePairs', 'FalsePairs'):
                vec = np.mean([boot_by_cell[c_][arm_name][mk] for c_ in cells], axis=0)
                r[mk] = round(float(vec[0]), 4)
            rows.append(r)

        # Paired diffs vs C0_Backbone (where available) and M1_Only / M2_Only_B10
        for ref_arm in ('C0_Backbone', 'M1_Only', 'M2_Only_B10'):
            if ref_arm not in common_arms:
                continue
            for new_arm in ('DSER_Fix6Cfg', 'DSER_TAVRefit'):
                for mk in ('Micro', 'Macro', 'mAP', 'Multi', 'TruePairs', 'FalsePairs'):
                    vn = np.mean([boot_by_cell[c_][new_arm][mk] for c_ in cells], axis=0)
                    vr = np.mean([boot_by_cell[c_][ref_arm][mk] for c_ in cells], axis=0)
                    sd = summarize_boot_vec(vn - vr)
                    paired_rows.append(dict(
                        scope=sc_name, contrast=f'{new_arm} - {ref_arm}', metric=mk,
                        delta=round(sd['delta'], 4), lo=round(sd['lo'], 4), hi=round(sd['hi'], 4),
                        p_raw=round(sd['p_raw'], 6), sig_005=bool(sd['sig']),
                    ))

    write_csv(DIR / 'exp6_full_modality_tav_9cell.csv', rows)
    write_csv(DIR / 'exp6_full_modality_tav_paired.csv', paired_rows)

    print('\n=== Full-Modality (TAV) Summary ===')
    for sc_name in ('MOSEI-U', 'MOSEI-A', 'MOSEI-6', 'M3ED', 'ALL-9'):
        print(f'--- {sc_name} ---')
        for r in rows:
            if r['scope'] == sc_name:
                print(f"  {r['arm']:15s}: Mi={r['Micro']:.3f} Ma={r['Macro']:.3f} mAP={r['mAP']:.3f} "
                      f"Mu={r['Multi']:.3f} TP={r['TruePairs']:.1f} FP={r['FalsePairs']:.1f}")
    print(f'\nFull-modality TAV evaluation finished in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
