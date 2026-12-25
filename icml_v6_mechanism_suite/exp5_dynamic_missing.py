"""Exp 5 (P1): Dynamic Missing-Modality Evaluation (Strict Per-Utterance Mask, Zero Leakage).

Tests on M3ED (all 3 backbones: CARAT, LDDU, TAILOR) & MOSEI-U (all 3 backbones) under 4 regimes:
  1. Static_Missing:  current Fix6 protocol (average over 6 fixed masks, history shares current mask)
  2. Dynamic_Random:  each utterance independently samples a random mask from Fix6 (averaged over 5 draws)
  3. Bursty_Missing:  contiguous runs of 3..6 utterances within each dialogue/video drop the same modality (5 draws)
  4. Text_Dropout:    text randomly drops out per utterance with p=0.5 while A/V stay visible (AV vs TAV->TA/TV/AV:
                      strictly using Fix6 masks: p=0.5 AV (text dropped), p=0.25 TA, p=0.25 TV -> every mask in Fix6!)

CRITICAL ZERO-LEAKAGE GUARANTEE:
  Every utterance i uses its OWN mask m_i for C0 and M1 (selected from precomputed Fix6 predictions at cond_idx[i]).
  Every history utterance j in M2 STRICTLY uses its OWN mask m_j (encode(x_j, m_j)), NEVER accessing any
  modality unavailable at utterance j! Verified with explicit +999.0 invisible-modality perturbation assertion == 0.0!

Compares: C0 (Backbone+RM), M1_Only (A5), w/o_M1 (A6: C0+B10+N2), Full_DSER (A7: M1+B10+N2).
Runs on GPU 3 (cuda:3).
"""
import csv
import importlib.util
import json
import pickle
import sys
import time
from collections import defaultdict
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
BC_DIR = ROOT / 'b10_decoder_compatibility'
AB_DIR = ROOT / 'b10_n2_final_ablation'
SER_DIR = ROOT / 'serial_m1_m2_phase2'
MMSA_PROC = Path('/home/lyz/datasets/CMU-MOSEI/mmsa_bert/Processed')

for p in (S3X, AUDIT, P2_DIR, P3_DIR, AB_DIR, SER_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import core as c
import stats as st
from data_loader import build_mosei_history, build_m3ed_history
from m2_models import FlexibleParallelM2
from raw_data_audit import mean_pool_nonzero
from stage1_train_valid_screen import PROTO_FOR_CELL
from stageA_train_valid_lock import apply_native_alpha

_spec_p2 = importlib.util.spec_from_file_location('p2_eval_e5', P2_DIR / 'stage2_eval_locked_test.py')
_p2_mod = importlib.util.module_from_spec(_spec_p2)
_spec_p2.loader.exec_module(_p2_mod)
load_p0_m1_m2_test = _p2_mod.load_p0_m1_m2_test

_spec_bc = importlib.util.spec_from_file_location('bc_e5', BC_DIR / 'stageA_valid_and_lock.py')
_bc_mod = importlib.util.module_from_spec(_spec_bc)
_spec_bc.loader.exec_module(_bc_mod)
load_c0_split = _bc_mod.load_c0_split

DEV = torch.device('cuda:0')
SEEDS = (1, 2, 3)
CELLS_6 = (
    'm3ed_carat', 'm3ed_lddu', 'm3ed_tailor',
    'mosei768_unaligned_carat', 'mosei768_unaligned_lddu', 'mosei768_unaligned_tailor',
)


def write_csv(path: Path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def sample_dynamic_cond_ids(regime: str, g_te: np.ndarray, draw_seed: int) -> np.ndarray:
    """Return per-utterance Fix6 condition index in {0..5} (0:TA, 1:TV, 2:AV, 3:T, 4:A, 5:V)."""
    rng = np.random.default_rng(draw_seed)
    N = len(g_te)
    if regime == 'Dynamic_Random':
        return rng.integers(0, 6, size=N)
    elif regime == 'Text_Dropout':
        # p=0.5 text dropped (AV=2); p=0.5 text kept (split equally between TA=0 and TV=1)
        u = rng.random(N)
        out = np.where(u < 0.50, 2, np.where(u < 0.75, 0, 1))
        return out.astype(np.int64)
    elif regime == 'Bursty_Missing':
        # Contiguous runs of length 3..6 within each dialogue/video share the same missing condition
        out = np.zeros(N, dtype=np.int64)
        by_g = defaultdict(list)
        for i, g in enumerate(g_te):
            by_g[g].append(i)
        for g, idxs in by_g.items():
            pos = 0
            while pos < len(idxs):
                run_len = int(rng.integers(3, 7))
                cid = int(rng.integers(0, 6))
                for k in range(pos, min(pos + run_len, len(idxs))):
                    out[idxs[k]] = cid
                pos += run_len
        return out
    raise ValueError(regime)


@torch.no_grad()
def eval_m2_dynamic(nets, X_te, nb_i, nb_v, cond_ids, fix6_f):
    """Run frozen B10 M2 with STRICT per-utterance masks: utterance i uses m_i, history neighbor j uses m_j!"""
    N = len(cond_ids)
    m_all = fix6_f[torch.tensor(cond_ids, dtype=torch.long, device=DEV)]  # [N, 3]
    out_seeds = []
    for net in nets:
        net.eval()
        # Encode EVERY utterance once with its OWN mask m_all[i] (zero leakage of unavailable modalities!)
        h_all = torch.empty((N, net.hidden), dtype=torch.float32, device=DEV)
        s_all = torch.empty((N, net.num_classes), dtype=torch.float32, device=DEV)
        for st_i in range(0, N, 512):
            en_i = min(N, st_i + 512)
            xb = [t[st_i:en_i] for t in X_te]
            h_b = net.encode(xb, m_all[st_i:en_i])
            h_all[st_i:en_i] = h_b
            s_all[st_i:en_i] = net.local_u(h_b) + net.prior_logit

        cnt = nb_v.sum(dim=1, keepdim=True)
        has_ctx = (cnt > 0).float()
        w = nb_v / cnt.clamp_min(1.0)
        h_past = (w.unsqueeze(-1) * h_all[nb_i]).sum(dim=1)
        s_past = (w.unsqueeze(-1) * s_all[nb_i]).sum(dim=1)
        mlp_out = net.ctx_delta(torch.cat([h_all, h_past, s_all, s_past, m_all, has_ctx], dim=-1))
        delta = (s_past - s_all) + 0.5 * mlp_out
        logits = s_all + net.gate[None, :] * has_ctx * delta
        out_seeds.append(torch.sigmoid(logits).cpu().numpy().astype(np.float32))
    return np.stack(out_seeds)  # [3, N, L]


def eval_metrics_1d(b_3nl, p_3nl, y_nl):
    """Compute Micro, Macro, mAP, Multi, TruePairs, FalsePairs on [3, N, L] predictions."""
    yb = (y_nl == 1)
    tp = (b_3nl & yb[None, :, :]).sum(axis=1)
    pr = b_3nl.sum(axis=1)
    yt = np.broadcast_to(yb.sum(axis=0)[None, :], tp.shape)
    den = pr + yt
    ma = np.where(den > 0, 2.0 * tp / np.maximum(1, den), 0.0).mean(axis=-1).mean() * 100.0
    tp_s, pr_s, yt_s = tp.sum(axis=-1), pr.sum(axis=-1), yt.sum(axis=-1)
    mi = np.where(pr_s + yt_s > 0, 2.0 * tp_s / np.maximum(1, pr_s + yt_s), 0.0).mean() * 100.0

    kp = b_3nl.sum(axis=-1).astype(np.float64)
    kt = (b_3nl & yb[None, :, :]).sum(axis=-1).astype(np.float64)
    tpp = (kt * (kt - 1.0) / 2.0).sum(axis=-1).mean()
    fpp = (kp * (kp - 1.0) / 2.0 - kt * (kt - 1.0) / 2.0).sum(axis=-1).mean()

    mm = (y_nl.sum(axis=-1) >= 2)
    yk = y_nl[mm].sum(axis=-1)[None, :]
    mu = np.where((kp[:, mm] + yk) > 0, 2.0 * kt[:, mm] / np.maximum(1.0, kp[:, mm] + yk), 0.0).mean() * 100.0

    aps = []
    for si in range(3):
        for li in range(y_nl.shape[1]):
            if yb[:, li].sum() > 0:
                aps.append(average_precision_score(yb[:, li], p_3nl[si, :, li]) * 100.0)
    return dict(Micro=float(mi), Macro=float(ma), mAP=float(np.mean(aps)),
                Multi=float(mu), TruePairs=float(tpp), FalsePairs=float(fpp))


def main():
    t0 = time.time()
    print('=== Exp 5: Dynamic Missing-Modality Evaluation (M3ED & MOSEI-U, Zero-Leakage Per-Utterance Masks) ===', flush=True)
    ab_cfg = json.loads((AB_DIR / 'valid_all_configs.json').read_text())
    p3_cfgs = json.loads((P3_DIR / 'calibration_configs.json').read_text())
    fix6_f = torch.stack([c.MODE_MASKS[cn] for cn in c.FIX6]).float().to(DEV)

    # Load frozen B10 M2 models & test features for M3ED and MOSEI_U
    proto_data = {}
    for proto in ('M3ED', 'MOSEI_U'):
        norm = torch.load(P2_DIR / 'models' / f'{proto}_raw_norm.pt', map_location='cpu', weights_only=False)
        means, stds = norm['means'], norm['stds']
        y_tr = np.load(P2_DIR / 'cache_tv' / f'{proto}_train.npz')['y']
        prior_t = torch.tensor(y_tr.mean(axis=0), dtype=torch.float32, device=DEV)
        if proto == 'MOSEI_U':
            nb_i_np, nb_v_np, g_te, y_te, _ = build_mosei_history('test')
            with (MMSA_PROC / 'unaligned_50.pkl').open('rb') as f:
                raw_te = pickle.load(f)['test']
            T, A, V = mean_pool_nonzero(raw_te['text']), mean_pool_nonzero(raw_te['audio']), mean_pool_nonzero(raw_te['vision'])
            X_te = [torch.tensor((arr - means[m]) / stds[m], dtype=torch.float32, device=DEV) for m, arr in zip('TAV', (T, A, V))]
        else:
            nb_i_np, nb_v_np, g_te, y_te, _ = build_m3ed_history('test')
            u_te = np.load(ROOT / 'utt_test.npz', allow_pickle=True)
            X_te = [torch.tensor((u_te[m] - means[m]) / stds[m], dtype=torch.float32, device=DEV) for m in 'TAV']

        dims = [int(t.shape[1]) for t in X_te]
        L = int(y_te.shape[1])
        nets = []
        for s in SEEDS:
            net = FlexibleParallelM2(dims, L, prior_t).to(DEV)
            net.load_state_dict(torch.load(P3_DIR / 'models' / proto / f'B10_s{s}.pt', map_location=DEV, weights_only=True))
            net.eval()
            nets.append(net)

        nb_i = torch.tensor(nb_i_np, dtype=torch.long, device=DEV)
        nb_v = torch.tensor(nb_v_np, dtype=torch.float32, device=DEV)

        # Explicit zero-leakage perturbation assertion on Dynamic_Random draw 0
        cids_test = sample_dynamic_cond_ids('Dynamic_Random', g_te, 1000)
        p_clean = eval_m2_dynamic(nets, X_te, nb_i, nb_v, cids_test, fix6_f)
        m_all = fix6_f[torch.tensor(cids_test, dtype=torch.long, device=DEV)]
        X_pert = [X_te[mi] + torch.where(m_all[:, mi:mi + 1] > 0.5, 0.0, 999.0) for mi in range(3)]
        p_pert = eval_m2_dynamic(nets, X_pert, nb_i, nb_v, cids_test, fix6_f)
        max_leak = float(np.abs(p_clean - p_pert).max())
        assert max_leak == 0.0, f'Dynamic mask leakage in {proto}: {max_leak}'
        print(f'  [{proto}] dynamic per-utterance zero-leakage verified: max_diff = {max_leak:.1e}', flush=True)

        proto_data[proto] = dict(X_te=X_te, nb_i=nb_i, nb_v=nb_v, g_te=g_te, y_te=y_te, nets=nets)

    REGIMES = ('Static_Missing', 'Dynamic_Random', 'Bursty_Missing', 'Text_Dropout')
    METHODS = ('Backbone_RM', 'M1_Only', 'wo_M1', 'Full_DSER')
    rows = []

    for cell in CELLS_6:
        proto = PROTO_FOR_CELL[cell]
        pd = proto_data[proto]
        y_te, g_te = pd['y_te'], pd['g_te']
        N = len(y_te)
        vc = ab_cfg[cell]
        prior = np.asarray(vc['prior'], dtype=np.float64)
        w_a7 = np.asarray(vc['w_b10'], dtype=np.float64)[:, None, None]
        w_a6 = np.asarray(vc['w_a6'], dtype=np.float64)[:, None, None]

        core_te, knn_te, p_p0_m2 = load_p0_m1_m2_test(cell)
        p_m1_6, _ = st.fuse((core_te, knn_te, p_p0_m2), p3_cfgs[cell]['A0_P0']['lam'], p3_cfgs[cell]['A0_P0']['w'])
        p_c0_6 = load_c0_split(cell, 'test', y_te)
        # Static M2 predictions [3, 6, N, L]
        p_m2_static_6 = np.stack([
            eval_m2_dynamic(pd['nets'], pd['X_te'], pd['nb_i'], pd['nb_v'], np.full(N, ci, dtype=np.int64), fix6_f)
            for ci in range(6)
        ], axis=1)

        idx_n = np.arange(N)
        for reg in REGIMES:
            acc = {m: [] for m in METHODS}
            if reg == 'Static_Missing':
                for ci in range(6):
                    p_c0 = p_c0_6[:, ci]
                    p_m1 = p_m1_6[:, ci]
                    p_m2 = p_m2_static_6[:, ci]
                    p_a6 = ((1.0 - w_a6) * p_c0 + w_a6 * p_m2).astype(np.float32)
                    p_a7 = ((1.0 - w_a7) * p_m1 + w_a7 * p_m2).astype(np.float32)
                    acc['Backbone_RM'].append(eval_metrics_1d(p_c0 > 0.25, p_c0, y_te))
                    acc['M1_Only'].append(eval_metrics_1d(apply_native_alpha(p_m1[:, None], prior, vc['a5_alpha'])[:, 0], p_m1, y_te))
                    acc['wo_M1'].append(eval_metrics_1d(apply_native_alpha(p_a6[:, None], prior, vc['a6_alpha'])[:, 0], p_a6, y_te))
                    acc['Full_DSER'].append(eval_metrics_1d(apply_native_alpha(p_a7[:, None], prior, vc['a7_alpha'])[:, 0], p_a7, y_te))
            else:
                for draw_i in range(5):
                    cids = sample_dynamic_cond_ids(reg, g_te, 2026 + draw_i * 17)
                    p_c0 = p_c0_6[:, cids, idx_n, :].transpose(0, 1, 2)  # [3, N, L]
                    p_m1 = p_m1_6[:, cids, idx_n, :].transpose(0, 1, 2)
                    p_m2 = eval_m2_dynamic(pd['nets'], pd['X_te'], pd['nb_i'], pd['nb_v'], cids, fix6_f)
                    p_a6 = ((1.0 - w_a6) * p_c0 + w_a6 * p_m2).astype(np.float32)
                    p_a7 = ((1.0 - w_a7) * p_m1 + w_a7 * p_m2).astype(np.float32)
                    acc['Backbone_RM'].append(eval_metrics_1d(p_c0 > 0.25, p_c0, y_te))
                    acc['M1_Only'].append(eval_metrics_1d(apply_native_alpha(p_m1[:, None], prior, vc['a5_alpha'])[:, 0], p_m1, y_te))
                    acc['wo_M1'].append(eval_metrics_1d(apply_native_alpha(p_a6[:, None], prior, vc['a6_alpha'])[:, 0], p_a6, y_te))
                    acc['Full_DSER'].append(eval_metrics_1d(apply_native_alpha(p_a7[:, None], prior, vc['a7_alpha'])[:, 0], p_a7, y_te))

            for m in METHODS:
                row = dict(scope=cell, proto=proto, regime=reg, method=m)
                for mk in ('Micro', 'Macro', 'mAP', 'Multi', 'TruePairs', 'FalsePairs'):
                    row[mk] = round(float(np.mean([d[mk] for d in acc[m]])), 4)
                rows.append(row)

    # Aggregate by protocol (M3ED_3, MOSEI_U_3)
    for pr_name, pr_key in (('M3ED_3', 'M3ED'), ('MOSEI_U_3', 'MOSEI_U')):
        for reg in REGIMES:
            for m in METHODS:
                sub = [r for r in rows if r['proto'] == pr_key and r['regime'] == reg and r['method'] == m]
                row = dict(scope=pr_name, proto=pr_key, regime=reg, method=m)
                for mk in ('Micro', 'Macro', 'mAP', 'Multi', 'TruePairs', 'FalsePairs'):
                    row[mk] = round(float(np.mean([r[mk] for r in sub])), 4)
                rows.append(row)

    write_csv(DIR / 'exp5_dynamic_missing.csv', rows)

    print('\n=== Exp 5 Summary (M3ED_3 & MOSEI_U_3) ===')
    for sc in ('M3ED_3', 'MOSEI_U_3'):
        print(f'--- {sc} ---')
        for reg in REGIMES:
            d_base = [r for r in rows if r['scope'] == sc and r['regime'] == reg and r['method'] == 'Backbone_RM'][0]
            d_wom1 = [r for r in rows if r['scope'] == sc and r['regime'] == reg and r['method'] == 'wo_M1'][0]
            d_full = [r for r in rows if r['scope'] == sc and r['regime'] == reg and r['method'] == 'Full_DSER'][0]
            print(f"  {reg:15s}: Base={d_base['Micro']:.2f}/{d_base['Macro']:.2f}/{d_base['mAP']:.2f} | "
                  f"woM1={d_wom1['Micro']:.2f}/{d_wom1['Macro']:.2f}/{d_wom1['mAP']:.2f} | "
                  f"Full={d_full['Micro']:.2f}/{d_full['Macro']:.2f}/{d_full['mAP']:.2f} "
                  f"(Full-Base: {d_full['Micro']-d_base['Micro']:+.2f}/{d_full['Macro']-d_base['Macro']:+.2f}/{d_full['mAP']-d_base['mAP']:+.2f})")
    print(f'\nExp 5 finished in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
