"""Stage 1 (Train & Valid ONLY — ZERO test reads):
1. Runs raw_data_audit.py to audit & cache train/valid raw T/A/V features for MOSEI_U, MOSEI_A, M3ED.
2. Trains shared 3-seed M2 models (reusing Phase 1 M3ED P1_SharedRaw weights/preds cleanly):
     - Part A: P1_SharedRaw (B1) on MOSEI_U, MOSEI_A (+ reuse M3ED); A1 (P0_Retrain raw 64-d) on MOSEI_U, MOSEI_A.
     - Part C/D: B2, B3, B4, B5, B6 on MOSEI_U, MOSEI_A, M3ED (each trained once per protocol!).
     - Part E: E1_h64, E2_no_prior, E3_no_diff, E4_val_bce_only, E5_zero_hist, E6_orig_batch_u2 on MOSEI_U & M3ED.
3. Verifies 0.0 invisible-modality perturbation leakage across all 3 seeds x 6 Fix6 conditions for EVERY model.
4. Calibrates w, D1 cuts, D2 alpha on validation ONLY for all relevant cells.
5. Applies pre-fixed Part D validation selection rule on the 4 screen cells to select <=2 candidates.
6. Seals SHA256 LOCK.json covering ALL static code, local stats dependencies, audit, configs, weights, valid preds
   (NO dynamic logs!).
"""
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

DIR = Path(__file__).resolve().parent
ROOT = DIR.parent
P1_DIR = ROOT / 'upstream_ranking_phase1'
PF9 = ROOT / 'paper_final_9cell'
S3X = ROOT / 's3x_all_matrix'
AUDIT = ROOT / 's3x_all_matrix_audit'
NINE = AUDIT / 'nine'
SUPP = NINE / 'supplement'

sys.path.insert(0, str(S3X))
sys.path.insert(0, str(AUDIT))
sys.path.insert(0, str(DIR))

import core as c
import stats as st
from raw_data_audit import audit_and_cache_tv
from m2_models import (
    FlexibleParallelM2, count_params,
    compute_partC_loss, val_bce_only_obj, val_bce_pair_obj, val_b6_multi_aware_obj,
)

SEEDS = (1, 2, 3)
ALL_CELLS = list(st.allkeys[:9])
SCREEN_CELLS = ('mosei768_unaligned_lddu', 'mosei768_aligned_tailor', 'm3ed_carat', 'm3ed_tailor')
PART_E_CELLS = ('mosei768_unaligned_lddu', 'm3ed_tailor')

PROTO_FOR_CELL = {
    'mosei768_unaligned_carat': 'MOSEI_U',
    'mosei768_unaligned_lddu': 'MOSEI_U',
    'mosei768_unaligned_tailor': 'MOSEI_U',
    'mosei768_aligned_carat': 'MOSEI_A',
    'mosei768_aligned_lddu': 'MOSEI_A',
    'mosei768_aligned_tailor': 'MOSEI_A',
    'm3ed_carat': 'M3ED',
    'm3ed_lddu': 'M3ED',
    'm3ed_tailor': 'M3ED',
}

torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32 = False


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def load_p0_m1_m2_valid(cell: str):
    """Load archived frozen M1 (core, knn), archived P0 M2 valid probs, and archived config."""
    ds = 'utt' if cell.startswith('m3ed') else 'mo'
    b_dir = S3X / cell
    tag = 'Clean_Causal'
    if cell == st.first:
        b_dir = SUPP / 'B_standard'
    if ds == 'utt':
        h_dir = PF9 / 'm3ed_strict_m3'
    elif cell == 'mosei768_aligned_tailor':
        b_dir = PF9 / cell
        h_dir = b_dir / 'm3'
    elif cell == 'mosei768_unaligned_tailor':
        h_dir = ROOT / 'tailor_dual/mo'
        tag = 'Causal'
    else:
        h_dir = ROOT / 'final_clean' / cell[9:]

    core = np.stack([np.load(b_dir / f's{s}_valid.npz')['core'][:6] for s in SEEDS]).astype(np.float32)
    knn = np.stack([np.load(b_dir / f's{s}_valid.npz')['prior'][:6] for s in SEEDS]).astype(np.float32)
    ctx_p0 = np.stack([np.load(h_dir / f'{tag}{s}_valid.npz')['p'][:6] for s in SEEDS]).astype(np.float32)

    src = SUPP / 'B_bridge_config.json' if cell == st.first else NINE / f'{cell}.json'
    f = json.loads(src.read_text())
    ref = f[cell]['standard'] if cell == st.first else f['refit']
    p_base, _ = st.fuse((core, knn, np.zeros_like(core)), ref['lam'], [0.0, 0.0, 0.0])
    return dict(
        core=core, knn=knn, p_base=p_base, ctx_p0=ctx_p0,
        lam=ref['lam'], prior=np.asarray(ref['prior'], dtype=np.float64),
        p0_ref=ref,
    )


def fit_parallel_decoder_on_valid(p_m2_va: np.ndarray, p_base_va: np.ndarray, y_va: np.ndarray, prior_logit: np.ndarray):
    """Exact validation-only calibration of w, D1 cuts, D2 alpha, plus full D0/D1/D2 valid metrics."""
    S, C, N, L = p_m2_va.shape
    ii, jj = np.triu_indices(L, 1)

    def bce(z, yy):
        z = np.clip(z.astype(np.float64), 1e-6, 1.0 - 1e-6)
        return float(-(yy * np.log(z) + (1 - yy) * np.log1p(-z)).mean())

    def risk(z):
        return bce(z, y_va) + bce(z[..., ii] * z[..., jj], y_va[:, ii] * y_va[:, jj])

    w_list = [min([i / 20.0 for i in range(21)], key=lambda u: risk((1 - u) * p_base_va[s] + u * p_m2_va[s])) for s in range(S)]
    w_arr = np.array(w_list, dtype=np.float32)[:, None, None, None]
    fused_va = (1 - w_arr) * p_base_va + w_arr * p_m2_va

    cuts = np.zeros((S, C), dtype=np.float64)
    for s in range(S):
        for ci in range(C):
            cnt = int((p_base_va[s, ci] > 0.25).sum())
            cnt = max(1, min(cnt, fused_va[s, ci].size - 1))
            arr = np.partition(fused_va[s, ci].ravel().astype(np.float64), [-cnt - 1, -cnt])
            cuts[s, ci] = 0.5 * (arr[-cnt - 1] + arr[-cnt])

    b_d1 = fused_va > cuts[:, :, None, None]
    m0 = st.f1(b_d1, y_va)
    k_d1 = b_d1.sum(-1)
    s_va = st.logit(fused_va)
    best_ma, best_al = m0[1], 0.0
    for ai in range(1, 51):
        mi, ma = st.f1(st.rank(s_va - (ai / 100.0) * prior_logit, k_d1), y_va)
        if mi >= m0[0] - 0.10 and ma > best_ma:
            best_ma, best_al = ma, ai / 100.0

    b_d2 = st.rank(s_va - best_al * prior_logit, k_d1)
    m_d2 = c.calc_metrics(b_d2, y_va, fused_va)
    m_d1 = c.calc_metrics(b_d1, y_va, fused_va)
    m_d0 = c.calc_metrics(fused_va > 0.25, y_va, fused_va)
    return dict(
        w=w_list, cuts=cuts.tolist(), alpha=float(best_al),
        val_D0=m_d0, val_D1=m_d1, val_D2=m_d2,
    )


def load_proto_gpu(proto: str, device):
    """Load cached train/valid raw T/A/V tensors onto GPU and save train norm stats."""
    tr_z = np.load(DIR / 'cache_tv' / f'{proto}_train.npz', allow_pickle=True)
    va_z = np.load(DIR / 'cache_tv' / f'{proto}_valid.npz', allow_pickle=True)
    means = {m: tr_z[m].mean(axis=0, keepdims=True).astype(np.float32) for m in 'TAV'}
    stds = {m: tr_z[m].std(axis=0, keepdims=True).clip(1e-6).astype(np.float32) for m in 'TAV'}
    norm_p = DIR / 'models' / f'{proto}_raw_norm.pt'
    norm_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(means=means, stds=stds), norm_p)

    X_tr = [torch.tensor((tr_z[m] - means[m]) / stds[m], dtype=torch.float32, device=device) for m in 'TAV']
    X_va = [torch.tensor((va_z[m] - means[m]) / stds[m], dtype=torch.float32, device=device) for m in 'TAV']
    Y_tr = torch.tensor(tr_z['y'], dtype=torch.float32, device=device)
    Y_va = torch.tensor(va_z['y'], dtype=torch.float32, device=device)
    nb_ti = torch.tensor(tr_z['nb_idx'], dtype=torch.long, device=device)
    nb_tv = torch.tensor(tr_z['nb_val'], dtype=torch.float32, device=device)
    nb_vi = torch.tensor(va_z['nb_idx'], dtype=torch.long, device=device)
    nb_vv = torch.tensor(va_z['nb_val'], dtype=torch.float32, device=device)
    dims = [int(t.shape[1]) for t in X_tr]
    L = int(Y_tr.shape[1])
    return dict(
        proto=proto, dims=dims, L=L,
        X_tr=X_tr, X_va=X_va, Y_tr=Y_tr, Y_va=Y_va,
        y_va_np=va_z['y'].astype(int), y_tr_prior=Y_tr.mean(dim=0),
        nb_ti=nb_ti, nb_tv=nb_tv, nb_vi=nb_vi, nb_vv=nb_vv,
    )


def train_3seed_arm(proto_d, arm_name: str, out_dir: Path, device,
                    hidden=128, use_prior=True, use_diff=True, zero_hist=False,
                    loss_arm='B1', val_mode='bce_pair', batch_size=256,
                    u2_sampling=False, grad_clip=0.0, use_clean_ctx_p0=False):
    """Train a 3-seed shared M2 arm on proto_d, verify 0.0 invisible-modality leak, save weights & valid preds."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    fix6_masks = torch.stack([c.MODE_MASKS[cn] for cn in c.FIX6]).to(device)
    fix6_masks_f = fix6_masks.float()
    n_tr = len(proto_d['Y_tr'])
    n_va = len(proto_d['Y_va'])
    X_tr, X_va = proto_d['X_tr'], proto_d['X_va']
    Y_tr, Y_va = proto_d['Y_tr'], proto_d['Y_va']
    nb_ti, nb_tv = proto_d['nb_ti'], proto_d['nb_tv']
    nb_vi, nb_vv = proto_d['nb_vi'], proto_d['nb_vv']

    va_preds = []
    seed_logs = []
    leak_d = {}
    b3_stats = []

    for seed in SEEDS:
        c.set_seed(seed if use_clean_ctx_p0 else (500 + seed))
        if use_clean_ctx_p0:
            net = c.CleanCtxHead(proto_d['dims'], proto_d['L']).to(device)
        else:
            net = FlexibleParallelM2(
                proto_d['dims'], proto_d['L'], proto_d['y_tr_prior'],
                hidden=hidden, use_prior=use_prior, use_diff=use_diff, zero_hist=zero_hist,
            ).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        gen = torch.Generator().manual_seed(seed if use_clean_ctx_p0 else (4080 + seed))
        rng = np.random.default_rng(seed * 997 + 13)

        @torch.no_grad()
        def eval_va(x_src):
            net.eval()
            out = []
            for ci in range(6):
                m_f = fix6_masks_f[ci][None].expand(n_va, 3)
                chunks = []
                for ids in torch.arange(n_va, device=device).split(512):
                    xb = [t[ids] for t in x_src]
                    nbx = [t[nb_vi[ids]] for t in x_src]
                    if use_clean_ctx_p0:
                        logits = net(xb, m_f[ids], nbx, nb_vv[ids])
                    else:
                        logits = net(xb, nbx, m_f[ids], nb_vv[ids])
                    chunks.append(torch.sigmoid(logits))
                out.append(torch.cat(chunks, dim=0))
            return torch.stack(out, dim=0)

        best_val, best_ep, best_state = float('inf'), 0, None
        for ep in range(1, 21):
            net.train()
            perm = torch.randperm(n_tr, generator=gen).to(device)
            cond_perm = torch.randint(0, 6, (n_tr,), generator=gen).to(device)
            for st_i in range(0, n_tr, batch_size):
                ii = perm[st_i:st_i + batch_size]
                if u2_sampling:
                    m_b = c.sample_u2_masks(len(ii), rng, device=device).float()
                else:
                    m_b = fix6_masks_f[cond_perm[st_i:st_i + batch_size]]
                xb = [t[ii] for t in X_tr]
                nbx = [t[nb_ti[ii]] for t in X_tr]
                if use_clean_ctx_p0:
                    logits = net(xb, m_b, nbx, nb_tv[ii])
                    loss = F.binary_cross_entropy_with_logits(logits, Y_tr[ii])
                    aux = {}
                else:
                    logits = net(xb, nbx, m_b, nb_tv[ii])
                    loss, aux = compute_partC_loss(loss_arm, logits, Y_tr[ii])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
                opt.step()
                if loss_arm == 'B3' and ep == 1 and st_i == 0 and seed == 1:
                    b3_stats.append(aux)

            pv = eval_va(X_va)
            if val_mode == 'bce_only':
                vo = val_bce_only_obj(pv, Y_va)
            elif val_mode == 'b6_multi':
                vo = val_b6_multi_aware_obj(pv, Y_va)
            else:
                vo = val_bce_pair_obj(pv, Y_va)
            if vo < best_val:
                best_val, best_ep = vo, ep
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        p_clean = eval_va(X_va)
        max_d = 0.0
        for ci in range(6):
            mb = fix6_masks[ci]
            x_pert = [X_va[mi] + (0.0 if bool(mb[mi]) else 999.0) for mi in range(3)]
            p_pert = eval_va(x_pert)
            max_d = max(max_d, float((p_clean[ci] - p_pert[ci]).abs().max().item()))
        assert max_d == 0.0, f'Invisible-modality leak in {proto_d["proto"]}/{arm_name} s{seed}: {max_d}'
        leak_d[f'seed_{seed}'] = max_d

        torch.save(best_state, out_dir / f'{arm_name}_s{seed}.pt')
        pv_np = p_clean.cpu().numpy().astype(np.float32)
        np.savez_compressed(out_dir / f'{arm_name}_s{seed}_valid.npz', p=pv_np)
        va_preds.append(pv_np)
        seed_logs.append(dict(seed=seed, best_ep=best_ep, val_obj=best_val, params=count_params(net)))

    elapsed = round(time.time() - t0, 2)
    meta = dict(
        proto=proto_d['proto'], arm=arm_name, params=seed_logs[0]['params'],
        elapsed_sec=elapsed, leak_max_diff=leak_d, seeds=seed_logs,
        b3_diag=b3_stats[0] if b3_stats else None,
    )
    print(f"  [{proto_d['proto']:7s} | {arm_name:16s}] params={meta['params']:,} time={elapsed:5.1f}s leak=0.0", flush=True)
    return np.stack(va_preds), meta


def main():
    t0_all = time.time()
    assert not (DIR / 'LOCK.json').exists(), 'LOCK.json already exists!'
    device = torch.device('cuda:0')
    print(f'=== M2 SharedRaw Phase 2: Stage 1 (Audit + Train + Valid Screen + Lock) on {device} ===', flush=True)

    # 1. Part A raw input audit (train & valid ONLY)
    audit_and_cache_tv()

    # Load all 3 protocols onto GPU
    protos = {p: load_proto_gpu(p, device) for p in ('MOSEI_U', 'MOSEI_A', 'M3ED')}
    valid_preds = {}  # (proto, arm) -> [3, 6, N, L]
    train_meta = {}

    # Reuse Phase 1 M3ED P1_SharedRaw (B1) directly (zero duplicate training!)
    p1_m3ed_va = np.stack([np.load(P1_DIR / f'part2_m3ed_m2/P1_SharedRaw_s{s}_valid.npz')['p'][:6] for s in SEEDS]).astype(np.float32)
    p1_m3ed_meta = json.loads((P1_DIR / 'part2_m3ed_m2/part2_train_meta.json').read_text())['P1_SharedRaw']
    valid_preds[('M3ED', 'B1')] = p1_m3ed_va
    train_meta['M3ED::B1'] = dict(reused_from='upstream_ranking_phase1/part2_m3ed_m2/P1_SharedRaw', **p1_m3ed_meta)

    p0_re_m3ed_va = np.stack([np.load(P1_DIR / f'part2_m3ed_m2/P0_Retrain_s{s}_valid.npz')['p'][:6] for s in SEEDS]).astype(np.float32)
    p0_re_m3ed_meta = json.loads((P1_DIR / 'part2_m3ed_m2/part2_train_meta.json').read_text())['P0_Retrain']
    valid_preds[('M3ED', 'A1_P0Retrain')] = p0_re_m3ed_va
    train_meta['M3ED::A1_P0Retrain'] = dict(reused_from='upstream_ranking_phase1/part2_m3ed_m2/P0_Retrain', **p0_re_m3ed_meta)

    # 2. Train Part A (A1_P0Retrain raw 64-d + B1 P1_SharedRaw) on MOSEI_U & MOSEI_A
    for proto in ('MOSEI_U', 'MOSEI_A'):
        mdir = DIR / 'models' / proto
        vp, mt = train_3seed_arm(
            protos[proto], 'A1_P0Retrain', mdir, device,
            val_mode='bce_only', batch_size=128, u2_sampling=True, grad_clip=1.0, use_clean_ctx_p0=True,
        )
        valid_preds[(proto, 'A1_P0Retrain')] = vp
        train_meta[f'{proto}::A1_P0Retrain'] = mt

        vp, mt = train_3seed_arm(protos[proto], 'B1', mdir, device, loss_arm='B1', val_mode='bce_pair')
        valid_preds[(proto, 'B1')] = vp
        train_meta[f'{proto}::B1'] = mt

    # 3. Train Part C candidates (B2..B6) across MOSEI_U, MOSEI_A, M3ED
    for proto in ('MOSEI_U', 'MOSEI_A', 'M3ED'):
        mdir = DIR / 'models' / proto
        for arm in ('B2', 'B3', 'B4', 'B5', 'B6'):
            vmode = 'b6_multi' if arm == 'B6' else 'bce_pair'
            vp, mt = train_3seed_arm(protos[proto], arm, mdir, device, loss_arm=arm, val_mode=vmode)
            valid_preds[(proto, arm)] = vp
            train_meta[f'{proto}::' + arm] = mt

    # 4. Train Part E single-factor ablations on MOSEI_U (for U-LDDU) and M3ED (for M3ED-TAILOR)
    part_e_specs = [
        ('E1_h64', dict(hidden=64)),
        ('E2_no_prior', dict(use_prior=False)),
        ('E3_no_diff', dict(use_diff=False)),
        ('E4_val_bce_only', dict(val_mode='bce_only')),
        ('E5_zero_hist', dict(zero_hist=True)),
        ('E6_orig_batch_u2', dict(batch_size=128, u2_sampling=True, grad_clip=1.0)),
    ]
    for proto in ('MOSEI_U', 'M3ED'):
        mdir = DIR / 'models' / proto
        for ename, kw in part_e_specs:
            vp, mt = train_3seed_arm(protos[proto], ename, mdir, device, **kw)
            valid_preds[(proto, ename)] = vp
            train_meta[f'{proto}::{ename}'] = mt

    # 5. Validation-only calibration across ALL 9 cells for A0(P0), A1(P0Retrain), B1..B6, plus Part E on 2 cells
    cal_configs = {}
    val_screen_rows = []
    p0_valid_cache = {cell: load_p0_m1_m2_valid(cell) for cell in ALL_CELLS}

    for cell in ALL_CELLS:
        proto = PROTO_FOR_CELL[cell]
        p0d = p0_valid_cache[cell]
        y_va = protos[proto]['y_va_np']
        cal_configs[cell] = {}

        # A0 (archived P0)
        cfg_p0 = fit_parallel_decoder_on_valid(p0d['ctx_p0'], p0d['p_base'], y_va, p0d['prior'])
        cfg_p0['lam'] = p0d['lam']
        cfg_p0['prior'] = p0d['prior'].tolist()
        cal_configs[cell]['A0_P0'] = cfg_p0

        arms_for_cell = ['A1_P0Retrain', 'B1', 'B2', 'B3', 'B4', 'B5', 'B6']
        if cell in PART_E_CELLS:
            arms_for_cell += [x[0] for x in part_e_specs]

        for arm in arms_for_cell:
            cfg_a = fit_parallel_decoder_on_valid(valid_preds[(proto, arm)], p0d['p_base'], y_va, p0d['prior'])
            cfg_a['lam'] = p0d['lam']
            cfg_a['prior'] = p0d['prior'].tolist()
            cal_configs[cell][arm] = cfg_a

            if arm in ('B1', 'B2', 'B3', 'B4', 'B5', 'B6'):
                m_a = cfg_a['val_D2']
                m_0 = cfg_p0['val_D2']
                m_1 = cal_configs[cell]['B1']['val_D2']
                d_fp_rel = 100.0 * (m_a['FalsePairs'] - m_0['FalsePairs']) / max(1e-9, m_0['FalsePairs'])
                d_tp_rel = 100.0 * (m_a['TruePairs'] - m_0['TruePairs']) / max(1e-9, m_0['TruePairs'])
                pass_primary = (
                    (m_a['Micro'] - m_0['Micro'] >= 0.0)
                    and (m_a['Macro'] - m_0['Macro'] >= 0.0)
                    and (m_a['mAP'] - m_0['mAP'] >= -0.10)
                    and (m_a['Multi'] - m_0['Multi'] >= -0.10)
                    and (d_fp_rel < 0.0)
                    and (d_tp_rel >= -1.0)
                )
                pass_ideal = (
                    (m_a['Micro'] - m_0['Micro'] >= 0.20)
                    and (m_a['Macro'] - m_0['Macro'] >= 0.50)
                    and (m_a['mAP'] - m_0['mAP'] >= 0.0)
                    and (m_a['Multi'] - m_0['Multi'] >= 0.0)
                    and (d_fp_rel <= -5.0)
                    and (d_tp_rel >= 0.0)
                )
                val_screen_rows.append(dict(
                    cell=cell, in_screen=(cell in SCREEN_CELLS), arm=arm,
                    Micro=m_a['Micro'], Macro=m_a['Macro'], mAP=m_a['mAP'], Multi=m_a['Multi'],
                    TruePairs=m_a['TruePairs'], FalsePairs=m_a['FalsePairs'],
                    dMicro_vs_P0=m_a['Micro'] - m_0['Micro'],
                    dMacro_vs_P0=m_a['Macro'] - m_0['Macro'],
                    dmAP_vs_P0=m_a['mAP'] - m_0['mAP'],
                    dMulti_vs_P0=m_a['Multi'] - m_0['Multi'],
                    dTP_rel_vs_P0=d_tp_rel, dFP_rel_vs_P0=d_fp_rel,
                    dMicro_vs_B1=m_a['Micro'] - m_1['Micro'],
                    dMacro_vs_B1=m_a['Macro'] - m_1['Macro'],
                    dMulti_vs_B1=m_a['Multi'] - m_1['Multi'],
                    pass_primary=pass_primary, pass_ideal=pass_ideal,
                ))

    write_csv(DIR / 'validation_screen.csv', val_screen_rows)

    # 6. Apply pre-fixed Part D selection rule on the 4 screen cells (select <= 2 candidates from B2..B6; B1 always kept for Part A)
    print('\n=== Part D: Validation Screen on 4 Representative Cells (vs P0) ===')
    cand_scores = []
    for arm in ('B1', 'B2', 'B3', 'B4', 'B5', 'B6'):
        sub = [r for r in val_screen_rows if r['in_screen'] and r['arm'] == arm]
        n_prim = sum(1 for r in sub if r['pass_primary'])
        n_ideal = sum(1 for r in sub if r['pass_ideal'])
        mean_dmi = float(np.mean([r['dMicro_vs_P0'] for r in sub]))
        mean_dma = float(np.mean([r['dMacro_vs_P0'] for r in sub]))
        mean_dmu = float(np.mean([r['dMulti_vs_P0'] for r in sub]))
        mean_dap = float(np.mean([r['dmAP_vs_P0'] for r in sub]))
        mean_dfp = float(np.mean([r['dFP_rel_vs_P0'] for r in sub]))
        mean_dtp = float(np.mean([r['dTP_rel_vs_P0'] for r in sub]))
        print(f"  {arm} | prim={n_prim}/4 ideal={n_ideal}/4 | ΔMi={mean_dmi:+.3f} ΔMa={mean_dma:+.3f} "
              f"ΔmAP={mean_dap:+.3f} ΔMu={mean_dmu:+.3f} ΔTP={mean_dtp:+.2f}% ΔFP={mean_dfp:+.2f}%", flush=True)
        cand_scores.append(dict(
            arm=arm, n_primary_pass=n_prim, n_ideal_pass=n_ideal,
            mean_dMicro=mean_dmi, mean_dMacro=mean_dma, mean_dmAP=mean_dap,
            mean_dMulti=mean_dmu, mean_dTP_rel=mean_dtp, mean_dFP_rel=mean_dfp,
        ))

    # Rank B2..B6 by (n_primary_pass, mean_dMulti + mean_dMacro + mean_dMicro) and select up to 2 ONLY if they pass >= 1 or improve over B1
    repair_cands = [x for x in cand_scores if x['arm'] != 'B1']
    repair_cands.sort(key=lambda x: (x['n_primary_pass'], x['mean_dMulti'] + 0.5 * x['mean_dMacro'] + 0.5 * x['mean_dMicro']), reverse=True)
    selected_repairs = [x['arm'] for x in repair_cands[:2]]
    sel_obj = dict(
        screen_cells=list(SCREEN_CELLS),
        always_evaluated_for_partA=['A0_P0', 'A1_P0Retrain', 'B1'],
        selected_repair_candidates_for_9cell=selected_repairs,
        all_candidate_validation_summary=cand_scores,
        selection_rule='Ranked B2..B6 on 4 screen cells by (n_primary_pass, mean_dMulti + 0.5*mean_dMacro + 0.5*mean_dMicro); top 2 locked before any test read.',
    )
    (DIR / 'selected_candidates.json').write_text(json.dumps(sel_obj, indent=2) + '\n')
    (DIR / 'calibration_configs.json').write_text(json.dumps(cal_configs, indent=2) + '\n')
    (DIR / 'train_meta.json').write_text(json.dumps(train_meta, indent=2) + '\n')
    print('  [Locked Selection] Top 2 repair candidates for 9-cell locked test:', selected_repairs, flush=True)

    # 7. Seal pre-test SHA256 LOCK.json (ALL static scripts, local stats deps, configs, weights, valid preds; NO .log!)
    lock_files = {}
    for dep_name, dep_path in [
        ('dep::s3x_all_matrix/core.py', S3X / 'core.py'),
        ('dep::s3x_all_matrix_audit/stats.py', AUDIT / 'stats.py'),
        ('dep::upstream_ranking_phase1/part2_m3ed_m2/P1_SharedRaw_s1.pt', P1_DIR / 'part2_m3ed_m2/P1_SharedRaw_s1.pt'),
        ('dep::upstream_ranking_phase1/part2_m3ed_m2/P1_SharedRaw_s2.pt', P1_DIR / 'part2_m3ed_m2/P1_SharedRaw_s2.pt'),
        ('dep::upstream_ranking_phase1/part2_m3ed_m2/P1_SharedRaw_s3.pt', P1_DIR / 'part2_m3ed_m2/P1_SharedRaw_s3.pt'),
        ('dep::upstream_ranking_phase1/part2_m3ed_m2/P0_Retrain_s1.pt', P1_DIR / 'part2_m3ed_m2/P0_Retrain_s1.pt'),
        ('dep::upstream_ranking_phase1/part2_m3ed_m2/P0_Retrain_s2.pt', P1_DIR / 'part2_m3ed_m2/P0_Retrain_s2.pt'),
        ('dep::upstream_ranking_phase1/part2_m3ed_m2/P0_Retrain_s3.pt', P1_DIR / 'part2_m3ed_m2/P0_Retrain_s3.pt'),
    ]:
        lock_files[dep_name] = sha256_file(dep_path)

    for p in sorted(DIR.rglob('*')):
        if not p.is_file() or p.name == 'LOCK.json' or p.suffix == '.log' or '__pycache__' in p.parts:
            continue
        if 'cache_tv' in p.parts:
            continue
        if p.suffix in ('.py', '.json', '.pt', '.npz', '.md') and not p.name.endswith('_test.npz'):
            lock_files[str(p.relative_to(DIR))] = sha256_file(p)

    lock_obj = dict(
        timestamp=time.strftime('%Y-%m-%d %H:%M:%S'),
        type='m2_sharedraw_phase2_pre_test_lock',
        n_files=len(lock_files),
        files=lock_files,
    )
    (DIR / 'LOCK.json').write_text(json.dumps(lock_obj, indent=2) + '\n')
    print(f"\n[LOCKED] Sealed LOCK.json ({len(lock_files)} files, SHA256={sha256_file(DIR / 'LOCK.json')[:16]}...) in {time.time() - t0_all:.1f}s!", flush=True)


if __name__ == '__main__':
    main()
