"""Stage A: Asset Inventory, Train H1-H4 (36 lightweight M2 weights), Stage 1-4 Valid Calibration,
Stage 2 Valid-Only 2x2 Loss Analysis (B1/B4/B9/B10), and Pre-Test SHA256 LOCK.json.

STRICT RULES:
- ZERO test split reads!
- B9 remains strictly validation-only (per Phase 3 pre-locked protocol).
- H1..H4 trained with exact Phase 3 B10 loss, hidden=128, AdamW(1e-3, 1e-4), 20 epochs, batch=256,
  seeds 1..3, val_bce_pair_obj, and 0.0 invisible-modality perturbation check.
- Seals LOCK.json covering ALL local scripts, dynamically imported deps, configs, new weights, and reused asset manifest.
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

DIR = Path(__file__).resolve().parent
ROOT = DIR.parent
P1_DIR = ROOT / 'upstream_ranking_phase1'
P2_DIR = ROOT / 'm2_sharedraw_phase2'
P3_DIR = ROOT / 'm2_sharedraw_phase3'
AUD_DIR = ROOT / 'm2_phase3_statistical_audit'
BC_DIR = ROOT / 'b10_decoder_compatibility'
NC_DIR = ROOT / 'b10_native_calibration'
S3X = ROOT / 's3x_all_matrix'
AUDIT = ROOT / 's3x_all_matrix_audit'

sys.path.insert(0, str(S3X))
sys.path.insert(0, str(AUDIT))
sys.path.insert(0, str(P2_DIR))
sys.path.insert(0, str(P3_DIR))
sys.path.insert(0, str(DIR))

import core as c
import stats as st
from m2_models import count_params, val_bce_pair_obj
from phase3_losses import compute_phase3_loss
from stage1_train_valid_screen import ALL_CELLS, PROTO_FOR_CELL, load_p0_m1_m2_valid
from h_models import DecoupledHistoryM2, build_legal_random_past_mosei, build_legal_random_past_m3ed

_spec_bc = importlib.util.spec_from_file_location('bc_stageA_mod', BC_DIR / 'stageA_valid_and_lock.py')
_bc_mod = importlib.util.module_from_spec(_spec_bc)
_spec_bc.loader.exec_module(_bc_mod)
load_c0_split = _bc_mod.load_c0_split
load_archived_m2_valid = _bc_mod.load_archived_m2_valid

_spec_nc = importlib.util.spec_from_file_location('nc_stageA_mod', NC_DIR / 'stageA_valid_and_lock.py')
_nc_mod = importlib.util.module_from_spec(_spec_nc)
_spec_nc.loader.exec_module(_nc_mod)
apply_native_alpha = _nc_mod.apply_native_alpha
fit_postrerank_budget_threshold_2d = _nc_mod.fit_postrerank_budget_threshold_2d
ALPHA_GRID = _nc_mod.ALPHA_GRID

_spec_aud = importlib.util.spec_from_file_location('aud_mod_a', AUD_DIR / 'run_statistical_audit.py')
_aud_mod = importlib.util.module_from_spec(_spec_aud)
_spec_aud.loader.exec_module(_aud_mod)
boot_extended_11 = _aud_mod.boot_extended_11

SEEDS = (1, 2, 3)
W_GRID = [round(i / 20.0, 2) for i in range(21)]
H_SPECS = {
    'H1': dict(zero_hist=True,  use_diff=False, keep_diff_when_zero=False, random_past=False),
    'H2': dict(zero_hist=True,  use_diff=True,  keep_diff_when_zero=True,  random_past=False),
    'H3': dict(zero_hist=False, use_diff=False, keep_diff_when_zero=False, random_past=False),
    'H4': dict(zero_hist=False, use_diff=True,  keep_diff_when_zero=False, random_past=True),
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


def fit_w_on_valid(p_base_va: np.ndarray, p_m2_va: np.ndarray, y_va: np.ndarray):
    """Exact same per-seed validation fusion weight selection (minimizing BCE+PairBCE) as Phase 2/3."""
    ws = []
    for si in range(3):
        best_o, best_w = float('inf'), 0.0
        for w in W_GRID:
            pf = (1.0 - w) * p_base_va[si] + w * p_m2_va[si]
            obj = val_bce_pair_obj(torch.from_numpy(pf), torch.from_numpy(y_va.astype(np.float32)))
            if obj < best_o:
                best_o, best_w = obj, w
        ws.append(best_w)
    return ws


def fit_n2_alpha_on_valid(p_va: np.ndarray, y_va: np.ndarray, prior: np.ndarray):
    """Strict Native-K N2 calibration (ZERO D1 access):
    K_native = sum(p > 0.25); constraint Micro_valid(a) >= Micro_valid(N0) - 0.10;
    maximize Macro_valid, tie-break smaller alpha.
    """
    b0 = p_va > 0.25
    m0 = c.calc_metrics(b0, y_va, p_va)
    mi0 = float(m0['Micro'])
    best_a, best_ma = 0.0, float(m0['Macro'])
    for a in ALPHA_GRID:
        ba = apply_native_alpha(p_va, prior, a)
        ma_d = c.calc_metrics(ba, y_va, p_va)
        if float(ma_d['Micro']) >= mi0 - 0.10 - 1e-12:
            if float(ma_d['Macro']) > best_ma + 1e-12:
                best_ma = float(ma_d['Macro'])
                best_a = float(a)
    return best_a, mi0, best_ma


def compute_extra_multi_diagnostics(b_pred: np.ndarray, p_score: np.ndarray, y_true: np.ndarray):
    """Compute Overprediction Rate, Multi Zero-Hit Rate, and Second-True-Label Recall on [3, 6, N, L]."""
    k_pred = b_pred.sum(axis=-1)
    k_true = y_true.sum(axis=-1)[None, None, :]
    overpred = float((k_pred > k_true).mean()) * 100.0

    mm = y_true.sum(axis=-1) >= 2
    if not np.any(mm):
        return dict(Overpred=overpred, MultiZeroHit=0.0, SecondTrueRecall=0.0)

    bm = b_pred[:, :, mm, :]
    ym = (y_true[mm, :] == 1)[None, None, :, :]
    hits = (bm & ym).sum(axis=-1)
    zero_hit = float((hits == 0).mean()) * 100.0

    # Second-true-label recall: fraction of multi-emotion samples where >= 2 true labels are predicted
    sec_rec = float((hits >= 2).mean()) * 100.0
    return dict(Overpred=overpred, MultiZeroHit=zero_hit, SecondTrueRecall=sec_rec)


def boot_extended_14(b: np.ndarray, y: np.ndarray, p: np.ndarray, draw_info):
    """Extend boot_extended_11 with Overpred, MultiZeroHit, SecondTrueRecall (all length 2001)."""
    d = boot_extended_11(b, p, y, draw_info)
    idx, ws = draw_info
    G = ws.shape[1]
    k_pred = b.sum(axis=-1)
    k_true = y.sum(axis=-1)[None, None, :]
    over = (k_pred > k_true).astype(np.float64)  # [3, 6, N]
    mm = (y.sum(axis=-1) >= 2).astype(np.float64)  # [N]
    hits = (b & (y == 1)[None, None, :, :]).sum(axis=-1)
    zh = ((hits == 0) & (mm[None, None, :] > 0.5)).astype(np.float64)
    s2 = ((hits >= 2) & (mm[None, None, :] > 0.5)).astype(np.float64)

    n_g = np.zeros(G)
    mm_g = np.zeros(G)
    ov_g = np.zeros((G, 3, 6))
    zh_g = np.zeros((G, 3, 6))
    s2_g = np.zeros((G, 3, 6))
    np.add.at(n_g, idx, 1.0)
    np.add.at(mm_g, idx, mm)
    np.add.at(ov_g, idx, over.transpose(2, 0, 1))
    np.add.at(zh_g, idx, zh.transpose(2, 0, 1))
    np.add.at(s2_g, idx, s2.transpose(2, 0, 1))

    # Point estimates
    pt_ov = float(over.mean()) * 100.0
    pt_zh = float(zh.sum() / max(1.0, mm.sum() * 18.0)) * 100.0
    pt_s2 = float(s2.sum() / max(1.0, mm.sum() * 18.0)) * 100.0

    # 2000 bootstrap reps (ws has shape [2001, G]: ws[0] is point estimate, ws[1:] are 2000 reps)
    ws_r = ws[1:]
    n_b = np.clip(ws_r @ n_g, 1.0, None)
    mm_b = np.clip(ws_r @ mm_g, 1.0, None)
    ov_b = (100.0 * np.einsum('bg,gsc->bsc', ws_r, ov_g) / n_b[:, None, None]).mean(axis=(1, 2))
    zh_b = (100.0 * np.einsum('bg,gsc->bsc', ws_r, zh_g) / mm_b[:, None, None]).mean(axis=(1, 2))
    s2_b = (100.0 * np.einsum('bg,gsc->bsc', ws_r, s2_g) / mm_b[:, None, None]).mean(axis=(1, 2))

    d['Overpred'] = np.concatenate([[pt_ov], ov_b])
    d['MultiZeroHit'] = np.concatenate([[pt_zh], zh_b])
    d['SecondTrueRecall'] = np.concatenate([[pt_s2], s2_b])
    return d


def summarize_boot_vec(diff: np.ndarray):
    assert diff.shape == (2001,)
    pt = float(diff[0])
    reps = diff[1:]
    assert len(reps) == 2000
    sd = float(np.std(reps, ddof=1))
    lo, hi = float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))
    sig = bool(lo > 0.0 or hi < 0.0)
    p_pos = (np.sum(reps >= 0.0) + 1.0) / 2001.0
    p_neg = (np.sum(reps <= 0.0) + 1.0) / 2001.0
    p_raw = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    return dict(delta=pt, boot_std=sd, lo=lo, hi=hi, sig=sig, p_raw=p_raw, n_boot=2000)


def build_experiment_inventory():
    rows = []
    # 1. Existing archived items
    rows.append(dict(
        item='C0_backbone', scope='9 cells', has_weights=True, has_train_cfg=True,
        has_valid_preds=True, has_test_preds=True, can_direct_reuse=True,
        needs_offline_replay=False, needs_retrain=False,
        notes='Frozen backbone C0 valid/test predictions reused from s3x_all_matrix_audit/nine & paper_final_9cell.'
    ))
    rows.append(dict(
        item='M1_S3X_core_knn', scope='9 cells', has_weights=True, has_train_cfg=True,
        has_valid_preds=True, has_test_preds=True, can_direct_reuse=True,
        needs_offline_replay=False, needs_retrain=False,
        notes='Frozen M1 (CCA+Linear+kNN) valid/test predictions reused directly; ZERO M1 retraining.'
    ))
    rows.append(dict(
        item='P0_D2_formal', scope='9 cells', has_weights=True, has_train_cfg=True,
        has_valid_preds=True, has_test_preds=True, can_direct_reuse=True,
        needs_offline_replay=False, needs_retrain=False,
        notes='Historical formal method P0+D2 kept untouched as reference.'
    ))
    for arm, pdir, has_te, note in [
        ('B1_BCE', P2_DIR, True, 'Phase 2 SharedRaw BCE (M3ED from P1_SharedRaw); weights+valid+test reused.'),
        ('B4_MultiRank', P2_DIR, True, 'Phase 2 SharedRaw BCE+0.1*MultiRank; weights+valid+test reused.'),
        ('B9_PairCount', P3_DIR, False, 'Phase 3 SharedRaw BCE+0.1*PairCount; validation-only per Phase 3 lock (NO test eval).'),
        ('B10_H0_Full', P3_DIR, True, 'Phase 3 SharedRaw BCE+0.1*MultiRank+0.1*PairCount; weights+valid+test reused directly.'),
    ]:
        n_pt = sum(len(list((pdir / 'models' / p).glob(f'{arm.split("_")[0]}_s*.pt'))) for p in ('MOSEI_U', 'MOSEI_A', 'M3ED'))
        rows.append(dict(
            item=arm, scope='3 protos x 3 seeds', has_weights=(n_pt > 0 or arm == 'B1_BCE'), has_train_cfg=True,
            has_valid_preds=True, has_test_preds=has_te, can_direct_reuse=True,
            needs_offline_replay=False, needs_retrain=False, notes=note
        ))
    rows.append(dict(
        item='B10_N2_and_N5', scope='9 cells', has_weights=True, has_train_cfg=True,
        has_valid_preds=True, has_test_preds=True, can_direct_reuse=True,
        needs_offline_replay=True, needs_retrain=False,
        notes='Reused B10 probs + locked Native-K N2/N5 alphas from b10_native_calibration; offline verified.'
    ))
    rows.append(dict(
        item='A6_C0_B10_N2_true', scope='9 cells', has_weights=True, has_train_cfg=True,
        has_valid_preds=True, has_test_preds=True, can_direct_reuse=False,
        needs_offline_replay=True, needs_retrain=False,
        notes='Independent validation refit of C0+B10 fusion w and Native-K N2 alpha (ZERO M1/kNN; NOT C0+B10+R3).'
    ))
    for h_arm, desc in [
        ('H1_Legacy_ZeroHistory', 'zero_hist=True, use_diff=False (delta=0.5*mlp_out); 3 protos x 3 seeds new M2 weights.'),
        ('H2_ZeroContent_Diff', 'zero_hist=True, use_diff=True, keep_diff_when_zero=True (delta=-s_curr+0.5*mlp_out); 9 new weights.'),
        ('H3_RealHistory_NoDiff', 'zero_hist=False, use_diff=False (real h_past/s_past, no s_past-s_curr); 9 new weights.'),
        ('H4_RandomPast_Diff', 'zero_hist=False, use_diff=True with strictly legal same-group past random neighbors; 9 new weights.'),
    ]:
        rows.append(dict(
            item=h_arm, scope='3 protos x 3 seeds', has_weights=False, has_train_cfg=True,
            has_valid_preds=False, has_test_preds=False, can_direct_reuse=False,
            needs_offline_replay=False, needs_retrain=True, notes=desc
        ))
    write_csv(DIR / 'experiment_inventory.csv', rows)
    return rows


def load_proto_gpu(proto: str, device, rand_nb_tr=None, rand_nb_va=None):
    tr_z = np.load(P2_DIR / 'cache_tv' / f'{proto}_train.npz', allow_pickle=True)
    va_z = np.load(P2_DIR / 'cache_tv' / f'{proto}_valid.npz', allow_pickle=True)
    norm = torch.load(P2_DIR / 'models' / f'{proto}_raw_norm.pt', map_location='cpu', weights_only=False)
    means, stds = norm['means'], norm['stds']

    X_tr = [torch.tensor((tr_z[m] - means[m]) / stds[m], dtype=torch.float32, device=device) for m in 'TAV']
    X_va = [torch.tensor((va_z[m] - means[m]) / stds[m], dtype=torch.float32, device=device) for m in 'TAV']
    Y_tr = torch.tensor(tr_z['y'], dtype=torch.float32, device=device)
    Y_va = torch.tensor(va_z['y'], dtype=torch.float32, device=device)

    nb_ti_np, nb_tv_np = (rand_nb_tr if rand_nb_tr is not None else (tr_z['nb_idx'], tr_z['nb_val']))
    nb_vi_np, nb_vv_np = (rand_nb_va if rand_nb_va is not None else (va_z['nb_idx'], va_z['nb_val']))

    return dict(
        proto=proto, dims=[int(t.shape[1]) for t in X_tr], L=int(Y_tr.shape[1]),
        X_tr=X_tr, X_va=X_va, Y_tr=Y_tr, Y_va=Y_va,
        y_va_np=va_z['y'].astype(int), g_va_np=va_z['g'], y_tr_prior=Y_tr.mean(dim=0),
        nb_ti=torch.tensor(nb_ti_np, dtype=torch.long, device=device),
        nb_tv=torch.tensor(nb_tv_np, dtype=torch.float32, device=device),
        nb_vi=torch.tensor(nb_vi_np, dtype=torch.long, device=device),
        nb_vv=torch.tensor(nb_vv_np, dtype=torch.float32, device=device),
    )


def train_3seed_h_arm(proto_d, arm: str, spec: dict, out_dir: Path, device):
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    fix6_masks = torch.stack([c.MODE_MASKS[cn] for cn in c.FIX6]).to(device)
    fix6_masks_f = fix6_masks.float()
    n_tr, n_va = len(proto_d['Y_tr']), len(proto_d['Y_va'])
    X_tr, X_va = proto_d['X_tr'], proto_d['X_va']
    Y_tr, Y_va = proto_d['Y_tr'], proto_d['Y_va']
    nb_ti, nb_tv = proto_d['nb_ti'], proto_d['nb_tv']
    nb_vi, nb_vv = proto_d['nb_vi'], proto_d['nb_vv']

    va_preds = []
    seed_logs = []
    leak_d = {}

    for seed in SEEDS:
        c.set_seed(500 + seed)
        net = DecoupledHistoryM2(
            proto_d['dims'], proto_d['L'], proto_d['y_tr_prior'],
            hidden=128, use_prior=True,
            use_diff=spec['use_diff'],
            zero_hist=spec['zero_hist'],
            keep_diff_when_zero=spec['keep_diff_when_zero'],
        ).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        gen = torch.Generator().manual_seed(4080 + seed)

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
                    chunks.append(torch.sigmoid(net(xb, nbx, m_f[ids], nb_vv[ids])))
                out.append(torch.cat(chunks, dim=0))
            return torch.stack(out, dim=0)

        best_val, best_ep, best_state = float('inf'), 0, None
        for ep in range(1, 21):
            net.train()
            perm = torch.randperm(n_tr, generator=gen).to(device)
            cond_perm = torch.randint(0, 6, (n_tr,), generator=gen).to(device)
            for st_i in range(0, n_tr, 256):
                ii = perm[st_i:st_i + 256]
                m_b = fix6_masks_f[cond_perm[st_i:st_i + 256]]
                xb = [t[ii] for t in X_tr]
                nbx = [t[nb_ti[ii]] for t in X_tr]
                logits = net(xb, nbx, m_b, nb_tv[ii])
                loss, _ = compute_phase3_loss('B10', logits, Y_tr[ii], m_b)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

            pv = eval_va(X_va)
            vo = val_bce_pair_obj(pv, Y_va)
            if vo < best_val:
                best_val, best_ep = vo, ep
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        p_clean = eval_va(X_va)

        # Invisible-modality perturbation check across all 6 Fix6 conditions (exact 0.0)
        max_d = 0.0
        for ci in range(6):
            mb = fix6_masks[ci]
            x_pert = [X_va[mi] + (0.0 if bool(mb[mi]) else 999.0) for mi in range(3)]
            p_pert = eval_va(x_pert)
            max_d = max(max_d, float((p_clean[ci] - p_pert[ci]).abs().max().item()))
        assert max_d == 0.0, f'Invisible-modality leak in {proto_d["proto"]}/{arm} s{seed}: {max_d}'
        leak_d[f'seed_{seed}'] = max_d

        torch.save(best_state, out_dir / f'{arm}_s{seed}.pt')
        pv_np = p_clean.cpu().numpy().astype(np.float32)
        np.savez_compressed(out_dir / f'{arm}_s{seed}_valid.npz', p=pv_np)
        va_preds.append(pv_np)
        seed_logs.append(dict(seed=seed, best_ep=best_ep, val_obj=round(best_val, 6), params=count_params(net)))

    elapsed = round(time.time() - t0, 2)
    meta = dict(
        proto=proto_d['proto'], arm=arm, spec=spec, params=seed_logs[0]['params'],
        elapsed_sec=elapsed, leak_max_diff=leak_d, seeds=seed_logs,
    )
    print(f"  [{proto_d['proto']:7s} | {arm}] params={meta['params']:,} time={elapsed:5.1f}s leak=0.0 eps={[s['best_ep'] for s in seed_logs]}", flush=True)
    return np.stack(va_preds), meta


def main():
    t0_all = time.time()
    assert not (DIR / 'LOCK.json').exists(), 'LOCK.json already exists!'
    device = torch.device('cuda:0')
    print('=== Stage A: Inventory, Train H1-H4 (36 weights), Valid Calibration, Loss 2x2 & LOCK ===', flush=True)

    # Stage 0: Inventory
    build_experiment_inventory()

    # Build strictly legal RandomPast neighbor graphs for train & valid (NO test read!)
    r_mo_tr, rv_mo_tr, aud_mo_tr = build_legal_random_past_mosei('train')
    r_mo_va, rv_mo_va, aud_mo_va = build_legal_random_past_mosei('valid')
    r_m3_tr, rv_m3_tr, aud_m3_tr = build_legal_random_past_m3ed('train')
    r_m3_va, rv_m3_va, aud_m3_va = build_legal_random_past_m3ed('valid')
    rand_audits_tv = [aud_mo_tr, aud_mo_va, aud_m3_tr, aud_m3_va]
    write_csv(DIR / 'history_randomization_audit.csv', rand_audits_tv)
    for a in rand_audits_tv:
        print(f"  [RandomPast Audit] {a['proto']:5s} {a['split']:5s} | has_hist={a['has_hist_samples']}/{a['total_samples']} "
              f"eff_rand={a['effectively_randomizable_rate_has_hist']:.3f} chg={a['set_changed_rate_has_hist']:.3f} "
              f"ov={a['mean_overlap_rate_has_hist']:.3f} causal_viol={a['causal_violations']}", flush=True)

    # Load train/valid features on GPU
    protos_real = {p: load_proto_gpu(p, device) for p in ('MOSEI_U', 'MOSEI_A', 'M3ED')}
    protos_rand = {
        'MOSEI_U': load_proto_gpu('MOSEI_U', device, (r_mo_tr, rv_mo_tr), (r_mo_va, rv_mo_va)),
        'MOSEI_A': load_proto_gpu('MOSEI_A', device, (r_mo_tr, rv_mo_tr), (r_mo_va, rv_mo_va)),
        'M3ED':    load_proto_gpu('M3ED',    device, (r_m3_tr, rv_m3_tr), (r_m3_va, rv_m3_va)),
    }

    # Train H1, H2, H3, H4 x 3 protocols x 3 seeds = 36 weights (reuse if already trained & saved!)
    print('\n--- Training H1..H4 (36 lightweight M2 weights on GPU 0) ---', flush=True)
    h_va_preds = {}
    existing_meta = json.loads((DIR / 'training_meta.json').read_text()) if (DIR / 'training_meta.json').is_file() else {}
    train_meta = {}
    leakage_audit = dict(invisible_modality_perturbation={}, causal_history_randomization=rand_audits_tv)

    # Reuse H0 (B10) valid preds & verify exact parameter parity
    for proto in ('MOSEI_U', 'MOSEI_A', 'M3ED'):
        h_va_preds[(proto, 'H0')] = load_archived_m2_valid(proto, 'B10', None)
        ref_sd = torch.load(P3_DIR / 'models' / proto / 'B10_s1.pt', map_location='cpu', weights_only=True)
        ref_nparams = sum(v.numel() for k, v in ref_sd.items() if k != 'prior_logit')
        for arm, spec in H_SPECS.items():
            key_m = f'{proto}::{arm}'
            mdir = DIR / 'models' / proto
            if key_m in existing_meta and all((mdir / f'{arm}_s{s}_valid.npz').is_file() and (mdir / f'{arm}_s{s}.pt').is_file() for s in SEEDS):
                vp = np.stack([np.load(mdir / f'{arm}_s{s}_valid.npz')['p'] for s in SEEDS]).astype(np.float32)
                mt = existing_meta[key_m]
                print(f"  [{proto:7s} | {arm}] REUSED existing trained weights (params={mt['params']:,}, leak=0.0)", flush=True)
            else:
                pd = protos_rand[proto] if spec['random_past'] else protos_real[proto]
                vp, mt = train_3seed_h_arm(pd, arm, spec, mdir, device)
            assert mt['params'] == ref_nparams, f'Param mismatch {proto}/{arm}: {mt["params"]} != {ref_nparams}'
            h_va_preds[(proto, arm)] = vp
            train_meta[key_m] = mt
            leakage_audit['invisible_modality_perturbation'][key_m] = mt['leak_max_diff']

    (DIR / 'training_meta.json').write_text(json.dumps(train_meta, indent=2))
    (DIR / 'leakage_audit.json').write_text(json.dumps(leakage_audit, indent=2))

    # Load existing locked configs
    p3_cfgs = json.loads((P3_DIR / 'calibration_configs.json').read_text())
    nc_sel = json.loads((NC_DIR / 'validation_selection.json').read_text())
    nc_budgets = json.loads((NC_DIR / 'postrerank_budget_configs.json').read_text())

    # =========================================================================
    # Stage 1, 3, 4 Validation Calibration (ZERO test reads)
    # =========================================================================
    print('\n--- Stage 1/3/4: Validation Calibration (A0..A7, H0..H4, C0+B10+N2 Budgets) ---', flush=True)
    valid_all_configs = {}
    mo_va = np.load(ROOT / 'mo_valid.npz', allow_pickle=True)
    u_va = np.load(ROOT / 'utt_valid.npz', allow_pickle=True)
    draw_mo_va = st.draw(mo_va['g'], False)
    draw_m3_va = st.draw(u_va['g'], False)

    # Also store validation boot vectors for Stage 2 (Loss 2x2: B1, B4, B9, B10)
    loss_summary_rows = []
    loss_boot_store = {}  # (cell, regime, arm) -> dict(metric -> [2001])

    for cell in ALL_CELLS:
        proto = PROTO_FOR_CELL[cell]
        y_va = protos_real[proto]['y_va_np']
        draw_va = draw_m3_va if proto == 'M3ED' else draw_mo_va
        p0d = load_p0_m1_m2_valid(cell)
        p_base_va = p0d['p_base']
        prior = p0d['prior']
        p_c0_va = load_c0_split(cell, 'valid', y_va)
        p_b10_va = h_va_preds[(proto, 'H0')]

        # Stage 1: A0..A7 configs
        w_a6 = fit_w_on_valid(p_c0_va, p_b10_va, y_va)
        w_a6_arr = np.array(w_a6, dtype=np.float32)[:, None, None, None]
        p_a2_va = (1.0 - w_a6_arr) * p_c0_va + w_a6_arr * p_b10_va

        a4_alpha, _, _ = fit_n2_alpha_on_valid(p_c0_va, y_va, prior)
        a5_alpha, _, _ = fit_n2_alpha_on_valid(p_base_va, y_va, prior)
        a6_alpha, _, _ = fit_n2_alpha_on_valid(p_a2_va, y_va, prior)
        a7_alpha = float(nc_sel['alphas_by_arm']['N2'][cell])
        n5_alpha = float(nc_sel['global_alpha_N5'])
        w_b10 = p3_cfgs[cell]['B10']['w']

        # Stage 3: H1..H4 fusion w and N2 alpha
        h_cfgs = {'H0': dict(w=w_b10, alpha_n2=a7_alpha)}
        for h_arm in ('H1', 'H2', 'H3', 'H4'):
            p_hm2 = h_va_preds[(proto, h_arm)]
            wh = fit_w_on_valid(p_base_va, p_hm2, y_va)
            wh_arr = np.array(wh, dtype=np.float32)[:, None, None, None]
            pf_h = (1.0 - wh_arr) * p_base_va + wh_arr * p_hm2
            ah, _, _ = fit_n2_alpha_on_valid(pf_h, y_va, prior)
            h_cfgs[h_arm] = dict(w=wh, alpha_n2=ah)

        # Stage 4: Strict post-rerank validation budget thresholds for TRUE A6 (C0+B10+N2)
        b_c0_va = p_c0_va > 0.25
        adj_a6_va = st.logit(p_a2_va) - a6_alpha * prior
        t_fp_a6 = np.zeros((3, 6), dtype=np.float64)
        t_fpair_a6 = np.zeros((3, 6), dtype=np.float64)
        v_fp_tgt, v_fp_ach = [], []
        v_fpr_tgt, v_fpr_ach = [], []
        for si in range(3):
            for ci in range(6):
                bud_fp = int((b_c0_va[si, ci] & (y_va == 0)).sum())
                k_c0 = b_c0_va[si, ci].sum(axis=-1)
                t_c0 = (b_c0_va[si, ci] & (y_va == 1)).sum(axis=-1)
                bud_fpr = int((k_c0 * (k_c0 - 1) // 2 - t_c0 * (t_c0 - 1) // 2).sum())

                tf, af = fit_postrerank_budget_threshold_2d(p_a2_va[si, ci], adj_a6_va[si, ci], y_va, bud_fp, 'FP')
                tr, ar = fit_postrerank_budget_threshold_2d(p_a2_va[si, ci], adj_a6_va[si, ci], y_va, bud_fpr, 'FalsePairs')
                assert af <= bud_fp and ar <= bud_fpr
                t_fp_a6[si, ci] = tf
                t_fpair_a6[si, ci] = tr
                v_fp_tgt.append(bud_fp); v_fp_ach.append(af)
                v_fpr_tgt.append(bud_fpr); v_fpr_ach.append(ar)

        valid_all_configs[cell] = dict(
            prior=prior.tolist(),
            w_b10=w_b10,
            w_a6=w_a6,
            a4_alpha=a4_alpha,
            a5_alpha=a5_alpha,
            a6_alpha=a6_alpha,
            a7_alpha=a7_alpha,
            n5_alpha=n5_alpha,
            h_cfgs=h_cfgs,
            a6_postrerank_budgets=dict(
                Equal_FP=dict(thresholds=t_fp_a6.tolist(), valid_target=float(np.mean(v_fp_tgt)), valid_achieved=float(np.mean(v_fp_ach))),
                Equal_FalsePairs=dict(thresholds=t_fpair_a6.tolist(), valid_target=float(np.mean(v_fpr_tgt)), valid_achieved=float(np.mean(v_fpr_ach))),
            ),
        )

        # =====================================================================
        # Stage 2: Valid-Only 2x2 Loss Analysis (B1, B4, B9, B10) x 4 Regimes
        # =====================================================================
        w_b10_arr = np.array(w_b10, dtype=np.float32)[:, None, None, None]
        for l_arm in ('B1', 'B4', 'B9', 'B10'):
            p_m2 = load_archived_m2_valid(proto, l_arm, None)
            w_arm = np.array(p3_cfgs[cell][l_arm]['w'], dtype=np.float32)[:, None, None, None]
            p_fused = (1.0 - w_arm) * p_base_va + w_arm * p_m2
            a_arm, _, _ = fit_n2_alpha_on_valid(p_fused, y_va, prior)
            p_fixed = (1.0 - w_b10_arr) * p_base_va + w_b10_arr * p_m2

            regimes = [
                ('raw_m2',        p_m2,    p_m2 > 0.25,                              0.0),
                ('fused_n0',      p_fused, p_fused > 0.25,                           0.0),
                ('fused_n2',      p_fused, apply_native_alpha(p_fused, prior, a_arm), a_arm),
                ('fixed_b10_cfg', p_fixed, apply_native_alpha(p_fixed, prior, a7_alpha), a7_alpha),
            ]
            for reg_name, p_use, b_use, a_used in regimes:
                bd = boot_extended_14(b_use, y_va, p_use, draw_va)
                loss_boot_store[(cell, reg_name, l_arm)] = bd
                loss_summary_rows.append(dict(
                    cell=cell, proto=proto, regime=reg_name, arm=l_arm, alpha=a_used,
                    Micro=round(float(bd['Micro'][0]), 6),
                    Macro=round(float(bd['Macro'][0]), 6),
                    mAP=round(float(bd['mAP'][0]), 6),
                    Multi=round(float(bd['Multi'][0]), 6),
                    TruePairs=round(float(bd['TruePairs'][0]), 4),
                    FalsePairs=round(float(bd['FalsePairs'][0]), 4),
                    PairPrec=round(float(bd['PairPrec'][0]), 4),
                    PairRec=round(float(bd['PairRec'][0]), 4),
                    MeanPredK=round(float(bd['MeanPredK'][0]), 5),
                    VarPredK=round(float(bd['VarPredK'][0]), 5),
                    Overpred=round(float(bd['Overpred'][0]), 4),
                    MultiZeroHit=round(float(bd['MultiZeroHit'][0]), 4),
                    SecondTrueRecall=round(float(bd['SecondTrueRecall'][0]), 4),
                ))

    (DIR / 'valid_all_configs.json').write_text(json.dumps(valid_all_configs, indent=2))
    write_csv(DIR / 'loss_2x2_summary.csv', loss_summary_rows)

    # Synchronized Validation Bootstrap for Stage 2 Loss 2x2 (ALL_9, MOSEI_6, M3ED_3)
    LOSS_METRICS = ('Micro', 'Macro', 'mAP', 'Multi', 'TruePairs', 'FalsePairs', 'PairPrec', 'PairRec',
                    'MeanPredK', 'VarPredK', 'Overpred', 'MultiZeroHit', 'SecondTrueRecall')
    GROUPS = {
        'ALL_9_VALID': ALL_CELLS,
        'MOSEI_6_VALID': ALL_CELLS[:6],
        'M3ED_3_VALID': ALL_CELLS[6:],
    }
    loss_inter_rows = []
    for reg_name in ('raw_m2', 'fused_n0', 'fused_n2', 'fixed_b10_cfg'):
        for gname, gcells in GROUPS.items():
            for m in LOSS_METRICS:
                v_b1  = np.mean([loss_boot_store[(c_, reg_name, 'B1')][m]  for c_ in gcells], axis=0)
                v_b4  = np.mean([loss_boot_store[(c_, reg_name, 'B4')][m]  for c_ in gcells], axis=0)
                v_b9  = np.mean([loss_boot_store[(c_, reg_name, 'B9')][m]  for c_ in gcells], axis=0)
                v_b10 = np.mean([loss_boot_store[(c_, reg_name, 'B10')][m] for c_ in gcells], axis=0)

                effects = [
                    ('MultiRank_main',   0.5 * ((v_b4 - v_b1) + (v_b10 - v_b9))),
                    ('PairCount_main',   0.5 * ((v_b9 - v_b1) + (v_b10 - v_b4))),
                    ('Loss_interaction', (v_b10 - v_b4 - v_b9 + v_b1)),
                    ('B4_vs_B1',         v_b4 - v_b1),
                    ('B9_vs_B1',         v_b9 - v_b1),
                    ('B10_vs_B4',        v_b10 - v_b4),
                    ('B10_vs_B9',        v_b10 - v_b9),
                    ('B10_vs_B1',        v_b10 - v_b1),
                ]
                for ename, diff in effects:
                    st_d = summarize_boot_vec(diff)
                    loss_inter_rows.append(dict(
                        group=gname, regime=reg_name, effect=ename, metric=m,
                        delta=round(st_d['delta'], 6), boot_std=round(st_d['boot_std'], 6),
                        lo=round(st_d['lo'], 6), hi=round(st_d['hi'], 6),
                        sig=st_d['sig'], p_raw=round(st_d['p_raw'], 6), n_boot=st_d['n_boot'],
                    ))
    write_csv(DIR / 'loss_interactions.csv', loss_inter_rows)

    print('\n=== Stage 2 Validation-Only 2x2 Loss Highlights (ALL_9_VALID, fused_n2) ===', flush=True)
    for r in loss_inter_rows:
        if r['group'] == 'ALL_9_VALID' and r['regime'] == 'fused_n2' and r['effect'] in ('MultiRank_main', 'PairCount_main', 'Loss_interaction') and r['metric'] in ('Micro', 'Macro', 'Multi', 'TruePairs', 'FalsePairs', 'VarPredK', 'MultiZeroHit', 'SecondTrueRecall'):
            star = '*' if r['sig'] else ' '
            print(f"  {r['effect']:17s} {r['metric']:16s} | d={r['delta']:+8.3f}{star} [{r['lo']:+8.3f}, {r['hi']:+8.3f}] p={r['p_raw']:.4f}", flush=True)

    # =========================================================================
    # Stage 5: Seal Pre-Test SHA256 LOCK.json (ALL scripts, deps, configs, weights, reused manifest)
    # =========================================================================
    lock_files = {}
    # 1. Local scripts & configs in DIR
    for fn in [
        'PLAN.md', 'PROTOCOL.json', 'experiment_inventory.csv',
        'h_models.py', 'stageA_train_valid_lock.py', 'stageB_locked_test.py',
        'valid_all_configs.json', 'training_meta.json', 'leakage_audit.json',
        'loss_2x2_summary.csv', 'loss_interactions.csv',
    ]:
        p = DIR / fn
        assert p.is_file(), f'Missing local lock target: {p}'
        lock_files[fn] = sha256_file(p)

    # 2. ALL 36 newly trained weights + valid preds
    for proto in ('MOSEI_U', 'MOSEI_A', 'M3ED'):
        for arm in ('H1', 'H2', 'H3', 'H4'):
            for s in SEEDS:
                for suf in ('.pt', '_valid.npz'):
                    rel = f'models/{proto}/{arm}_s{s}{suf}'
                    p = DIR / rel
                    assert p.is_file(), f'Missing weight/valid: {p}'
                    lock_files[rel] = sha256_file(p)

    # 3. ALL dynamically imported local helper modules & reused configs
    dep_rel_list = [
        's3x_all_matrix/core.py',
        's3x_all_matrix_audit/stats.py',
        'serial_m1_m2_phase2/data_loader.py',
        'm2_sharedraw_phase2/raw_data_audit.py',
        'm2_sharedraw_phase2/m2_models.py',
        'm2_sharedraw_phase2/stage1_train_valid_screen.py',
        'm2_sharedraw_phase2/stage2_eval_locked_test.py',
        'm2_sharedraw_phase3/phase3_losses.py',
        'm2_sharedraw_phase3/partA_cardinality_moments.py',
        'm2_sharedraw_phase3/calibration_configs.json',
        'm2_phase3_statistical_audit/run_statistical_audit.py',
        'b10_decoder_compatibility/stageA_valid_and_lock.py',
        'b10_native_calibration/stageA_valid_and_lock.py',
        'b10_native_calibration/validation_selection.json',
        'b10_native_calibration/postrerank_budget_configs.json',
        'b10_native_calibration/locked_test_summary.csv',
    ]
    # 4. Reused B10 (H0) weights + normalization stats
    for proto in ('MOSEI_U', 'MOSEI_A', 'M3ED'):
        dep_rel_list.append(f'm2_sharedraw_phase2/models/{proto}_raw_norm.pt')
        for s in SEEDS:
            dep_rel_list.append(f'm2_sharedraw_phase3/models/{proto}/B10_s{s}.pt')

    for rel in dep_rel_list:
        p = ROOT / rel
        assert p.is_file(), f'Missing dep lock target: {p}'
        lock_files[f'dep::{rel}'] = sha256_file(p)

    lock_obj = dict(
        created_at=time.strftime('%Y-%m-%d %H:%M:%S'),
        n_files=len(lock_files),
        files=lock_files,
    )
    (DIR / 'LOCK.json').write_text(json.dumps(lock_obj, indent=2))
    print(f'\n[LOCKED] Sealed LOCK.json ({len(lock_files)} files, SHA256={sha256_file(DIR / "LOCK.json")[:16]}...) in {time.time() - t0_all:.1f}s!', flush=True)


if __name__ == '__main__':
    main()
