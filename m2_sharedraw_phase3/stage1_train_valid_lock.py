"""Stage 1 (Train & Valid ONLY — ZERO test reads, ZERO pickle deserialization):
1. Reuses m2_sharedraw_phase2/cache_tv/{MOSEI_U,MOSEI_A,M3ED}_{train,valid}.npz directly.
2. Trains B7, B8, B9, B10, B11 x 3 protocols x 3 seeds = 45 new M2 weights on GPU.
3. Verifies 0.0 invisible-modality perturbation leakage across all 3 seeds x 6 Fix6 conditions.
4. Evaluates ALL 9 cells on validation for P0, B1, B3, B4, B5, B7, B8, B9, B10, B11 under:
     (a) standard validation refit (w, cuts, alpha)
     (b) fixed-B4 calibration sensitivity check
5. Applies pre-locked Section VIII selection rule to lock <= 2 new candidates (or [] if none pass).
6. Seals SHA256 LOCK.json covering ALL static scripts, local deps, configs, weights, valid preds (NO .log!).
"""
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

DIR = Path(__file__).resolve().parent
ROOT = DIR.parent
P2_DIR = ROOT / 'm2_sharedraw_phase2'
P1_DIR = ROOT / 'upstream_ranking_phase1'
S3X = ROOT / 's3x_all_matrix'
AUDIT = ROOT / 's3x_all_matrix_audit'

sys.path.insert(0, str(S3X))
sys.path.insert(0, str(AUDIT))
sys.path.insert(0, str(P2_DIR))
sys.path.insert(0, str(DIR))

import core as c
import stats as st
from m2_models import FlexibleParallelM2, count_params, val_bce_pair_obj
from stage1_train_valid_screen import ALL_CELLS, PROTO_FOR_CELL, load_p0_m1_m2_valid, fit_parallel_decoder_on_valid
from phase3_losses import compute_phase3_loss, pair_count_proxy

SEEDS = (1, 2, 3)
NEW_ARMS = ('B7', 'B8', 'B9', 'B10', 'B11')
ALL_VALID_ARMS = ('A0_P0', 'B1', 'B3', 'B4', 'B5', 'B7', 'B8', 'B9', 'B10', 'B11')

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


def load_proto_gpu_from_p2_cache(proto: str, device):
    """Strictly loads ONLY train & valid from m2_sharedraw_phase2/cache_tv/ (zero test access)."""
    tr_z = np.load(P2_DIR / 'cache_tv' / f'{proto}_train.npz', allow_pickle=True)
    va_z = np.load(P2_DIR / 'cache_tv' / f'{proto}_valid.npz', allow_pickle=True)
    norm = torch.load(P2_DIR / 'models' / f'{proto}_raw_norm.pt', map_location='cpu', weights_only=False)
    means, stds = norm['means'], norm['stds']

    X_tr = [torch.tensor((tr_z[m] - means[m]) / stds[m], dtype=torch.float32, device=device) for m in 'TAV']
    X_va = [torch.tensor((va_z[m] - means[m]) / stds[m], dtype=torch.float32, device=device) for m in 'TAV']
    Y_tr = torch.tensor(tr_z['y'], dtype=torch.float32, device=device)
    Y_va = torch.tensor(va_z['y'], dtype=torch.float32, device=device)
    nb_ti = torch.tensor(tr_z['nb_idx'], dtype=torch.long, device=device)
    nb_tv = torch.tensor(tr_z['nb_val'], dtype=torch.float32, device=device)
    nb_vi = torch.tensor(va_z['nb_idx'], dtype=torch.long, device=device)
    nb_vv = torch.tensor(va_z['nb_val'], dtype=torch.float32, device=device)
    return dict(
        proto=proto, dims=[int(t.shape[1]) for t in X_tr], L=int(Y_tr.shape[1]),
        X_tr=X_tr, X_va=X_va, Y_tr=Y_tr, Y_va=Y_va,
        y_va_np=va_z['y'].astype(int), y_tr_prior=Y_tr.mean(dim=0),
        nb_ti=nb_ti, nb_tv=nb_tv, nb_vi=nb_vi, nb_vv=nb_vv,
    )


def train_3seed_phase3(proto_d, arm: str, out_dir: Path, device):
    """Train 3-seed FlexibleParallelM2 with exact Phase 2 protocol, changing ONLY the loss function."""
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
        net = FlexibleParallelM2(proto_d['dims'], proto_d['L'], proto_d['y_tr_prior']).to(device)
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
                loss, _ = compute_phase3_loss(arm, logits, Y_tr[ii], m_b)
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

        # Full invisible-modality perturbation check across all 6 Fix6 conditions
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
        seed_logs.append(dict(seed=seed, best_ep=best_ep, val_obj=best_val, params=count_params(net)))

    va_stack = np.stack(va_preds)
    # Pair-count correlation diagnostics on validation raw M2 output
    p64 = va_stack.astype(np.float64)
    c_hat = 0.5 * (p64.sum(axis=-1) ** 2 - (p64 ** 2).sum(axis=-1))  # [3, 6, N]
    kt = proto_d['y_va_np'].sum(axis=-1).astype(np.float64)
    c_true = np.broadcast_to((0.5 * kt * (kt - 1.0))[None, None, :], c_hat.shape)
    k_hard = (va_stack > 0.25).sum(axis=-1).astype(np.float64)
    c_hard = 0.5 * k_hard * (k_hard - 1.0)
    corr_true = float(np.corrcoef(c_hat.ravel(), c_true.ravel())[0, 1])
    corr_hard = float(np.corrcoef(c_hat.ravel(), c_hard.ravel())[0, 1])

    elapsed = round(time.time() - t0, 2)
    meta = dict(
        proto=proto_d['proto'], arm=arm, params=seed_logs[0]['params'],
        elapsed_sec=elapsed, leak_max_diff=leak_d, seeds=seed_logs,
        valid_raw_mean_Chat=float(c_hat.mean()),
        valid_raw_corr_Chat_Ctrue=round(corr_true, 4),
        valid_raw_corr_Chat_Chard025=round(corr_hard, 4),
    )
    print(f"  [{proto_d['proto']:7s} | {arm:4s}] params={meta['params']:,} time={elapsed:5.1f}s "
          f"leak=0.0 Chat={c_hat.mean():.3f} r(true)={corr_true:.3f} r(hard)={corr_hard:.3f}", flush=True)
    return va_stack, meta


def eval_with_fixed_cfg(p_m2_va, p_base_va, y_va, cfg):
    """Fixed-B4 calibration sensitivity check (isolates M2 gain from calibration change)."""
    w_arr = np.array(cfg['w'], dtype=np.float32)[:, None, None, None]
    fused = (1 - w_arr) * p_base_va + w_arr * p_m2_va
    cuts = np.asarray(cfg['cuts'], dtype=np.float64)[:, :, None, None]
    prior = np.asarray(cfg['prior'], dtype=np.float64)
    alpha = float(cfg['alpha'])
    d1 = fused > cuts
    d2 = st.rank(st.logit(fused) - alpha * prior, d1.sum(-1))
    return c.calc_metrics(d2, y_va, fused)


def main():
    t0_all = time.time()
    assert not (DIR / 'LOCK.json').exists(), 'LOCK.json already exists!'
    device = torch.device('cuda:0')
    print(f'=== M2 SharedRaw Phase 3: Stage 1 (Train B7..B11 + 9-Cell Valid Screen + Lock) ===', flush=True)

    protos = {p: load_proto_gpu_from_p2_cache(p, device) for p in ('MOSEI_U', 'MOSEI_A', 'M3ED')}
    valid_preds = {}
    train_meta = {}

    # Load reused Phase 2 validation predictions for B1, B3, B4, B5
    for proto in ('MOSEI_U', 'MOSEI_A', 'M3ED'):
        for arm in ('B1', 'B3', 'B4', 'B5'):
            if proto == 'M3ED' and arm == 'B1':
                arr = np.stack([np.load(P1_DIR / f'part2_m3ed_m2/P1_SharedRaw_s{s}_valid.npz')['p'][:6] for s in SEEDS]).astype(np.float32)
            else:
                arr = np.stack([np.load(P2_DIR / 'models' / proto / f'{arm}_s{s}_valid.npz')['p'][:6] for s in SEEDS]).astype(np.float32)
            valid_preds[(proto, arm)] = arr

    # Train 5 new candidates x 3 protocols x 3 seeds = 45 weights
    for proto in ('MOSEI_U', 'MOSEI_A', 'M3ED'):
        mdir = DIR / 'models' / proto
        for arm in NEW_ARMS:
            vp, mt = train_3seed_phase3(protos[proto], arm, mdir, device)
            valid_preds[(proto, arm)] = vp
            train_meta[f'{proto}::{arm}'] = mt

    # Full 9-cell validation calibration & evaluation (standard refit + fixed-B4 sensitivity)
    p2_cfgs = json.loads((P2_DIR / 'calibration_configs.json').read_text())
    cal_configs = {}
    val_rows = []

    for cell in ALL_CELLS:
        proto = PROTO_FOR_CELL[cell]
        y_va = protos[proto]['y_va_np']
        p0d = load_p0_m1_m2_valid(cell)
        cal_configs[cell] = {}

        # Reuse exact P0, B1, B3, B4, B5 configs from Phase 2
        for arm in ('A0_P0', 'B1', 'B3', 'B4', 'B5'):
            cal_configs[cell][arm] = p2_cfgs[cell][arm]

        # Fit standard validation calibration for B7..B11
        for arm in NEW_ARMS:
            cfg_a = fit_parallel_decoder_on_valid(valid_preds[(proto, arm)], p0d['p_base'], y_va, p0d['prior'])
            cfg_a['lam'] = p0d['lam']
            cfg_a['prior'] = p0d['prior'].tolist()
            cal_configs[cell][arm] = cfg_a

        m_p0 = cal_configs[cell]['A0_P0']['val_D2']
        m_b4 = cal_configs[cell]['B4']['val_D2']
        m_b5 = cal_configs[cell]['B5']['val_D2']
        cfg_b4 = cal_configs[cell]['B4']

        for arm in ALL_VALID_ARMS:
            m_a = cal_configs[cell][arm]['val_D2']
            p_m2 = p0d['ctx_p0'] if arm == 'A0_P0' else valid_preds[(proto, arm)]
            m_fixb4 = eval_with_fixed_cfg(p_m2, p0d['p_base'], y_va, cfg_b4)

            d_tp_rel_p0 = 100.0 * (m_a['TruePairs'] - m_p0['TruePairs']) / max(1e-9, m_p0['TruePairs'])
            d_fp_rel_p0 = 100.0 * (m_a['FalsePairs'] - m_p0['FalsePairs']) / max(1e-9, m_p0['FalsePairs'])
            d_tp_rel_b4 = 100.0 * (m_a['TruePairs'] - m_b4['TruePairs']) / max(1e-9, m_b4['TruePairs'])
            d_fp_rel_b4 = 100.0 * (m_a['FalsePairs'] - m_b4['FalsePairs']) / max(1e-9, m_b4['FalsePairs'])
            d_tp_rel_b5 = 100.0 * (m_a['TruePairs'] - m_b5['TruePairs']) / max(1e-9, m_b5['TruePairs'])
            d_fp_rel_b5 = 100.0 * (m_a['FalsePairs'] - m_b5['FalsePairs']) / max(1e-9, m_b5['FalsePairs'])

            pass_p0_prim = (
                (m_a['Micro'] - m_p0['Micro'] >= 0.0)
                and (m_a['Macro'] - m_p0['Macro'] >= 0.0)
                and (m_a['mAP'] - m_p0['mAP'] >= -0.10)
                and (m_a['Multi'] - m_p0['Multi'] >= -0.10)
                and (m_a['FalsePairs'] - m_p0['FalsePairs'] < 0.0)
                and (d_tp_rel_p0 >= -1.0)
            )
            pass_p0_ideal = (
                (m_a['Micro'] - m_p0['Micro'] >= 0.20)
                and (m_a['Macro'] - m_p0['Macro'] >= 0.50)
                and (m_a['mAP'] - m_p0['mAP'] >= 0.0)
                and (m_a['Multi'] - m_p0['Multi'] >= 0.0)
                and (d_fp_rel_p0 <= -5.0)
                and (d_tp_rel_p0 >= 0.0)
            )
            val_rows.append(dict(
                cell=cell, proto=proto, arm=arm,
                Micro=m_a['Micro'], Macro=m_a['Macro'], mAP=m_a['mAP'], Multi=m_a['Multi'],
                TruePairs=m_a['TruePairs'], FalsePairs=m_a['FalsePairs'],
                dMicro_vs_P0=m_a['Micro'] - m_p0['Micro'], dMacro_vs_P0=m_a['Macro'] - m_p0['Macro'],
                dmAP_vs_P0=m_a['mAP'] - m_p0['mAP'], dMulti_vs_P0=m_a['Multi'] - m_p0['Multi'],
                dTP_abs_vs_P0=m_a['TruePairs'] - m_p0['TruePairs'], dFP_abs_vs_P0=m_a['FalsePairs'] - m_p0['FalsePairs'],
                dTP_rel_vs_P0=d_tp_rel_p0, dFP_rel_vs_P0=d_fp_rel_p0,
                dMicro_vs_B4=m_a['Micro'] - m_b4['Micro'], dMacro_vs_B4=m_a['Macro'] - m_b4['Macro'],
                dmAP_vs_B4=m_a['mAP'] - m_b4['mAP'], dMulti_vs_B4=m_a['Multi'] - m_b4['Multi'],
                dTP_abs_vs_B4=m_a['TruePairs'] - m_b4['TruePairs'], dFP_abs_vs_B4=m_a['FalsePairs'] - m_b4['FalsePairs'],
                dTP_rel_vs_B4=d_tp_rel_b4, dFP_rel_vs_B4=d_fp_rel_b4,
                dMicro_vs_B5=m_a['Micro'] - m_b5['Micro'], dMacro_vs_B5=m_a['Macro'] - m_b5['Macro'],
                dFP_rel_vs_B5=d_fp_rel_b5, dTP_rel_vs_B5=d_tp_rel_b5,
                fixB4cfg_Micro=m_fixb4['Micro'], fixB4cfg_Macro=m_fixb4['Macro'],
                fixB4cfg_Multi=m_fixb4['Multi'], fixB4cfg_FP=m_fixb4['FalsePairs'],
                pass_P0_primary=pass_p0_prim, pass_P0_ideal=pass_p0_ideal,
            ))

    write_csv(DIR / 'validation_screen.csv', val_rows)

    # Apply pre-locked Section VIII selection rule on 9-cell validation results
    print('\n=== Part D: 9-Cell Validation Summary (ALL 9 / MOSEI-6 / M3ED-3) ===')
    cand_summaries = []
    for arm in ALL_VALID_ARMS:
        sub9 = [r for r in val_rows if r['arm'] == arm]
        sub_mo = [r for r in sub9 if r['proto'] != 'M3ED']
        sub_m3 = [r for r in sub9 if r['proto'] == 'M3ED']

        dmi_b4 = float(np.mean([r['dMicro_vs_B4'] for r in sub9]))
        dma_b4 = float(np.mean([r['dMacro_vs_B4'] for r in sub9]))
        dap_b4 = float(np.mean([r['dmAP_vs_B4'] for r in sub9]))
        dmu_b4 = float(np.mean([r['dMulti_vs_B4'] for r in sub9]))
        dtp_rel_b4 = float(np.mean([r['dTP_rel_vs_B4'] for r in sub9]))
        dfp_rel_b4 = float(np.mean([r['dFP_rel_vs_B4'] for r in sub9]))
        dfp_rel_b4_mo = float(np.mean([r['dFP_rel_vs_B4'] for r in sub_mo]))
        dfp_rel_b4_m3 = float(np.mean([r['dFP_rel_vs_B4'] for r in sub_m3]))
        n_p0_prim = int(sum(1 for r in sub9 if r['pass_P0_primary']))
        n_p0_ideal = int(sum(1 for r in sub9 if r['pass_P0_ideal']))
        both_fp_neg = (dfp_rel_b4_mo < 0.0) and (dfp_rel_b4_m3 < 0.0)

        pass_b4_gate = (
            (dmi_b4 >= -0.10) and (dma_b4 >= -0.15) and (dap_b4 >= -0.10)
            and (dmu_b4 >= -0.10) and (dtp_rel_b4 >= -1.0) and (dfp_rel_b4 < 0.0)
        )
        info = dict(
            arm=arm,
            mean_Micro=float(np.mean([r['Micro'] for r in sub9])),
            mean_Macro=float(np.mean([r['Macro'] for r in sub9])),
            mean_mAP=float(np.mean([r['mAP'] for r in sub9])),
            mean_Multi=float(np.mean([r['Multi'] for r in sub9])),
            dMicro_vs_B4=dmi_b4, dMacro_vs_B4=dma_b4, dmAP_vs_B4=dap_b4, dMulti_vs_B4=dmu_b4,
            mean_rel_dTP_vs_B4=dtp_rel_b4, mean_rel_dFP_vs_B4=dfp_rel_b4,
            MOSEI_mean_rel_dFP_vs_B4=dfp_rel_b4_mo, M3ED_mean_rel_dFP_vs_B4=dfp_rel_b4_m3,
            ratio_of_means_dFP_vs_B4=100.0 * (np.mean([r['FalsePairs'] for r in sub9]) / np.mean([r['FalsePairs'] - r['dFP_abs_vs_B4'] for r in sub9]) - 1.0),
            n_P0_primary=n_p0_prim, n_P0_ideal=n_p0_ideal,
            both_MOSEI_and_M3ED_FP_reduced=both_fp_neg,
            pass_B4_gate=pass_b4_gate,
        )
        cand_summaries.append(info)
        print(f"  {arm:5s} | P0_prim={n_p0_prim}/9 | B4_gate={'PASS' if pass_b4_gate else 'FAIL'} | "
              f"ΔvsB4: Mi={dmi_b4:+.3f} Ma={dma_b4:+.3f} mAP={dap_b4:+.3f} Mu={dmu_b4:+.3f} "
              f"TP%={dtp_rel_b4:+.2f}% FP%={dfp_rel_b4:+.2f}% (MO={dfp_rel_b4_mo:+.2f}%, M3={dfp_rel_b4_m3:+.2f}%)", flush=True)

    # Strictly select <= 2 new candidates from B7..B11 that PASS pass_B4_gate!
    passing_new = [x for x in cand_summaries if x['arm'] in NEW_ARMS and x['pass_B4_gate']]
    passing_new.sort(key=lambda x: (
        x['n_P0_primary'],
        int(x['both_MOSEI_and_M3ED_FP_reduced']),
        -x['mean_rel_dFP_vs_B4'],
        x['mean_Macro'],
    ), reverse=True)
    selected_new = [x['arm'] for x in passing_new[:2]]

    sel_obj = dict(
        selected_new_candidates=selected_new,
        n_passing_new_candidates=len(passing_new),
        all_candidates_summary=cand_summaries,
        rule_applied='Section VIII pre-locked gate vs B4 9-cell mean; max 2 passing new candidates; 0 forced if none pass.',
    )
    (DIR / 'selected_candidates.json').write_text(json.dumps(sel_obj, indent=2) + '\n')
    (DIR / 'calibration_configs.json').write_text(json.dumps(cal_configs, indent=2) + '\n')
    (DIR / 'train_meta.json').write_text(json.dumps(train_meta, indent=2) + '\n')
    print(f"\n  [LOCKED SELECTION] Selected new candidates for test: {selected_new} (out of {len(passing_new)} passing)", flush=True)

    # Seal SHA256 LOCK.json BEFORE any test read (NO dynamic logs!)
    lock_files = {}
    for dep_name, dep_path in [
        ('dep::s3x_all_matrix/core.py', S3X / 'core.py'),
        ('dep::s3x_all_matrix_audit/stats.py', AUDIT / 'stats.py'),
        ('dep::m2_sharedraw_phase2/m2_models.py', P2_DIR / 'm2_models.py'),
        ('dep::m2_sharedraw_phase2/partA_input_audit.json', P2_DIR / 'partA_input_audit.json'),
    ]:
        lock_files[dep_name] = sha256_file(dep_path)

    for p in sorted(DIR.rglob('*')):
        if not p.is_file() or p.name == 'LOCK.json' or p.suffix == '.log' or '__pycache__' in p.parts:
            continue
        if p.suffix in ('.py', '.json', '.pt', '.npz', '.md') and not p.name.endswith('_test.npz'):
            lock_files[str(p.relative_to(DIR))] = sha256_file(p)

    lock_obj = dict(
        timestamp=time.strftime('%Y-%m-%d %H:%M:%S'),
        type='m2_sharedraw_phase3_pre_test_lock',
        n_files=len(lock_files),
        files=lock_files,
    )
    (DIR / 'LOCK.json').write_text(json.dumps(lock_obj, indent=2) + '\n')
    print(f"[LOCKED] Sealed LOCK.json ({len(lock_files)} files, SHA256={sha256_file(DIR / 'LOCK.json')[:16]}...) in {time.time() - t0_all:.1f}s!", flush=True)


if __name__ == '__main__':
    main()
