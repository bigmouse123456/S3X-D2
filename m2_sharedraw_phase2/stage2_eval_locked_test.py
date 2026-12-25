"""Stage 2: Locked Test Evaluation for M2 SharedRaw Phase 2.

STRICT AUDIT RULES:
- Verifies 100% of LOCK.json SHA256 entries with ZERO skips BEFORE reading any test split!
- Evaluates:
    - All 9 cells x {A0_P0, A1_P0Retrain, B1 (P1_SharedRaw), <=2 locked selected repair candidates} x {D0, D1, D2}
    - Part E single-factor ablations (E1..E6) on mosei768_unaligned_lddu and m3ed_tailor
    - Part B test-split Multi-F1 decomposition cross-check (clearly tagged split=test)
- Computes 2,000-resample video/drama-grouped paired Bootstrap (seed=126), M3ED 11-drama LODO,
  per_seed, per_condition, per_class, per_pair, and efficiency (params, train_time, B1/B64 latency, peak VRAM).
"""
import csv
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score

DIR = Path(__file__).resolve().parent
ROOT = DIR.parent
P1_DIR = ROOT / 'upstream_ranking_phase1'
PF9 = ROOT / 'paper_final_9cell'
S3X = ROOT / 's3x_all_matrix'
AUDIT = ROOT / 's3x_all_matrix_audit'
NINE = AUDIT / 'nine'
SUPP = NINE / 'supplement'
MMSA_PROC = Path('/home/lyz/datasets/CMU-MOSEI/mmsa_bert/Processed')

sys.path.insert(0, str(S3X))
sys.path.insert(0, str(AUDIT))
sys.path.insert(0, str(ROOT / 'serial_m1_m2_phase2'))
sys.path.insert(0, str(DIR))

import core as c
import stats as st
from data_loader import build_mosei_history, build_m3ed_history
from raw_data_audit import mean_pool_nonzero
from m2_models import FlexibleParallelM2
from partB_multi_diagnosis import analyze_stage

SEEDS = (1, 2, 3)
ALL_CELLS = list(st.allkeys[:9])
PART_E_CELLS = ('mosei768_unaligned_lddu', 'm3ed_tailor')
PART_E_SPECS = [
    ('E1_h64', dict(hidden=64)),
    ('E2_no_prior', dict(use_prior=False)),
    ('E3_no_diff', dict(use_diff=False)),
    ('E4_val_bce_only', dict()),
    ('E5_zero_hist', dict(zero_hist=True)),
    ('E6_orig_batch_u2', dict()),
]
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
LABELS_MOSEI = ('Happy', 'Sad', 'Anger', 'Surprise', 'Disgust', 'Fear')
LABELS_M3ED = ('Happy', 'Neutral', 'Sad', 'Disgust', 'Anger', 'Fear', 'Surprise')

torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32 = False


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_lock_strict():
    lock_p = DIR / 'LOCK.json'
    assert lock_p.is_file(), 'LOCK.json missing!'
    lock = json.loads(lock_p.read_text())
    files = lock['files']
    verified = 0
    for key, expected in files.items():
        fp = (ROOT / key[5:]) if key.startswith('dep::') else (DIR / key)
        assert fp.is_file(), f'Locked file missing: {key}'
        actual = sha256_file(fp)
        assert actual == expected, f'LOCK mismatch for {key}: {expected[:12]} != {actual[:12]}'
        verified += 1
    assert verified == len(files) and verified > 0
    print(f'[LOCK VERIFIED] {verified}/{len(files)} files passed SHA256 check with ZERO skips!', flush=True)


def write_csv(path: Path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def load_test_protos(device):
    """Load test splits for MOSEI_U, MOSEI_A, M3ED using locked train norm stats."""
    out = {}
    nb_mi, nb_mv, g_mo, y_mo, _ = build_mosei_history('test')
    for proto, pkl_name in (('MOSEI_U', 'unaligned_50.pkl'), ('MOSEI_A', 'aligned_50.pkl')):
        with (MMSA_PROC / pkl_name).open('rb') as f:
            raw_te = pickle.load(f)['test']
        ids = np.array([str(x) for x in raw_te['id']])
        vids = np.array([x.rsplit('$_$', 1)[0] for x in ids])
        assert np.array_equal(vids, g_mo)
        T = mean_pool_nonzero(raw_te['text'])
        A = mean_pool_nonzero(raw_te['audio'])
        V = mean_pool_nonzero(raw_te['vision'])
        norm = torch.load(DIR / 'models' / f'{proto}_raw_norm.pt', map_location='cpu', weights_only=False)
        X_te = [torch.tensor((arr - norm['means'][m]) / norm['stds'][m], dtype=torch.float32, device=device) for m, arr in zip('TAV', (T, A, V))]
        y_tr_prior = torch.tensor(np.load(DIR / 'cache_tv' / f'{proto}_train.npz')['y'].mean(axis=0), dtype=torch.float32, device=device)
        out[proto] = dict(
            X_te=X_te, y=y_mo, g=g_mo, dims=[768, 74, 35], L=6, y_tr_prior=y_tr_prior,
            nb_i=torch.tensor(nb_mi, dtype=torch.long, device=device),
            nb_v=torch.tensor(nb_mv, dtype=torch.float32, device=device),
        )

    nb_ui, nb_uv, g_u, y_u, _ = build_m3ed_history('test')
    d_u = np.load(ROOT / 'utt_test.npz', allow_pickle=True)
    assert np.array_equal(d_u['y'].astype(int), y_u)
    norm_u = torch.load(DIR / 'models/M3ED_raw_norm.pt', map_location='cpu', weights_only=False)
    X_u = [torch.tensor((d_u[m].astype(np.float32) - norm_u['means'][m]) / norm_u['stds'][m], dtype=torch.float32, device=device) for m in 'TAV']
    y_tr_u = torch.tensor(np.load(DIR / 'cache_tv/M3ED_train.npz')['y'].mean(axis=0), dtype=torch.float32, device=device)
    out['M3ED'] = dict(
        X_te=X_u, y=y_u, g=g_u, dims=[768, 342, 1024], L=7, y_tr_prior=y_tr_u,
        nb_i=torch.tensor(nb_ui, dtype=torch.long, device=device),
        nb_v=torch.tensor(nb_uv, dtype=torch.float32, device=device),
    )
    return out


def load_p0_m1_m2_test(cell: str):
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

    core = np.stack([np.load(b_dir / f's{s}_test.npz')['core'][:6] for s in SEEDS]).astype(np.float32)
    knn = np.stack([np.load(b_dir / f's{s}_test.npz')['prior'][:6] for s in SEEDS]).astype(np.float32)
    ctx_p0 = np.stack([np.load(h_dir / f'{tag}{s}_test.npz')['p'][:6] for s in SEEDS]).astype(np.float32)
    return core, knn, ctx_p0


@torch.no_grad()
def predict_m2_test(proto_d, arm_name: str, weight_dir: Path, device,
                    hidden=128, use_prior=True, use_diff=True, zero_hist=False,
                    use_clean_ctx_p0=False, save_dir: Path = None):
    fix6_masks_f = torch.stack([c.MODE_MASKS[cn] for cn in c.FIX6]).float().to(device)
    n_te = len(proto_d['y'])
    X_te, nb_i, nb_v = proto_d['X_te'], proto_d['nb_i'], proto_d['nb_v']
    preds = []
    for seed in SEEDS:
        if use_clean_ctx_p0:
            net = c.CleanCtxHead(proto_d['dims'], proto_d['L']).to(device)
        else:
            net = FlexibleParallelM2(
                proto_d['dims'], proto_d['L'], proto_d['y_tr_prior'],
                hidden=hidden, use_prior=use_prior, use_diff=use_diff, zero_hist=zero_hist,
            ).to(device)
        net.load_state_dict(torch.load(weight_dir / f'{arm_name}_s{seed}.pt', map_location=device, weights_only=True), strict=True)
        net.eval()
        out = []
        for ci in range(6):
            m_f = fix6_masks_f[ci][None].expand(n_te, 3)
            chunks = []
            for ids in torch.arange(n_te, device=device).split(512):
                xb = [t[ids] for t in X_te]
                nbx = [t[nb_i[ids]] for t in X_te]
                logits = net(xb, m_f[ids], nbx, nb_v[ids]) if use_clean_ctx_p0 else net(xb, nbx, m_f[ids], nb_v[ids])
                chunks.append(torch.sigmoid(logits))
            out.append(torch.cat(chunks, dim=0))
        arr = torch.stack(out, dim=0).cpu().numpy().astype(np.float32)
        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(save_dir / f'{arm_name}_s{seed}_test.npz', p=arr)
        preds.append(arr)
    return np.stack(preds)


@torch.no_grad()
def benchmark_efficiency(proto_d, arm_name: str, weight_dir: Path, device, use_clean_ctx_p0=False):
    if use_clean_ctx_p0:
        net = c.CleanCtxHead(proto_d['dims'], proto_d['L']).to(device)
    else:
        net = FlexibleParallelM2(proto_d['dims'], proto_d['L'], proto_d['y_tr_prior']).to(device)
    net.load_state_dict(torch.load(weight_dir / f'{arm_name}_s1.pt', map_location=device, weights_only=True), strict=True)
    net.eval()
    X_te, nb_i, nb_v = proto_d['X_te'], proto_d['nb_i'], proto_d['nb_v']
    m_all = torch.tensor([[1.0, 1.0, 0.0]], device=device)

    res = {}
    for bs in (1, 64):
        ids = torch.arange(bs, device=device)
        xb = [t[ids] for t in X_te]
        nbx = [t[nb_i[ids]] for t in X_te]
        mb = m_all.expand(bs, 3)
        nv = nb_v[ids]
        for _ in range(20):
            _ = net(xb, mb, nbx, nv) if use_clean_ctx_p0 else net(xb, nbx, mb, nv)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        iters = 200
        for _ in range(iters):
            _ = net(xb, mb, nbx, nv) if use_clean_ctx_p0 else net(xb, nbx, mb, nv)
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0 / iters
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        res[f'latency_B{bs}_ms'] = round(dt_ms, 4)
        res[f'peak_vram_B{bs}_MB'] = round(peak_mb, 2)
    return res


def full_metrics_with_fn(b, y, p_for_map):
    m = c.calc_metrics(b, y, p_for_map)
    m['FN'] = float((~b & (y == 1)).sum(axis=(-1, -2)).mean())
    return m


def apply_locked_cfg(core, knn, p_m2, cfg):
    p_base, p_fused = st.fuse((core, knn, p_m2), cfg['lam'], cfg['w'])
    cuts = np.asarray(cfg['cuts'], dtype=np.float64)[:, :, None, None]
    prior = np.asarray(cfg['prior'], dtype=np.float64)
    alpha = float(cfg['alpha'])
    d0 = p_fused > 0.25
    d1 = p_fused > cuts
    adj = st.logit(p_fused) - alpha * prior
    d2 = st.rank(adj, d1.sum(-1))
    assert np.array_equal(d2.sum(-1), d1.sum(-1))
    return dict(p_fused=p_fused, adj=adj, D0=d0, D1=d1, D2=d2)


def main():
    t0 = time.time()
    verify_lock_strict()
    device = torch.device('cuda:0')

    sel = json.loads((DIR / 'selected_candidates.json').read_text())
    cal_configs = json.loads((DIR / 'calibration_configs.json').read_text())
    train_meta = json.loads((DIR / 'train_meta.json').read_text())
    selected_repairs = sel['selected_repair_candidates_for_9cell']
    eval_arms_9cell = ['A0_P0', 'A1_P0Retrain', 'B1'] + selected_repairs
    print('  Evaluating 9-cell arms:', eval_arms_9cell, flush=True)

    protos = load_test_protos(device)
    test_m2 = {}  # (proto, arm) -> [3, 6, N, L]

    # Reuse M3ED B1 and A1_P0Retrain test predictions from Phase 1 (or predict from locked Phase 1 weights)
    test_m2[('M3ED', 'B1')] = np.stack([np.load(P1_DIR / f'part2_m3ed_m2/P1_SharedRaw_s{s}_test.npz')['p'][:6] for s in SEEDS]).astype(np.float32)
    test_m2[('M3ED', 'A1_P0Retrain')] = np.stack([np.load(P1_DIR / f'part2_m3ed_m2/P0_Retrain_s{s}_test.npz')['p'][:6] for s in SEEDS]).astype(np.float32)

    for proto in ('MOSEI_U', 'MOSEI_A'):
        mdir = DIR / 'models' / proto
        test_m2[(proto, 'A1_P0Retrain')] = predict_m2_test(protos[proto], 'A1_P0Retrain', mdir, device, use_clean_ctx_p0=True, save_dir=mdir)
        test_m2[(proto, 'B1')] = predict_m2_test(protos[proto], 'B1', mdir, device, save_dir=mdir)

    for proto in ('MOSEI_U', 'MOSEI_A', 'M3ED'):
        mdir = DIR / 'models' / proto
        for arm in selected_repairs:
            test_m2[(proto, arm)] = predict_m2_test(protos[proto], arm, mdir, device, save_dir=mdir)

    # Part E ablations on MOSEI_U and M3ED
    for proto in ('MOSEI_U', 'M3ED'):
        mdir = DIR / 'models' / proto
        for ename, kw in PART_E_SPECS:
            test_m2[(proto, ename)] = predict_m2_test(protos[proto], ename, mdir, device, save_dir=mdir, **kw)

    # Collect all output tables
    summary_rows = []
    paired_rows = []
    lodo_rows = []
    seed_rows = []
    cond_rows = []
    class_rows = []
    pair_rows = []
    part_e_rows = []
    part_b_test_rows = []

    for cell in ALL_CELLS:
        proto = PROTO_FOR_CELL[cell]
        y_te = protos[proto]['y']
        g_te = protos[proto]['g']
        core_te, knn_te, ctx_p0_te = load_p0_m1_m2_test(cell)
        group_boot = st.draw(g_te, cell == st.first)
        lnames = LABELS_M3ED if proto == 'M3ED' else LABELS_MOSEI
        L = len(lnames)

        dec_by_arm = {}
        for arm in eval_arms_9cell:
            p_m2 = ctx_p0_te if arm == 'A0_P0' else test_m2[(proto, arm)]
            cfg = cal_configs[cell][arm]
            dec = apply_locked_cfg(core_te, knn_te, p_m2, cfg)
            dec_by_arm[arm] = dec

            for dname in ('D0', 'D1', 'D2'):
                m = full_metrics_with_fn(dec[dname], y_te, dec['p_fused'])
                summary_rows.append(dict(
                    cell=cell, proto=proto, arm=arm, decoder=dname,
                    w_mean=float(np.mean(cfg['w'])), alpha=float(cfg['alpha']),
                    **m,
                ))

            # Per-seed, per-condition, per-class, per-pair on D2
            b2 = dec['D2']
            pf = dec['p_fused']
            for s in range(3):
                ms = full_metrics_with_fn(b2[s:s + 1], y_te, pf[s:s + 1])
                seed_rows.append(dict(cell=cell, arm=arm, seed=s + 1, **ms))
            for ci, cname in enumerate(c.FIX6):
                bc = b2[:, ci:ci + 1]
                pc = pf[:, ci:ci + 1]
                tp_c = (bc & (y_te == 1)).sum(axis=-2)
                den_c = bc.sum(axis=-2) + y_te.sum(axis=0)
                mi_c = float((200.0 * tp_c.sum(axis=-1) / np.clip(den_c.sum(axis=-1), 1, None)).mean())
                ma_c = float((200.0 * tp_c / np.clip(den_c, 1, None)).mean())
                ap_c = float(np.mean([average_precision_score(y_te, pc[s, 0], average='macro') * 100.0 for s in range(3)]))
                k_c = bc.sum(axis=-1)
                t_c = (bc & (y_te == 1)).sum(axis=-1)
                pp_c = t_c * (t_c - 1) / 2.0
                cond_rows.append(dict(
                    cell=cell, arm=arm, condition=cname,
                    Micro=mi_c, Macro=ma_c, mAP=ap_c,
                    TruePairs=float(pp_c.sum(axis=-1).mean()),
                    FalsePairs=float((k_c * (k_c - 1) / 2.0 - pp_c).sum(axis=-1).mean()),
                ))
            for li, lname in enumerate(lnames):
                f1s = [f1_score(y_te[:, li], b2[s, ci, :, li], zero_division=0) * 100.0 for s in range(3) for ci in range(6)]
                aps = [average_precision_score(y_te[:, li], pf[s, ci, :, li]) * 100.0 for s in range(3) for ci in range(6)]
                class_rows.append(dict(cell=cell, arm=arm, label=lname, F1=float(np.mean(f1s)), AP=float(np.mean(aps))))
            ii_p, jj_p = np.triu_indices(L, 1)
            for a_i, b_i in zip(ii_p, jj_p):
                pred_p = b2[..., a_i] & b2[..., b_i]
                true_p = (y_te[:, a_i] == 1) & (y_te[:, b_i] == 1)
                tp_p = float((pred_p & true_p[None, None, :]).sum(axis=-1).mean())
                fp_p = float((pred_p & (~true_p[None, None, :])).sum(axis=-1).mean())
                pair_rows.append(dict(cell=cell, arm=arm, pair=f'{lnames[a_i]}+{lnames[b_i]}', TruePairs=tp_p, FalsePairs=fp_p))

            # Part B test cross-check on M3ED for A0_P0 & B1
            if proto == 'M3ED' and arm in ('A0_P0', 'B1'):
                for stg, sc, bp in [
                    ('1_M2_raw_025', p_m2, p_m2 > 0.25),
                    ('2_Fused_D0_025', dec['p_fused'], dec['D0']),
                    ('3_Calib_D1', dec['p_fused'], dec['D1']),
                    ('4_Rerank_D2', dec['adj'], dec['D2']),
                ]:
                    for r in analyze_stage(sc, bp, y_te, cell, 'P0' if arm == 'A0_P0' else 'P1_SharedRaw', stg):
                        r['split'] = 'test'
                        part_b_test_rows.append(r)

        # Paired 2,000-resample Bootstrap on D2: each new arm vs A0_P0, and selected_repairs vs B1
        boot_cache = {arm: st.boot(dec_by_arm[arm]['D2'], dec_by_arm[arm]['p_fused'], y_te, group_boot) for arm in eval_arms_9cell}
        contrasts = [(a, 'A0_P0') for a in eval_arms_9cell if a != 'A0_P0'] + [(a, 'B1') for a in selected_repairs]
        for a_new, a_ref in contrasts:
            d_ci = st.delta(boot_cache[a_new], boot_cache[a_ref])
            for met, info in d_ci.items():
                paired_rows.append(dict(cell=cell, contrast=f'{a_new}_vs_{a_ref}', metric=met, **info))

        # Print concise cell summary
        r0 = [r for r in summary_rows if r['cell'] == cell and r['arm'] == 'A0_P0' and r['decoder'] == 'D2'][0]
        r1 = [r for r in summary_rows if r['cell'] == cell and r['arm'] == 'B1' and r['decoder'] == 'D2'][0]
        print(f"  [{cell:25s}] P0={r0['Micro']:.3f}/{r0['Macro']:.3f}/{r0['mAP']:.3f}/{r0['Multi']:.3f} -> "
              f"B1={r1['Micro']:.3f}/{r1['Macro']:.3f}/{r1['mAP']:.3f}/{r1['Multi']:.3f} "
              f"(FP_p {r0['FalsePairs']:.1f}->{r1['FalsePairs']:.1f})", flush=True)

        # M3ED 11-drama LODO for B1 and selected_repairs vs A0_P0
        if proto == 'M3ED':
            dramas = sorted(np.unique(g_te).tolist())
            for dr in dramas:
                keep = (g_te != dr)
                y_k = y_te[keep]
                for arm in ['B1'] + selected_repairs:
                    mn = c.calc_metrics(dec_by_arm[arm]['D2'][:, :, keep, :], y_k, dec_by_arm[arm]['p_fused'][:, :, keep, :])
                    mr = c.calc_metrics(dec_by_arm['A0_P0']['D2'][:, :, keep, :], y_k, dec_by_arm['A0_P0']['p_fused'][:, :, keep, :])
                    lodo_rows.append(dict(
                        cell=cell, contrast=f'{arm}_vs_A0_P0', dropped_drama=dr,
                        dMicro=mn['Micro'] - mr['Micro'], dMacro=mn['Macro'] - mr['Macro'],
                        dmAP=mn['mAP'] - mr['mAP'], dMulti=mn['Multi'] - mr['Multi'],
                        dTruePairs=mn['TruePairs'] - mr['TruePairs'], dFalsePairs=mn['FalsePairs'] - mr['FalsePairs'],
                    ))

        # Part E single-factor ablations on U-LDDU and M3ED-TAILOR
        if cell in PART_E_CELLS:
            b1_boot = boot_cache['B1']
            for ename, _ in PART_E_SPECS:
                cfg_e = cal_configs[cell][ename]
                dec_e = apply_locked_cfg(core_te, knn_te, test_m2[(proto, ename)], cfg_e)
                me = full_metrics_with_fn(dec_e['D2'], y_te, dec_e['p_fused'])
                eb = st.boot(dec_e['D2'], dec_e['p_fused'], y_te, group_boot)
                d_vs_b1 = st.delta(eb, b1_boot)
                part_e_rows.append(dict(
                    cell=cell, ablation=ename,
                    params=train_meta[f'{proto}::{ename}']['params'],
                    train_time_sec=train_meta[f'{proto}::{ename}']['elapsed_sec'],
                    **me,
                    dMicro_vs_B1=d_vs_b1['Micro']['delta'], sig_Micro=d_vs_b1['Micro']['sig'],
                    dMacro_vs_B1=d_vs_b1['Macro']['delta'], sig_Macro=d_vs_b1['Macro']['sig'],
                    dmAP_vs_B1=d_vs_b1['mAP']['delta'], sig_mAP=d_vs_b1['mAP']['sig'],
                    dMulti_vs_B1=d_vs_b1['Multi']['delta'], sig_Multi=d_vs_b1['Multi']['sig'],
                    dFalsePairs_vs_B1=d_vs_b1['FalsePairs']['delta'], sig_FP=d_vs_b1['FalsePairs']['sig'],
                ))

    # Efficiency benchmark
    eff_rows = []
    for proto in ('MOSEI_U', 'MOSEI_A', 'M3ED'):
        wdir_b1 = (P1_DIR / 'part2_m3ed_m2') if proto == 'M3ED' else (DIR / 'models' / proto)
        name_b1 = 'P1_SharedRaw' if proto == 'M3ED' else 'B1'
        eb1 = benchmark_efficiency(protos[proto], name_b1, wdir_b1, device, use_clean_ctx_p0=False)
        eff_rows.append(dict(
            proto=proto, arm='P1_SharedRaw',
            params=train_meta[f'{proto}::B1']['params'],
            train_time_3seed_sec=train_meta[f'{proto}::B1']['elapsed_sec'],
            **eb1,
        ))
        wdir_p0 = (P1_DIR / 'part2_m3ed_m2') if proto == 'M3ED' else (DIR / 'models' / proto)
        name_p0 = 'P0_Retrain' if proto == 'M3ED' else 'A1_P0Retrain'
        ep0 = benchmark_efficiency(protos[proto], name_p0, wdir_p0, device, use_clean_ctx_p0=True)
        eff_rows.append(dict(
            proto=proto, arm='A1_P0Retrain_Raw64',
            params=train_meta[f'{proto}::A1_P0Retrain']['params'],
            train_time_3seed_sec=train_meta[f'{proto}::A1_P0Retrain']['elapsed_sec'],
            **ep0,
        ))

    write_csv(DIR / 'nine_cell_summary.csv', summary_rows)
    write_csv(DIR / 'paired_bootstrap.csv', paired_rows)
    write_csv(DIR / 'm3ed_lodo.csv', lodo_rows)
    write_csv(DIR / 'per_seed.csv', seed_rows)
    write_csv(DIR / 'per_condition.csv', cond_rows)
    write_csv(DIR / 'per_class.csv', class_rows)
    write_csv(DIR / 'per_pair.csv', pair_rows)
    write_csv(DIR / 'm2_component_ablation.csv', part_e_rows)
    write_csv(DIR / 'efficiency.csv', eff_rows)

    # Merge Part B valid + test rows cleanly
    valid_b = []
    with (DIR / 'multi_error_decomposition.csv').open('r', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if 'split' not in r or not r['split']:
                r['split'] = 'valid'
            if r['split'] == 'valid':
                valid_b.append(r)
    write_csv(DIR / 'multi_error_decomposition.csv', valid_b + part_b_test_rows)

    print(f'\n[DONE Stage 2 Locked Test Eval] All CSVs written in {time.time() - t0:.1f}s!', flush=True)


if __name__ == '__main__':
    main()
