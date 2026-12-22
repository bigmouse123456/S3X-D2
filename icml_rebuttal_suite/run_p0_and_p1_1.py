"""ICML Rebuttal Suite — Part 1 (Pure CPU, Zero Retraining):
  P0-1: Zero-Text-Leakage Perturbation Audit & Utterance ID / Label Alignment Check
  P0-2: Complete 9-Cell mAP (vs C0 & vs C0+M2+M3), Per-Seed Breakdown, Fixed-C0-K Summary
  P0-3: Text-Missing Subset (AV/A/V) Equal-FP / Equal-FalsePair Budget + M3ED 11-Drama LODO
  P1-1: M1 2x2 Factorial Ablation — Mean Donor + kNN Vote (Val-only fit -> LOCK -> Test Bootstrap)

Strictly read-only on all existing locked directories. Writes only under icml_rebuttal_suite/.
"""
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

ROOT = Path('/home/lyz/CARAT_research_20261213')
OUT = ROOT / 'icml_rebuttal_suite'
OUT.mkdir(parents=True, exist_ok=True)

sys.path[:0] = [
    str(ROOT / 's3x_all_matrix_audit/nine'),
    str(ROOT / 's3x_all_matrix_audit'),
    str(ROOT / 's3x_all_matrix'),
]
import verify as vf
import stats as st
import core as c_mod


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_csv(path: Path, rows: list):
    if not rows:
        return
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def load_unified_cell(i: int, k: str, sp: str, y_ref: np.ndarray):
    """Load exact unified 9-cell (s3_bundle, c0_bundle) matching unified_nine.csv."""
    ds = 'utt' if i >= 6 else 'mo'
    if k == vf.first:
        bdir = ROOT / 's3x_all_matrix_audit/nine/supplement/B_standard'
        a = np.stack([np.load(bdir / f's{s}_{sp}.npz')['core'] for s in (1, 2, 3)])
        b = np.stack([np.load(bdir / f's{s}_{sp}.npz')['prior'] for s in (1, 2, 3)])
        h = vf.dat(k, sp)[2]
        s3_bundle = (a, b, h)
    else:
        s3_bundle = vf.dat(k, sp)

    if k.endswith('tailor'):
        p = np.load((vf.A if k == vf.ak else vf.T / ds) / f'U2_{sp}.npz')['p'][:6][None]
    elif i < 6:
        split, bb = k[9:].split('_')
        z = np.load(vf.M / split / 'probs' / ('carat_c0_u2.npz' if bb == 'carat' else 'lddu_u2_rm.npz'))
        p = np.stack([z[sp + '_' + cn] for cn in vf.conds])[None]
        assert np.array_equal(z[sp + '_labels'], y_ref)
    else:
        p = np.load(vf.O / (k + '_c0_valid.npy')) if sp == 'valid' else np.load(vf.U / (k + '_data.npz'))['c0']
    c0_bundle = (np.repeat(p, 3, axis=0), np.zeros_like(p).repeat(3, axis=0), s3_bundle[2])
    return s3_bundle, c0_bundle


def run_p0_1_leak_and_id():
    print('=== [P0-1] Zero-Text-Leakage Perturbation & Utterance ID Alignment ===', flush=True)
    res = {'id_alignment': {}, 'text_leak_perturbation': {}}

    # 1. Utterance ID & label alignment checks
    for ds, name in (('mo', 'CMU-MOSEI 768-d'), ('utt', 'Utterance-level M3ED')):
        tr, va, te = [np.load(ROOT / f'{ds}_{sp}.npz', allow_pickle=True) for sp in ('train', 'valid', 'test')]
        # Check disjoint groups across train / valid / test
        g_tr, g_va, g_te = set(tr['g']), set(va['g']), set(te['g'])
        overlap_tr_te = len(g_tr & g_te)
        overlap_va_te = len(g_va & g_te)
        overlap_tr_va = len(g_tr & g_va)
        # Check MOSEI C0 label arrays match mo_test.npz verbatim
        res['id_alignment'][ds] = dict(
            dataset=name,
            n_train=len(tr['y']), n_valid=len(va['y']), n_test=len(te['y']),
            groups_train=len(g_tr), groups_valid=len(g_va), groups_test=len(g_te),
            group_overlap_tr_te=overlap_tr_te, group_overlap_va_te=overlap_va_te, group_overlap_tr_va=overlap_tr_va,
        )
        print(f'  [{ds}] N=({len(tr["y"])},{len(va["y"])},{len(te["y"])}) G=({len(g_tr)},{len(g_va)},{len(g_te)}) overlaps=({overlap_tr_te},{overlap_va_te},{overlap_tr_va})', flush=True)

    # 2. Live Text-Perturbation Zero-Leakage Audit on CleanCtxHead (AV, A, V)
    # Test M3ED strict CleanCtxHead (from core.py) with huge random noise added to T on AV/A/V!
    te_utt = np.load(ROOT / 'utt_test.npz', allow_pickle=True)
    m3_ckpt = torch.load(ROOT / 'paper_final_9cell/m3ed_strict_m3/Clean_Causal1.pt', map_location='cpu', weights_only=True)
    T_dim, A_dim, V_dim, L = te_utt['T'].shape[1], te_utt['A'].shape[1], te_utt['V'].shape[1], te_utt['y'].shape[1]
    ctx_net = c_mod.CleanCtxHead((T_dim, A_dim, V_dim), L).eval()
    ctx_net.load_state_dict(m3_ckpt, strict=True)
    # Build dummy batch with random neighbor indices
    N_sub = 256
    T0 = torch.tensor(te_utt['T'][:N_sub], dtype=torch.float32)
    A0 = torch.tensor(te_utt['A'][:N_sub], dtype=torch.float32)
    V0 = torch.tensor(te_utt['V'][:N_sub], dtype=torch.float32)
    T_noise = T0 + torch.randn_like(T0) * 1e4
    nb_idx = torch.randint(0, N_sub, (N_sub, 2))
    nb_val = torch.ones((N_sub, 2), dtype=torch.float32)

    max_diffs = {}
    with torch.no_grad():
        for cname in ('AV', 'A', 'V'):
            m = c_mod.MODE_MASKS[cname].float().expand(N_sub, 3)
            # Perturb BOTH current and neighbor text T -> T_noise!
            p1 = torch.sigmoid(ctx_net([T0, A0, V0], m, [T0[nb_idx], A0[nb_idx], V0[nb_idx]], nb_val))
            p2 = torch.sigmoid(ctx_net([T_noise, A0, V0], m, [T_noise[nb_idx], A0[nb_idx], V0[nb_idx]], nb_val))
            diff = float((p1 - p2).abs().max().item())
            max_diffs[f'm3ed_CleanCtxHead_{cname}'] = diff
            assert diff == 0.0, f'Text leak detected in {cname}: {diff}'

    # Also verify MOSEI Aligned CleanCtxHead saved checkpoint via live perturbation
    at_m3_pt = ROOT / 'paper_final_9cell/mosei768_aligned_tailor/m3/Clean_Causal1.pt'
    if at_m3_pt.is_file():
        sd_at = torch.load(at_m3_pt, map_location='cpu', weights_only=True)
        T_m = torch.randn(N_sub, 768)
        A_m = torch.randn(N_sub, 74)
        V_m = torch.randn(N_sub, 35)
        T_m_noise = T_m + torch.randn_like(T_m) * 1e4
        ctx_mo = c_mod.CleanCtxHead((768, 74, 35), 6).eval()
        ctx_mo.load_state_dict(sd_at, strict=True)
        with torch.no_grad():
            for cname in ('AV', 'A', 'V'):
                m = c_mod.MODE_MASKS[cname].float().expand(N_sub, 3)
                p1 = torch.sigmoid(ctx_mo([T_m, A_m, V_m], m, [T_m[nb_idx], A_m[nb_idx], V_m[nb_idx]], nb_val))
                p2 = torch.sigmoid(ctx_mo([T_m_noise, A_m, V_m], m, [T_m_noise[nb_idx], A_m[nb_idx], V_m[nb_idx]], nb_val))
                diff = float((p1 - p2).abs().max().item())
                max_diffs[f'mosei_CleanCtxHead_{cname}'] = diff
                assert diff == 0.0, f'Text leak detected in MOSEI {cname}: {diff}'

    res['text_leak_perturbation'] = max_diffs
    print('  [Zero-Text-Leakage Perturbation] max_abs_diff:', max_diffs, flush=True)
    (OUT / 'p0_1_leak_and_id.json').write_text(json.dumps(res, indent=2))
    return res


def run_p0_2_and_p0_3():
    print('\n=== [P0-2 & P0-3] 9-Cell mAP, Per-Seed, Fixed-K, No-Text EqFP, M3ED LODO ===', flush=True)
    fair_cfgs = json.loads((vf.O / 'fair_configs.json').read_text())
    eq_lock = json.loads((ROOT / 'equal_fp_budget_eval/val_thresholds.json').read_text())
    b_bridge_cfg = json.loads((ROOT / 's3x_all_matrix_audit/nine/supplement/B_bridge_config.json').read_text())

    map_rows, seed_rows, fk_rows, notext_rows, lodo_rows = [], [], [], [], []
    notext_idx = [vf.conds.index(cn) for cn in ('AV', 'A', 'V')]  # [2, 4, 5]

    for i, k in enumerate(vf.keys):
        ds = 'utt' if i >= 6 else 'mo'
        y_te = np.load(ROOT / f'{ds}_test.npz')['y'].astype(int)
        g_raw = np.load(ROOT / f'{ds}_test.npz')['g']
        grp = st.draw(g_raw, k == vf.first)

        s3_te, c0_te = load_unified_cell(i, k, 'test', y_te)
        cfg_s3 = b_bridge_cfg[k]['standard'] if k == vf.first else vf.read(vf.O / (k + '.json'))['refit']
        cfg_c0m3 = fair_cfgs[k]['C0+M3+M4']

        dec_s3 = st.decode(s3_te, cfg_s3)
        dec_c0m3 = st.decode(c0_te, cfg_c0m3)

        b_q0c, p_full = dec_s3['Q0C']
        b_c0 = (c0_te[0] > 0.25)
        p_c0 = c0_te[0]
        b_c0m3, p_c0m3 = dec_c0m3['Q0C']

        # --- P0-2a: Full mAP Bootstrap vs C0 AND vs C0+M2+M3 ---
        m_full = st.boot(b_q0c, p_full, y_te, grp)
        m_c0 = st.boot(b_c0, p_c0, y_te, grp)
        m_c0m3 = st.boot(b_c0m3, p_c0m3, y_te, grp)
        ci_c0 = st.delta(m_full, m_c0)
        ci_c0m3 = st.delta(m_full, m_c0m3)
        map_rows.append(dict(
            cell=k,
            C0_mAP=round(float(m_c0['mAP'][0]), 3),
            C0M2M3_mAP=round(float(m_c0m3['mAP'][0]), 3),
            Full_mAP=round(float(m_full['mAP'][0]), 3),
            d_vs_C0=round(float(ci_c0['mAP']['delta']), 3),
            lo_vs_C0=round(float(ci_c0['mAP']['lo']), 3),
            hi_vs_C0=round(float(ci_c0['mAP']['hi']), 3),
            sig_vs_C0=bool(ci_c0['mAP']['sig']),
            d_vs_C0M2M3=round(float(ci_c0m3['mAP']['delta']), 3),
            lo_vs_C0M2M3=round(float(ci_c0m3['mAP']['lo']), 3),
            hi_vs_C0M2M3=round(float(ci_c0m3['mAP']['hi']), 3),
            sig_vs_C0M2M3=bool(ci_c0m3['mAP']['sig']),
        ))
        print(f'  [P0-2 mAP] {k:25s}: C0={m_c0["mAP"][0]:.3f} | C0+M2+M3={m_c0m3["mAP"][0]:.3f} | Full={m_full["mAP"][0]:.3f} | d(vs C0+M2+M3)={ci_c0m3["mAP"]["delta"]:+.3f}{"*" if ci_c0m3["mAP"]["sig"] else " "}', flush=True)

        # --- P0-2b: Per-Seed Breakdown (s1, s2, s3) ---
        for s_i in range(3):
            mi_s, ma_s = st.f1(b_q0c[s_i:s_i + 1], y_te)
            # per-seed mAP
            aps = [100.0 * average_precision_score(y_te, p_full[s_i, c_i], average='macro') for c_i in range(6)]
            kp = b_q0c[s_i].sum(-1)
            ktp = (b_q0c[s_i] & (y_te[None] == 1)).sum(-1)
            tp_p = ((ktp * (ktp - 1)) // 2).sum(-1).mean()
            fp_p = (((kp * (kp - 1)) // 2) - ((ktp * (ktp - 1)) // 2)).sum(-1).mean()
            seed_rows.append(dict(
                cell=k, seed=s_i + 1, Micro=round(float(mi_s), 3), Macro=round(float(ma_s), 3),
                mAP=round(float(np.mean(aps)), 3), TruePairs=round(float(tp_p), 2), FalsePairs=round(float(fp_p), 2),
            ))

        # --- P0-2c: Fixed-C0-K (exact per-utterance K from C0) ---
        k_c0 = b_c0.sum(-1)
        b_fk_full = st.rank(p_full, k_c0)
        b_fk_c0m3 = st.rank(p_c0m3, k_c0)
        m_fk_full = st.boot(b_fk_full, None, y_te, grp)
        m_fk_c0m3 = st.boot(b_fk_c0m3, None, y_te, grp)
        ci_fk_c0 = st.delta(m_fk_full, m_c0)
        ci_fk_c0m3 = st.delta(m_fk_full, m_fk_c0m3)
        fk_rows.append(dict(
            cell=k,
            dMi_vs_C0=round(float(ci_fk_c0['Micro']['delta']), 3), sig_Mi_C0=bool(ci_fk_c0['Micro']['sig']),
            dMa_vs_C0=round(float(ci_fk_c0['Macro']['delta']), 3), sig_Ma_C0=bool(ci_fk_c0['Macro']['sig']),
            dTP_vs_C0=round(float(ci_fk_c0['TruePairs']['delta']), 2), sig_TP_C0=bool(ci_fk_c0['TruePairs']['sig']),
            dMi_vs_C0M2M3=round(float(ci_fk_c0m3['Micro']['delta']), 3), sig_Mi_C0M2M3=bool(ci_fk_c0m3['Micro']['sig']),
            dTP_vs_C0M2M3=round(float(ci_fk_c0m3['TruePairs']['delta']), 2), sig_TP_C0M2M3=bool(ci_fk_c0m3['TruePairs']['sig']),
        ))

        # --- P0-3a: Text-Missing Subset (AV, A, V) Equal-FP & Equal-FalsePair Budget (using locked val_thresholds.json!) ---
        for ref_name, m_ref_full, b_ref_full in (('C0', None, b_c0), ('C0+M2+M3', None, b_c0m3)):
            ref_key = 'C0' if ref_name == 'C0' else 'C0+M3+Q0C'
            b_ref_nt = b_ref_full[:, notext_idx]
            m_ref_nt = st.boot(b_ref_nt, None, y_te, grp)
            for mode in ('fp', 'fpair'):
                taus = np.array(eq_lock['thresholds'][k][ref_key][mode])[:, notext_idx, None, None]
                b_eq_nt = (p_full[:, notext_idx] > taus)
                m_eq_nt = st.boot(b_eq_nt, None, y_te, grp)
                ci_nt = st.delta(m_eq_nt, m_ref_nt)
                notext_rows.append(dict(
                    cell=k, ref=ref_name, budget=mode,
                    dMi=round(float(ci_nt['Micro']['delta']), 3), lo_Mi=round(float(ci_nt['Micro']['lo']), 3), hi_Mi=round(float(ci_nt['Micro']['hi']), 3), sig_Mi=bool(ci_nt['Micro']['sig']),
                    dMa=round(float(ci_nt['Macro']['delta']), 3), sig_Ma=bool(ci_nt['Macro']['sig']),
                    dTP=round(float(ci_nt['TruePairs']['delta']), 2), sig_TP=bool(ci_nt['TruePairs']['sig']),
                    dFP=round(float(ci_nt['FP']['delta']), 1), dFPair=round(float(ci_nt['FalsePairs']['delta']), 1),
                ))

        # --- P0-3b: M3ED Leave-One-Drama-Out (11 test dramas) ---
        if i >= 6:
            dramas = sorted(set(str(x) for x in g_raw))
            assert len(dramas) == 11
            for dr in dramas:
                keep = (g_raw != dr)
                y_sub = y_te[keep]
                mi_f, ma_f = st.f1(b_q0c[:, :, keep], y_sub)
                mi_0, ma_0 = st.f1(b_c0[:, :, keep], y_sub)
                mi_b, ma_b = st.f1(b_c0m3[:, :, keep], y_sub)
                ap_f = np.mean([100.0 * average_precision_score(y_sub, p_full[s_i, c_i, keep], average='macro') for s_i in range(3) for c_i in range(6)])
                ap_0 = np.mean([100.0 * average_precision_score(y_sub, p_c0[0, c_i, keep], average='macro') for c_i in range(6)])
                ap_b = np.mean([100.0 * average_precision_score(y_sub, p_c0m3[s_i, c_i, keep], average='macro') for s_i in range(3) for c_i in range(6)])
                lodo_rows.append(dict(
                    cell=k, dropped_drama=dr, n_kept=int(keep.sum()),
                    dMi_vs_C0=round(float(mi_f - mi_0), 3), dMa_vs_C0=round(float(ma_f - ma_0), 3), dmAP_vs_C0=round(float(ap_f - ap_0), 3),
                    dMi_vs_C0M2M3=round(float(mi_f - mi_b), 3), dMa_vs_C0M2M3=round(float(ma_f - ma_b), 3), dmAP_vs_C0M2M3=round(float(ap_f - ap_b), 3),
                ))

    write_csv(OUT / 'p0_2_map_9cell.csv', map_rows)
    write_csv(OUT / 'p0_2_per_seed.csv', seed_rows)
    write_csv(OUT / 'p0_2_fixed_k.csv', fk_rows)
    write_csv(OUT / 'p0_3_notext_eqfp.csv', notext_rows)
    write_csv(OUT / 'p0_3_m3ed_lodo.csv', lodo_rows)
    print('  Saved P0-2 and P0-3 CSVs!', flush=True)


def run_p1_1_mean_plus_knn():
    print('\n=== [P1-1] M1 2x2 Factorial Ablation: Mean Donor + kNN Vote (TAILOR x 3 Protocols) ===', flush=True)
    S = ROOT / 's3x_all_matrix_audit/nine/supplement'
    specs = [
        ('U', 'mosei768_unaligned_tailor', 'mo', S / 'U_mean'),
        ('A', 'mosei768_aligned_tailor', 'mo', S / 'A_mean'),
        ('M', 'm3ed_tailor', 'utt', S / 'M_mean'),
    ]

    # Phase 1: Validation-only fit for Mean + kNN (using exact same st.fit rule as Full!)
    cfgs = {}
    lock_files = {'run_p0_and_p1_1.py': sha256(OUT / 'run_p0_and_p1_1.py')}
    for tag, k, ds, mdir in specs:
        y_tr = np.load(ROOT / f'{ds}_train.npz')['y'].astype(int)
        y_va = np.load(ROOT / f'{ds}_valid.npz')['y'].astype(int)
        full_va = vf.dat(k, 'valid')  # (cca_core, cca_knn_prior, m2_ctx)
        mean_core_va = np.stack([np.load(mdir / f's{s}_valid.npz')['core'][:6] for s in (1, 2, 3)])
        for s in (1, 2, 3):
            lock_files[f'{tag}_mean_s{s}_valid.npz'] = sha256(mdir / f's{s}_valid.npz')
        # Assemble Mean Donor core + CCA kNN prior + identical M2 ctx!
        mean_knn_va = (mean_core_va, full_va[1], full_va[2])
        cfg_mk = st.fit(mean_knn_va, y_va, y_tr, True)
        cfgs[k] = cfg_mk
        print(f'  [{k}] Val-only fit Mean+kNN: lam={cfg_mk["lam"]}, w={cfg_mk["w"]}, alpha={cfg_mk["alpha"]}', flush=True)

    (OUT / 'p1_1_config.json').write_text(json.dumps(cfgs, indent=2))
    lock_files['p1_1_config.json'] = sha256(OUT / 'p1_1_config.json')
    (OUT / 'p1_1_LOCK.json').write_text(json.dumps(dict(timestamp=time.strftime('%Y-%m-%d %H:%M:%S'), files=lock_files), indent=2))
    print('  p1_1_LOCK.json written BEFORE test evaluation!', flush=True)

    # Phase 2: Single-pass test evaluation + 2x2 factorial comparison with 2,000-resample grouped Bootstrap!
    rows_2x2 = []
    rows_ci = []
    for tag, k, ds, mdir in specs:
        y_te = np.load(ROOT / f'{ds}_test.npz')['y'].astype(int)
        g_raw = np.load(ROOT / f'{ds}_test.npz')['g']
        grp = st.draw(g_raw, False)

        full_te = vf.dat(k, 'test')
        mean_core_te = np.stack([np.load(mdir / f's{s}_test.npz')['core'][:6] for s in (1, 2, 3)])
        mean_knn_te = (mean_core_te, full_te[1], full_te[2])

        # Load existing locked configs for Mean (no kNN), CCA (no kNN), Full (CCA + kNN)
        donor_cfg = json.loads((S / f'{tag}_donor_config.json').read_text())[k]
        full_cfg = vf.read(vf.O / (k + '.json'))['refit']

        # Decode all 4 cells of the 2x2 factorial table!
        # 1. Mean (no kNN)
        b_m0, p_m0 = st.decode((mean_core_te, np.zeros_like(full_te[1]), full_te[2]), donor_cfg['mean'])['Q0C']
        # 2. Mean + kNN (NEW!)
        b_m1, p_m1 = st.decode(mean_knn_te, cfgs[k])['Q0C']
        # 3. CCA (no kNN)
        b_c0, p_c0 = st.decode((full_te[0], np.zeros_like(full_te[1]), full_te[2]), donor_cfg['cca'])['Q0C']
        # 4. CCA + kNN (Full)
        b_c1, p_c1 = st.decode(full_te, full_cfg)['Q0C']

        mets = {
            'Mean_noKNN': st.boot(b_m0, p_m0, y_te, grp),
            'Mean+kNN': st.boot(b_m1, p_m1, y_te, grp),
            'CCA_noKNN': st.boot(b_c0, p_c0, y_te, grp),
            'CCA+kNN(Full)': st.boot(b_c1, p_c1, y_te, grp),
        }
        for arm_n, mv in mets.items():
            rows_2x2.append(dict(
                cell=k, arm=arm_n,
                Micro=round(float(mv['Micro'][0]), 3),
                Macro=round(float(mv['Macro'][0]), 3),
                Multi=round(float(mv['Multi'][0]), 3),
                mAP=round(float(mv['mAP'][0]), 3),
                TruePairs=round(float(mv['TruePairs'][0]), 2),
                FalsePairs=round(float(mv['FalsePairs'][0]), 2),
            ))

        # Key 2x2 paired contrasts:
        # (1) Pure feature reconstruction effect WITH kNN on: (CCA+kNN) - (Mean+kNN)
        # (2) Pure kNN vote effect ON Mean Donor: (Mean+kNN) - (Mean_noKNN)
        # (3) Pure kNN vote effect ON CCA Donor: (CCA+kNN) - (CCA_noKNN)
        for cname, a_k, b_k in [
            ('CCA+kNN - Mean+kNN (Recon w/ kNN)', 'CCA+kNN(Full)', 'Mean+kNN'),
            ('Mean+kNN - Mean_noKNN (kNN on Mean)', 'Mean+kNN', 'Mean_noKNN'),
            ('CCA+kNN - CCA_noKNN (kNN on CCA)', 'CCA+kNN(Full)', 'CCA_noKNN'),
        ]:
            ci = st.delta(mets[a_k], mets[b_k])
            rows_ci.append(dict(
                cell=k, contrast=cname,
                dMi=round(float(ci['Micro']['delta']), 3), lo_Mi=round(float(ci['Micro']['lo']), 3), hi_Mi=round(float(ci['Micro']['hi']), 3), sig_Mi=bool(ci['Micro']['sig']),
                dMa=round(float(ci['Macro']['delta']), 3), lo_Ma=round(float(ci['Macro']['lo']), 3), hi_Ma=round(float(ci['Macro']['hi']), 3), sig_Ma=bool(ci['Macro']['sig']),
                dmAP=round(float(ci['mAP']['delta']), 3), lo_mAP=round(float(ci['mAP']['lo']), 3), hi_mAP=round(float(ci['mAP']['hi']), 3), sig_mAP=bool(ci['mAP']['sig']),
                dTP=round(float(ci['TruePairs']['delta']), 2), sig_TP=bool(ci['TruePairs']['sig']),
            ))
            print(f'  [{k:25s}] {cname:36s}: dMi={ci["Micro"]["delta"]:+.3f}{"*" if ci["Micro"]["sig"] else " "} dMa={ci["Macro"]["delta"]:+.3f}{"*" if ci["Macro"]["sig"] else " "} dmAP={ci["mAP"]["delta"]:+.3f}{"*" if ci["mAP"]["sig"] else " "}', flush=True)

    write_csv(OUT / 'p1_1_2x2_table.csv', rows_2x2)
    write_csv(OUT / 'p1_1_2x2_paired.csv', rows_ci)
    print('  Saved P1-1 2x2 CSVs!', flush=True)


def main():
    t0 = time.time()
    run_p0_1_leak_and_id()
    run_p0_2_and_p0_3()
    run_p1_1_mean_plus_knn()
    print(f'\n=== ALL P0-1, P0-2, P0-3, P1-1 COMPLETED in {time.time()-t0:.1f}s ===', flush=True)


if __name__ == '__main__':
    main()
