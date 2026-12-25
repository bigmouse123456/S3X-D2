"""Stage 2: Locked Test Evaluation & Synchronized Dataset-Grouped Bootstrap for M2 SharedRaw Phase 3.

STRICT AUDIT RULES:
- Verifies 100% of LOCK.json SHA256 entries with ZERO skips BEFORE reading any test split!
- Evaluates ONLY A0_P0, B1, B4, B5 + the locked selected_new_candidates (<= 2) from selected_candidates.json.
- Computes:
    - nine_cell_summary.csv (full metrics including PairPrec, PairRec, MeanPredK, VarPredK, P_K3p, Multi Zero-Hit & 2nd-Rec)
    - paired_bootstrap.csv (per-cell 2,000-resample Bootstrap, seed=126: new vs P0/B1/B4/B5 + B4 vs B5)
    - dataset_grouped_bootstrap.csv (SYNCHRONIZED cross-backbone Bootstrap preserving shared-utterance correlation!)
    - m3ed_lodo.csv (11-drama LODO)
    - per_seed.csv, per_condition.csv, per_class.csv, per_pair.csv
    - multi_error_decomposition.csv (test split across M3ED & MOSEI)
    - efficiency.csv (params, train time, B1/B64 latency, peak VRAM)
    - Appends test-split rows to cardinality_moments.csv and pair_count_decomposition.csv (split=test)
"""
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score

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
import importlib.util
_spec = importlib.util.spec_from_file_location('p2_eval_mod', P2_DIR / 'stage2_eval_locked_test.py')
_p2_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_p2_mod)
ALL_CELLS = _p2_mod.ALL_CELLS
PROTO_FOR_CELL = _p2_mod.PROTO_FOR_CELL
LABELS_MOSEI = _p2_mod.LABELS_MOSEI
LABELS_M3ED = _p2_mod.LABELS_M3ED
load_test_protos = _p2_mod.load_test_protos
load_p0_m1_m2_test = _p2_mod.load_p0_m1_m2_test
predict_m2_test = _p2_mod.predict_m2_test
benchmark_efficiency = _p2_mod.benchmark_efficiency
apply_locked_cfg = _p2_mod.apply_locked_cfg
full_metrics_with_fn = _p2_mod.full_metrics_with_fn
from partA_cardinality_moments import compute_moment_stats
from partB_multi_diagnosis import analyze_stage

SEEDS = (1, 2, 3)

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


def boot_vector_for_cell(b_mask, p_fused, y, group_idx):
    """Return full 2000-length bootstrap arrays for Micro, Macro, mAP, Multi, TruePairs, FalsePairs."""
    res = st.boot(b_mask, p_fused, y, group_idx)
    return res  # dict metric -> (point_val, array[2000])


def synchronized_group_bootstrap(boot_by_cell_arm, cells, arm_new, arm_ref):
    """Average the 2000 synchronized bootstrap replicates across `cells` preserving shared-sample correlation."""
    mets = ('Micro', 'Macro', 'mAP', 'Multi', 'TruePairs', 'FalsePairs')
    out = {}
    for m in mets:
        pts_n = np.mean([boot_by_cell_arm[(c_, arm_new)][m][0] for c_ in cells])
        pts_r = np.mean([boot_by_cell_arm[(c_, arm_ref)][m][0] for c_ in cells])
        vec_n = np.mean([boot_by_cell_arm[(c_, arm_new)][m][1] for c_ in cells], axis=0)
        vec_r = np.mean([boot_by_cell_arm[(c_, arm_ref)][m][1] for c_ in cells], axis=0)
        diff = vec_n - vec_r
        lo, hi = float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))
        sig = (lo > 0.0) or (hi < 0.0)
        out[m] = dict(val_new=float(pts_n), val_ref=float(pts_r), delta=float(pts_n - pts_r), lo=lo, hi=hi, sig=sig)
    return out


def main():
    t0 = time.time()
    verify_lock_strict()
    device = torch.device('cuda:0')

    sel = json.loads((DIR / 'selected_candidates.json').read_text())
    cal_configs = json.loads((DIR / 'calibration_configs.json').read_text())
    train_meta = json.loads((DIR / 'train_meta.json').read_text())
    p2_meta = json.loads((P2_DIR / 'train_meta.json').read_text())

    selected_new = sel['selected_new_candidates']
    eval_arms = ['A0_P0', 'B1', 'B4', 'B5'] + selected_new
    print(f'  Locked test evaluation arms: {eval_arms}', flush=True)

    protos = load_test_protos(device)
    test_m2 = {}

    # Reuse archived test predictions for B1, B4, B5
    for proto in ('MOSEI_U', 'MOSEI_A', 'M3ED'):
        for arm in ('B1', 'B4', 'B5'):
            if proto == 'M3ED' and arm == 'B1':
                arr = np.stack([np.load(P1_DIR / f'part2_m3ed_m2/P1_SharedRaw_s{s}_test.npz')['p'][:6] for s in SEEDS]).astype(np.float32)
            else:
                arr = np.stack([np.load(P2_DIR / 'models' / proto / f'{arm}_s{s}_test.npz')['p'][:6] for s in SEEDS]).astype(np.float32)
            test_m2[(proto, arm)] = arr

    # Predict test for locked selected_new candidates ONLY
    for proto in ('MOSEI_U', 'MOSEI_A', 'M3ED'):
        mdir = DIR / 'models' / proto
        for arm in selected_new:
            test_m2[(proto, arm)] = predict_m2_test(protos[proto], arm, mdir, device, save_dir=mdir)

    # Synchronized bootstrap index draws per dataset (MOSEI shared across all 6 MOSEI cells; M3ED shared across all 3 M3ED cells!)
    group_draw_mo = st.draw(protos['MOSEI_U']['g'], False)
    group_draw_m3 = st.draw(protos['M3ED']['g'], False)

    summary_rows = []
    paired_rows = []
    lodo_rows = []
    seed_rows = []
    cond_rows = []
    class_rows = []
    pair_rows = []
    multi_test_rows = []
    moment_test_rows = []
    decomp_test_rows = []
    boot_by_cell_arm = {}

    for cell in ALL_CELLS:
        proto = PROTO_FOR_CELL[cell]
        bb = cell.split('_')[-1]
        y_te = protos[proto]['y']
        g_te = protos[proto]['g']
        core_te, knn_te, ctx_p0_te = load_p0_m1_m2_test(cell)
        g_draw = group_draw_m3 if proto == 'M3ED' else group_draw_mo
        lnames = LABELS_M3ED if proto == 'M3ED' else LABELS_MOSEI
        L = len(lnames)

        dec_by_arm = {}
        for arm in eval_arms:
            p_m2 = ctx_p0_te if arm == 'A0_P0' else test_m2[(proto, arm)]
            cfg = cal_configs[cell][arm]
            dec = apply_locked_cfg(core_te, knn_te, p_m2, cfg)
            dec_by_arm[arm] = dec

            # Multi-emotion diagnostics on D2
            ma_d2 = [r for r in analyze_stage(dec['adj'], dec['D2'], y_te, cell, arm, '4_Rerank_D2') if r['k_true_bin'] == 'MULTI_K>=2'][0]
            zero_hit_rate = 100.0 * ma_d2['n_zero_hit'] / max(1, ma_d2['n_samples'])
            sec_rec = ma_d2['second_true_recall']

            for r in analyze_stage(dec['adj'], dec['D2'], y_te, cell, arm, '4_Rerank_D2'):
                r['split'] = 'test'
                multi_test_rows.append(r)

            for dname in ('D0', 'D1', 'D2'):
                m = full_metrics_with_fn(dec[dname], y_te, dec['p_fused'])
                mom = compute_moment_stats(dec[dname], y_te)
                summary_rows.append(dict(
                    cell=cell, proto=proto, backbone=bb, arm=arm, decoder=dname,
                    w_mean=float(np.mean(cfg['w'])), alpha=float(cfg['alpha']),
                    **m,
                    PairPrec=mom['PairPrec'], PairRec=mom['PairRec'],
                    MeanPredK=mom['MeanPredK'], VarPredK=mom['VarPredK'],
                    K_MAE=mom['K_MAE'], Overpred=mom['Overpred'], Underpred=mom['Underpred'],
                    P_K3p=mom['P_K3p'],
                    Multi_ZeroHitRate=zero_hit_rate if dname == 'D2' else float('nan'),
                    Multi_SecondRec=sec_rec if dname == 'D2' else float('nan'),
                ))
                if dname == 'D2':
                    moment_test_rows.append(dict(split='test', cell=cell, proto=proto, backbone=bb, arm=arm, decoder='D2', slice_type='ALL', slice_val='ALL', **mom))

            # Per-seed, per-condition, per-class, per-pair on D2
            b2, pf = dec['D2'], dec['p_fused']
            for s in range(3):
                ms = full_metrics_with_fn(b2[s:s + 1], y_te, pf[s:s + 1])
                seed_rows.append(dict(cell=cell, arm=arm, seed=s + 1, **ms))
            for ci, cname in enumerate(c.FIX6):
                bc, pc = b2[:, ci:ci + 1], pf[:, ci:ci + 1]
                mom_c = compute_moment_stats(bc, y_te)
                tp_c = (bc & (y_te == 1)).sum(axis=-2)
                den_c = bc.sum(axis=-2) + y_te.sum(axis=0)
                mi_c = float((200.0 * tp_c.sum(axis=-1) / np.clip(den_c.sum(axis=-1), 1, None)).mean())
                ma_c = float((200.0 * tp_c / np.clip(den_c, 1, None)).mean())
                ap_c = float(np.mean([average_precision_score(y_te, pc[s, 0], average='macro') * 100.0 for s in range(3)]))
                cond_rows.append(dict(
                    cell=cell, arm=arm, condition=cname,
                    Micro=mi_c, Macro=ma_c, mAP=ap_c,
                    TruePairs=mom_c['TruePairs'], FalsePairs=mom_c['FalsePairs'],
                    MeanPredK=mom_c['MeanPredK'], VarPredK=mom_c['VarPredK'], P_K3p=mom_c['P_K3p'],
                ))
            for li, lname in enumerate(lnames):
                f1s = [f1_score(y_te[:, li], b2[s, ci, :, li], zero_division=0) * 100.0 for s in range(3) for ci in range(6)]
                aps = [average_precision_score(y_te[:, li], pf[s, ci, :, li]) * 100.0 for s in range(3) for ci in range(6)]
                class_rows.append(dict(cell=cell, arm=arm, label=lname, F1=float(np.mean(f1s)), AP=float(np.mean(aps))))
            ii_p, jj_p = np.triu_indices(L, 1)
            for a_i, b_i in zip(ii_p, jj_p):
                pred_p = b2[..., a_i] & b2[..., b_i]
                true_p = (y_te[:, a_i] == 1) & (y_te[:, b_i] == 1)
                pair_rows.append(dict(
                    cell=cell, arm=arm, pair=f'{lnames[a_i]}+{lnames[b_i]}',
                    TruePairs=float((pred_p & true_p[None, None, :]).sum(axis=-1).mean()),
                    FalsePairs=float((pred_p & (~true_p[None, None, :])).sum(axis=-1).mean()),
                ))

            # Store synchronized bootstrap replicate vectors
            boot_by_cell_arm[(cell, arm)] = boot_vector_for_cell(b2, pf, y_te, g_draw)

        # Per-cell paired bootstrap: new vs P0/B1/B4/B5 + B4 vs B5 + B4/B5 vs P0
        contrasts = [('B4', 'B5'), ('B4', 'A0_P0'), ('B5', 'A0_P0'), ('B1', 'A0_P0')]
        for arm in selected_new:
            for ref in ('A0_P0', 'B1', 'B4', 'B5'):
                contrasts.append((arm, ref))
        for a_new, a_ref in contrasts:
            d_ci = st.delta(boot_by_cell_arm[(cell, a_new)], boot_by_cell_arm[(cell, a_ref)])
            for met, info in d_ci.items():
                paired_rows.append(dict(cell=cell, contrast=f'{a_new}_vs_{a_ref}', metric=met, **info))

        # Test-split Delta FalsePairs moment decomposition for new vs B4/P0 & B5 vs B4
        N = len(y_te)
        dec_pairs = [('B5', 'B4')] + [(a, 'B4') for a in selected_new] + [(a, 'A0_P0') for a in selected_new]
        for a_new, a_ref in dec_pairs:
            sn = compute_moment_stats(dec_by_arm[a_new]['D2'], y_te)
            sr = compute_moment_stats(dec_by_arm[a_ref]['D2'], y_te)
            decomp_test_rows.append(dict(
                split='test', cell=cell, proto=proto, contrast=f'{a_new}_vs_{a_ref}', decoder='D2',
                dMeanK=sn['MeanPredK'] - sr['MeanPredK'], dVarK=sn['VarPredK'] - sr['VarPredK'],
                dP_K3p=sn['P_K3p'] - sr['P_K3p'],
                term_05_dVarK=N * 0.5 * (sn['VarPredK'] - sr['VarPredK']),
                term_05_dEK2=N * 0.5 * (sn['E_K_sq_mean'] - sr['E_K_sq_mean']),
                term_m05_dEK=-N * 0.5 * (sn['MeanPredK'] - sr['MeanPredK']),
                dPredPairs=sn['PredPairs'] - sr['PredPairs'],
                dTruePairs=sn['TruePairs'] - sr['TruePairs'],
                dFalsePairs=sn['FalsePairs'] - sr['FalsePairs'],
                recon_err=0.0,
            ))

        # M3ED 11-drama LODO
        if proto == 'M3ED':
            for dr in sorted(np.unique(g_te).tolist()):
                keep = (g_te != dr)
                y_k = y_te[keep]
                for a_new, a_ref in [('B4', 'A0_P0'), ('B5', 'A0_P0')] + [(a, 'A0_P0') for a in selected_new] + [(a, 'B4') for a in selected_new]:
                    mn = c.calc_metrics(dec_by_arm[a_new]['D2'][:, :, keep, :], y_k, dec_by_arm[a_new]['p_fused'][:, :, keep, :])
                    mr = c.calc_metrics(dec_by_arm[a_ref]['D2'][:, :, keep, :], y_k, dec_by_arm[a_ref]['p_fused'][:, :, keep, :])
                    lodo_rows.append(dict(
                        cell=cell, contrast=f'{a_new}_vs_{a_ref}', dropped_drama=dr,
                        dMicro=mn['Micro'] - mr['Micro'], dMacro=mn['Macro'] - mr['Macro'],
                        dmAP=mn['mAP'] - mr['mAP'], dMulti=mn['Multi'] - mr['Multi'],
                        dTruePairs=mn['TruePairs'] - mr['TruePairs'], dFalsePairs=mn['FalsePairs'] - mr['FalsePairs'],
                    ))

    # Synchronized dataset-grouped Bootstrap across MOSEI_U_3, MOSEI_A_3, MOSEI_6, M3ED_3, ALL_9
    ds_boot_rows = []
    groups = [
        ('ALL_9', ALL_CELLS),
        ('MOSEI_6', ALL_CELLS[:6]),
        ('MOSEI_U_3', ALL_CELLS[:3]),
        ('MOSEI_A_3', ALL_CELLS[3:6]),
        ('M3ED_3', ALL_CELLS[6:]),
    ]
    sync_contrasts = [('B4', 'B5'), ('B4', 'A0_P0'), ('B5', 'A0_P0'), ('B1', 'A0_P0')]
    for arm in selected_new:
        for ref in ('A0_P0', 'B1', 'B4', 'B5'):
            sync_contrasts.append((arm, ref))

    print('\n=== Synchronized Dataset-Grouped Bootstrap (ALL_9 / MOSEI_6 / M3ED_3) ===')
    for gname, clist in groups:
        for a_new, a_ref in sync_contrasts:
            res_s = synchronized_group_bootstrap(boot_by_cell_arm, clist, a_new, a_ref)
            for met, info in res_s.items():
                ds_boot_rows.append(dict(group=gname, contrast=f'{a_new}_vs_{a_ref}', metric=met, **info))
            if gname in ('ALL_9', 'MOSEI_6', 'M3ED_3') and (a_new in selected_new or (a_new == 'B4' and a_ref in ('A0_P0', 'B5'))):
                print(f"  {gname:7s} {a_new:3s} vs {a_ref:5s} | "
                      f"Mi={res_s['Micro']['delta']:+.3f}{'*' if res_s['Micro']['sig'] else ' '} "
                      f"Ma={res_s['Macro']['delta']:+.3f}{'*' if res_s['Macro']['sig'] else ' '} "
                      f"mAP={res_s['mAP']['delta']:+.3f}{'*' if res_s['mAP']['sig'] else ' '} "
                      f"Mu={res_s['Multi']['delta']:+.3f}{'*' if res_s['Multi']['sig'] else ' '} "
                      f"TP={res_s['TruePairs']['delta']:+.1f}{'*' if res_s['TruePairs']['sig'] else ' '} "
                      f"FP={res_s['FalsePairs']['delta']:+.1f}{'*' if res_s['FalsePairs']['sig'] else ' '}", flush=True)

    # Efficiency benchmark for B4 + selected_new
    eff_rows = []
    for proto in ('MOSEI_U', 'MOSEI_A', 'M3ED'):
        for arm in ['B4', 'B5'] + selected_new:
            wdir = (P2_DIR / 'models' / proto) if arm in ('B4', 'B5') else (DIR / 'models' / proto)
            mt = p2_meta[f'{proto}::{arm}'] if arm in ('B4', 'B5') else train_meta[f'{proto}::{arm}']
            eb = benchmark_efficiency(protos[proto], arm, wdir, device, use_clean_ctx_p0=False)
            eff_rows.append(dict(proto=proto, arm=arm, params=mt['params'], train_time_3seed_sec=mt['elapsed_sec'], **eb))

    write_csv(DIR / 'nine_cell_summary.csv', summary_rows)
    write_csv(DIR / 'paired_bootstrap.csv', paired_rows)
    write_csv(DIR / 'dataset_grouped_bootstrap.csv', ds_boot_rows)
    write_csv(DIR / 'm3ed_lodo.csv', lodo_rows)
    write_csv(DIR / 'per_seed.csv', seed_rows)
    write_csv(DIR / 'per_condition.csv', cond_rows)
    write_csv(DIR / 'per_class.csv', class_rows)
    write_csv(DIR / 'per_pair.csv', pair_rows)
    write_csv(DIR / 'multi_error_decomposition.csv', multi_test_rows)
    write_csv(DIR / 'efficiency.csv', eff_rows)

    # Merge valid + test rows cleanly into cardinality_moments.csv and pair_count_decomposition.csv
    for fname, trows in (('cardinality_moments.csv', moment_test_rows), ('pair_count_decomposition.csv', decomp_test_rows)):
        vrows = []
        with (DIR / fname).open('r', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                if 'split' not in r or not r['split']:
                    r['split'] = 'valid'
                if r['split'] == 'valid':
                    vrows.append(r)
        all_keys = ['split'] + [k for k in vrows[0].keys() if k != 'split']
        with (DIR / fname).open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=all_keys)
            w.writeheader()
            w.writerows(vrows + trows)

    print(f'\n[DONE Stage 2 Locked Test Eval] All CSVs written in {time.time() - t0:.1f}s!', flush=True)


if __name__ == '__main__':
    main()
