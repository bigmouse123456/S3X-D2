"""Stage A (ZERO test reads):
- Stage 0: Complete asset_manifest.csv covering ALL local scripts, dynamic deps, ALL 9 C0 inputs,
           M1 weights & preds, B1/B4/B10 weights & preds, LDDU backbone checkpoints, norm stats & cache_tv.
- Stage 1 (Valid): Fit T0..T10 post-rerank thresholds on validation targeting B10+N2 @0.25 budgets
                   (per-sc FalsePairs, FP, TotalCount, AND per-cell 1-shared-threshold T9/T10) -> operating_point_validation.csv.
- Stage 3 (Valid): Fit symmetric post-rerank budget curve thresholds at ratios 0.80..1.20 of B10 valid FalsePairs & FP
                   for B1+N2, B4+N2, B10+N2 -> saved in valid_operating_configs.json.
- Seals versioned LOCK.json (v1_pretest) covering ALL scripts (including stageB & stageC), deps, configs & manifest assets.
"""
import csv
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

DIR = Path(__file__).resolve().parent
ROOT = DIR.parent
P1_DIR = ROOT / 'upstream_ranking_phase1'
P2_DIR = ROOT / 'm2_sharedraw_phase2'
P3_DIR = ROOT / 'm2_sharedraw_phase3'
AUD_DIR = ROOT / 'm2_phase3_statistical_audit'
BC_DIR = ROOT / 'b10_decoder_compatibility'
NC_DIR = ROOT / 'b10_native_calibration'
FA_DIR = ROOT / 'b10_n2_final_ablation'
TA_DIR = ROOT / 'b10_n2_transfer_audit'
S3X = ROOT / 's3x_all_matrix'
AUDIT = ROOT / 's3x_all_matrix_audit'
MMSA_ROOT = Path('/home/lyz/CARAT_experiments/mmsa_bert768_u2_20261203_run1')
MMSA_PROC = Path('/home/lyz/datasets/CMU-MOSEI/mmsa_bert/Processed')

sys.path.insert(0, str(S3X))
sys.path.insert(0, str(AUDIT))
sys.path.insert(0, str(P2_DIR))
sys.path.insert(0, str(P3_DIR))

import core as c
import stats as st
from stage1_train_valid_screen import ALL_CELLS, PROTO_FOR_CELL, load_p0_m1_m2_valid

_spec_bc = importlib.util.spec_from_file_location('bc_stageA_op', BC_DIR / 'stageA_valid_and_lock.py')
_bc_mod = importlib.util.module_from_spec(_spec_bc)
_spec_bc.loader.exec_module(_bc_mod)
load_c0_split = _bc_mod.load_c0_split
load_archived_m2_valid = _bc_mod.load_archived_m2_valid

_spec_nc = importlib.util.spec_from_file_location('nc_stageA_op', NC_DIR / 'stageA_valid_and_lock.py')
_nc_mod = importlib.util.module_from_spec(_spec_nc)
_spec_nc.loader.exec_module(_nc_mod)
apply_native_alpha = _nc_mod.apply_native_alpha
fit_postrerank_budget_threshold_2d = _nc_mod.fit_postrerank_budget_threshold_2d

SEEDS = (1, 2, 3)
BUDGET_RATIOS = (0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20)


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


def fit_total_count_threshold_2d(p_2d: np.ndarray, budget_count: int):
    """Exact threshold t on raw p_2d so total predicted label count sum(p_2d > t) <= budget_count (maximal <= budget)."""
    scores = p_2d.ravel().astype(np.float64)
    order = np.argsort(-scores, kind='stable')
    s_ord = scores[order]
    tie_ends = np.flatnonzero(np.r_[s_ord[:-1] != s_ord[1:], True])
    counts = tie_ends + 1  # number of entries >= s_ord[end]
    valid = np.flatnonzero(counts <= budget_count)
    if len(valid) == 0:
        return float(s_ord[0] + 1.0), 0
    best_gi = int(valid[-1])
    best_end = int(tie_ends[best_gi])
    if best_end + 1 < len(s_ord):
        t_opt = 0.5 * (float(s_ord[best_end]) + float(s_ord[best_end + 1]))
    else:
        t_opt = float(s_ord[best_end]) - 1e-6
    ach = int((p_2d > t_opt).sum())
    assert ach <= budget_count
    return t_opt, ach


def fit_shared1_falsepairs_threshold(p_4d: np.ndarray, adj_4d: np.ndarray, y_2d: np.ndarray, target_total_fpair: int):
    """Fit ONE single shared threshold t across all 3 seeds x 6 conditions (18 slices) so total post-rerank
    FalsePairs across all 18 slices <= target_total_fpair (maximal <= target). Exact tie-safe sweep!
    """
    S, C, N, L = p_4d.shape
    M = S * C * N
    p_flat = p_4d.reshape(M, L)
    adj_flat = adj_4d.reshape(M, L)
    y_flat = np.broadcast_to(y_2d[None, None, :, :], (S, C, N, L)).reshape(M, L)
    return fit_postrerank_budget_threshold_2d(p_flat, adj_flat, y_flat, target_total_fpair, 'FalsePairs')


def build_complete_asset_manifest():
    """Stage 0: Hash ALL scripts, ALL dynamic deps (including Stage B/C), ALL C0 inputs, M1/M2/Backbone ckpts."""
    manifest = []
    seen = set()

    def add(cat: str, path: Path, note: str = ''):
        key = str(path.resolve())
        if key in seen:
            return
        assert path.is_file(), f'Missing required asset: {path}'
        seen.add(key)
        try:
            rel = str(path.relative_to(ROOT))
        except ValueError:
            rel = str(path)
        manifest.append(dict(category=cat, path=rel, size_bytes=path.stat().st_size, sha256=sha256_file(path), notes=note))

    # 1. Local & ALL dynamically imported scripts (Stage A, B, C)
    for p in [
        DIR / 'PLAN.md',
        DIR / 'PROTOCOL.json',
        DIR / 'stageA_valid_and_lock.py',
        DIR / 'stageB_operating_point_test.py',
        DIR / 'stageC_real_inference_and_eff.py',
        S3X / 'core.py',
        S3X / 'run_m3ed.py',
        AUDIT / 'stats.py',
        ROOT / 'serial_m1_m2_phase2/data_loader.py',
        ROOT / 'context_backbone/run.py',
        P2_DIR / 'raw_data_audit.py',
        P2_DIR / 'm2_models.py',
        P2_DIR / 'stage1_train_valid_screen.py',
        P2_DIR / 'stage2_eval_locked_test.py',
        P3_DIR / 'phase3_losses.py',
        P3_DIR / 'partA_cardinality_moments.py',
        AUD_DIR / 'run_statistical_audit.py',
        BC_DIR / 'stageA_valid_and_lock.py',
        NC_DIR / 'stageA_valid_and_lock.py',
        FA_DIR / 'stageA_train_valid_lock.py',
        FA_DIR / 'stageB_locked_test.py',
        TA_DIR / 'stageA_valid_manifest_lock.py',
        TA_DIR / 'valid_configs.json',
        P3_DIR / 'calibration_configs.json',
        MMSA_ROOT / 'run_bert768.py',
        Path('/home/lyz/CARAT_experiments/lddu_u2_m1m3_3seed_20261203_run1/run_lddu_m1m3.py'),
    ]:
        add('source_or_config', p)

    # 2. Split metadata & raw caches
    for rel in ['mo_train.npz', 'mo_valid.npz', 'mo_test.npz', 'utt_train.npz', 'utt_valid.npz', 'utt_test.npz']:
        add('split_meta', ROOT / rel)
    for proto in ('MOSEI_U', 'MOSEI_A', 'M3ED'):
        add('norm_stats', P2_DIR / 'models' / f'{proto}_raw_norm.pt')
        for sp in ('train', 'valid'):
            add('raw_cache_tv', P2_DIR / 'cache_tv' / f'{proto}_{sp}.npz')

    # 3. Backbone checkpoints (Stage 5 real inference)
    add('backbone_ckpt', MMSA_ROOT / 'unaligned/checkpoints/lddu_u2_rm.pt', 'MOSEI_U LDDU-768')
    add('backbone_ckpt', MMSA_ROOT / 'aligned/checkpoints/lddu_u2_rm.pt', 'MOSEI_A LDDU-768')
    add('backbone_ckpt', ROOT / 'context_backbone_v2/m3_lddu/B0_native1.pt', 'M3ED LDDU')

    # 4. ALL 9 main C0 inputs + M1 weights & preds + P0 M2 preds
    for cell in ALL_CELLS:
        # C0 valid/test paths (matching load_c0_split)
        if cell == 'mosei768_aligned_tailor':
            c0_dir = ROOT / 'paper_final_9cell/mosei768_aligned_tailor'
            add('c0_pred', c0_dir / 'U2_valid.npz')
            add('c0_pred', c0_dir / 'U2_test.npz')
        elif cell.endswith('_tailor') and not cell.startswith('m3ed'):
            add('c0_pred', ROOT / 'tailor_dual/mo/U2_valid.npz')
            add('c0_pred', ROOT / 'tailor_dual/mo/U2_test.npz')
        elif cell == 'm3ed_tailor':
            add('c0_pred', ROOT / 'tailor_dual/utt/U2_valid.npz')
            add('c0_pred', ROOT / 'tailor_dual/utt/U2_test.npz')
        else:
            c0_p = AUDIT / 'nine' / f'{cell}_c0_valid.npz'
            if c0_p.is_file():
                add('c0_pred', c0_p)
                add('c0_pred', AUDIT / 'nine' / f'{cell}_c0_test.npz')

        ds = 'utt' if cell.startswith('m3ed') else 'mo'
        b_dir = S3X / cell
        tag = 'Clean_Causal'
        if cell == st.first:
            b_dir = AUDIT / 'nine/supplement/B_standard'
        if ds == 'utt':
            h_dir = ROOT / 'paper_final_9cell/m3ed_strict_m3'
        elif cell == 'mosei768_aligned_tailor':
            b_dir = ROOT / 'paper_final_9cell' / cell
            h_dir = b_dir / 'm3'
        elif cell == 'mosei768_unaligned_tailor':
            h_dir = ROOT / 'tailor_dual/mo'
            tag = 'Causal'
        else:
            h_dir = ROOT / 'final_clean' / cell[9:]
        for s in SEEDS:
            if (b_dir / f's{s}.pt').is_file():
                add('m1_weight', b_dir / f's{s}.pt')
            add('m1_pred', b_dir / f's{s}_valid.npz')
            add('m1_pred', b_dir / f's{s}_test.npz')
            add('p0_m2_pred', h_dir / f'{tag}{s}_valid.npz')
            add('p0_m2_pred', h_dir / f'{tag}{s}_test.npz')

    # 5. B1, B4, B10 M2 weights & valid/test preds
    for proto in ('MOSEI_U', 'MOSEI_A', 'M3ED'):
        for s in SEEDS:
            if proto == 'M3ED':
                add('m2_B1', P1_DIR / f'part2_m3ed_m2/P1_SharedRaw_s{s}.pt')
                add('m2_B1', P1_DIR / f'part2_m3ed_m2/P1_SharedRaw_s{s}_valid.npz')
                add('m2_B1', P1_DIR / f'part2_m3ed_m2/P1_SharedRaw_s{s}_test.npz')
            else:
                add('m2_B1', P2_DIR / 'models' / proto / f'B1_s{s}.pt')
                add('m2_B1', P2_DIR / 'models' / proto / f'B1_s{s}_valid.npz')
                add('m2_B1', P2_DIR / 'models' / proto / f'B1_s{s}_test.npz')
            add('m2_B4', P2_DIR / 'models' / proto / f'B4_s{s}.pt')
            add('m2_B4', P2_DIR / 'models' / proto / f'B4_s{s}_valid.npz')
            add('m2_B4', P2_DIR / 'models' / proto / f'B4_s{s}_test.npz')
            add('m2_B10', P3_DIR / 'models' / proto / f'B10_s{s}.pt')
            add('m2_B10', P3_DIR / 'models' / proto / f'B10_s{s}_valid.npz')
            add('m2_B10', P3_DIR / 'models' / proto / f'B10_s{s}_test.npz')

    write_csv(DIR / 'asset_manifest.csv', manifest)
    print(f'[Stage 0 Asset Audit] Verified & hashed {len(manifest)} assets -> asset_manifest.csv', flush=True)
    return manifest


def main():
    t_start = time.time()
    assert not (DIR / 'LOCK.json').exists(), 'LOCK.json already exists!'
    print('=== Stage A: Complete Asset Audit, B10-Target Validation Thresholds, Curves & LOCK ===', flush=True)

    manifest = build_complete_asset_manifest()

    ta_cfgs = json.loads((TA_DIR / 'valid_configs.json').read_text())['main']
    mo_va = np.load(ROOT / 'mo_valid.npz', allow_pickle=True)
    u_va = np.load(ROOT / 'utt_valid.npz', allow_pickle=True)
    y_va_by_proto = {'MOSEI_U': mo_va['y'].astype(int), 'MOSEI_A': mo_va['y'].astype(int), 'M3ED': u_va['y'].astype(int)}

    valid_op_cfgs = {}
    op_val_rows = []

    for cell in ALL_CELLS:
        proto = PROTO_FOR_CELL[cell]
        y_va = y_va_by_proto[proto]
        p0d = load_p0_m1_m2_valid(cell)
        p_base_va = p0d['p_base']
        prior = np.asarray(ta_cfgs[cell]['prior'], dtype=np.float64)

        fused = {}
        adj = {}
        alphas = {}
        for key in ('B1', 'B4', 'B10'):
            w_arr = np.array(ta_cfgs[cell]['arms'][key]['w'], dtype=np.float32)[:, None, None, None]
            a_val = float(ta_cfgs[cell]['arms'][key]['alpha_n2'])
            pf = (1.0 - w_arr) * p_base_va + w_arr * load_archived_m2_valid(proto, key, None)
            fused[key] = pf
            alphas[key] = a_val
            adj[key] = st.logit(pf) - a_val * prior

        # Target operating point T0: B10+N2 @0.25 on validation
        b_t0 = apply_native_alpha(fused['B10'], prior, alphas['B10'])
        b10_fp_sc = np.zeros((3, 6), dtype=np.int64)
        b10_fpr_sc = np.zeros((3, 6), dtype=np.int64)
        b10_cnt_sc = np.zeros((3, 6), dtype=np.int64)
        for si in range(3):
            for ci in range(6):
                b_sc = b_t0[si, ci]
                b10_fp_sc[si, ci] = int((b_sc & (y_va == 0)).sum())
                k_sc = b_sc.sum(axis=-1)
                tp_sc = (b_sc & (y_va == 1)).sum(axis=-1)
                b10_fpr_sc[si, ci] = int((k_sc * (k_sc - 1) // 2 - tp_sc * (tp_sc - 1) // 2).sum())
                b10_cnt_sc[si, ci] = int(b_sc.sum())

        cell_cfg = dict(
            prior=prior.tolist(),
            w={k: ta_cfgs[cell]['arms'][k]['w'] for k in ('B1', 'B4', 'B10')},
            alpha=alphas,
            b10_valid_targets=dict(
                fp_mean=float(b10_fp_sc.mean()),
                fpair_mean=float(b10_fpr_sc.mean()),
                count_mean=float(b10_cnt_sc.mean()),
                mean_pred_k=float(b_t0.sum(axis=-1).mean()),
            ),
            arms={},
            curves={'FalsePairs': {}, 'FP': {}},
        )

        # Native T0, T1, T2
        for aname, mkey in [('T0_B10_Native', 'B10'), ('T1_B1_Native', 'B1'), ('T2_B4_Native', 'B4')]:
            th = np.full((3, 6), 0.25, dtype=np.float64)
            cell_cfg['arms'][aname] = dict(model=mkey, extra_cal_params=0, thresholds=th.tolist())
            b_u = apply_native_alpha(fused[mkey], prior, alphas[mkey])
            k_u = b_u.sum(axis=-1)
            tp_u = (b_u & (y_va == 1)).sum(axis=-1)
            fp_u = float((b_u & (y_va == 0)).sum() / 18.0)
            fpr_u = float((k_u * (k_u - 1) // 2 - tp_u * (tp_u - 1) // 2).sum() / 18.0)
            op_val_rows.append(dict(
                cell=cell, proto=proto, arm=aname, model=mkey, target_type='Native_0.25', extra_cal_params=0,
                valid_target_mean=round(float(b10_fpr_sc.mean()), 3), valid_achieved_mean=round(fpr_u, 3),
                valid_dev_mean=round(fpr_u - float(b10_fpr_sc.mean()), 3), discrete_unreachable_sc=0,
                mean_threshold=0.25, valid_FP=round(fp_u, 3), valid_FalsePairs=round(fpr_u, 3),
                valid_MeanPredK=round(float(k_u.mean()), 5),
            ))

        # Per-(seed, cond) budget matching: T3..T8 (18 thresholds per cell)
        for aname, mkey, btype, tgt_mat in [
            ('T3_B1_MatchFPair', 'B1', 'FalsePairs', b10_fpr_sc),
            ('T4_B4_MatchFPair', 'B4', 'FalsePairs', b10_fpr_sc),
            ('T5_B1_MatchFP',    'B1', 'FP',         b10_fp_sc),
            ('T6_B4_MatchFP',    'B4', 'FP',         b10_fp_sc),
            ('T7_B1_MatchCount', 'B1', 'Count',      b10_cnt_sc),
            ('T8_B4_MatchCount', 'B4', 'Count',      b10_cnt_sc),
        ]:
            th = np.zeros((3, 6), dtype=np.float64)
            achs = []
            unreach = 0
            for si in range(3):
                for ci in range(6):
                    tgt = int(tgt_mat[si, ci])
                    if btype == 'Count':
                        t_opt, ach = fit_total_count_threshold_2d(fused[mkey][si, ci], tgt)
                    else:
                        t_opt, ach = fit_postrerank_budget_threshold_2d(fused[mkey][si, ci], adj[mkey][si, ci], y_va, tgt, btype)
                    assert ach <= tgt
                    if ach < tgt:
                        unreach += 1
                    th[si, ci] = t_opt
                    achs.append(ach)
            cell_cfg['arms'][aname] = dict(
                model=mkey, extra_cal_params=18, thresholds=th.tolist(),
                valid_target_mean=float(tgt_mat.mean()), valid_achieved_mean=float(np.mean(achs)),
                valid_dev_mean=float(np.mean(achs) - tgt_mat.mean()), discrete_unreachable_sc=unreach,
            )
            op_val_rows.append(dict(
                cell=cell, proto=proto, arm=aname, model=mkey, target_type=btype, extra_cal_params=18,
                valid_target_mean=round(float(tgt_mat.mean()), 3), valid_achieved_mean=round(float(np.mean(achs)), 3),
                valid_dev_mean=round(float(np.mean(achs) - tgt_mat.mean()), 3), discrete_unreachable_sc=unreach,
                mean_threshold=round(float(th.mean()), 5), valid_FP='NA', valid_FalsePairs='NA', valid_MeanPredK='NA',
            ))

        # Shared-1-threshold per cell matching B10 mean FalsePairs: T9, T10 (1 threshold per cell!)
        tot_fpr_tgt = int(b10_fpr_sc.sum())
        for aname, mkey in [('T9_B1_Shared1_FPair', 'B1'), ('T10_B4_Shared1_FPair', 'B4')]:
            t_sh, ach_tot = fit_shared1_falsepairs_threshold(fused[mkey], adj[mkey], y_va, tot_fpr_tgt)
            assert ach_tot <= tot_fpr_tgt
            th = np.full((3, 6), t_sh, dtype=np.float64)
            cell_cfg['arms'][aname] = dict(
                model=mkey, extra_cal_params=1, thresholds=th.tolist(),
                valid_target_mean=float(tot_fpr_tgt / 18.0), valid_achieved_mean=float(ach_tot / 18.0),
                valid_dev_mean=float((ach_tot - tot_fpr_tgt) / 18.0), discrete_unreachable_sc=int(ach_tot < tot_fpr_tgt),
            )
            op_val_rows.append(dict(
                cell=cell, proto=proto, arm=aname, model=mkey, target_type='Shared1_FalsePairs', extra_cal_params=1,
                valid_target_mean=round(float(tot_fpr_tgt / 18.0), 3), valid_achieved_mean=round(float(ach_tot / 18.0), 3),
                valid_dev_mean=round(float((ach_tot - tot_fpr_tgt) / 18.0), 3), discrete_unreachable_sc=int(ach_tot < tot_fpr_tgt),
                mean_threshold=round(t_sh, 5), valid_FP='NA', valid_FalsePairs=round(float(ach_tot / 18.0), 3), valid_MeanPredK='NA',
            ))

        # Stage 3: Symmetric Budget Curves (ratios 0.80..1.20 of B10 valid FalsePairs & FP)
        for ctype, tgt_mat in [('FalsePairs', b10_fpr_sc), ('FP', b10_fp_sc)]:
            for mkey in ('B1', 'B4', 'B10'):
                cell_cfg['curves'][ctype][mkey] = {}
                for ratio in BUDGET_RATIOS:
                    rkey = f'{ratio:.2f}'
                    th = np.zeros((3, 6), dtype=np.float64)
                    tgts, achs = [], []
                    for si in range(3):
                        for ci in range(6):
                            tgt = int(round(float(tgt_mat[si, ci]) * ratio))
                            t_opt, ach = fit_postrerank_budget_threshold_2d(fused[mkey][si, ci], adj[mkey][si, ci], y_va, tgt, ctype)
                            assert ach <= tgt
                            th[si, ci] = t_opt
                            tgts.append(tgt); achs.append(ach)
                    cell_cfg['curves'][ctype][mkey][rkey] = dict(
                        thresholds=th.tolist(),
                        valid_target_mean=float(np.mean(tgts)),
                        valid_achieved_mean=float(np.mean(achs)),
                    )

        valid_op_cfgs[cell] = cell_cfg
        print(f"  [Valid {cell:24s}] B10_FPair={b10_fpr_sc.mean():6.1f} | T3_th={np.mean(cell_cfg['arms']['T3_B1_MatchFPair']['thresholds']):.4f} "
              f"T9_sh={cell_cfg['arms']['T9_B1_Shared1_FPair']['thresholds'][0][0]:.4f} "
              f"T10_sh={cell_cfg['arms']['T10_B4_Shared1_FPair']['thresholds'][0][0]:.4f}", flush=True)

    write_csv(DIR / 'operating_point_validation.csv', op_val_rows)
    (DIR / 'valid_operating_configs.json').write_text(json.dumps(valid_op_cfgs, indent=2))

    # Seal versioned LOCK.json (v1_pretest)
    lock_files = {}
    for row in manifest:
        p = Path(row['path']) if row['path'].startswith('/') else (ROOT / row['path'])
        lock_files[f"asset::{row['path']}"] = row['sha256']
    for fn in ('asset_manifest.csv', 'operating_point_validation.csv', 'valid_operating_configs.json'):
        lock_files[fn] = sha256_file(DIR / fn)

    lock_obj = dict(
        version='v1_pretest',
        created_at=time.strftime('%Y-%m-%d %H:%M:%S'),
        n_files=len(lock_files),
        files=lock_files,
        history=[],
    )
    (DIR / 'LOCK.json').write_text(json.dumps(lock_obj, indent=2))
    print(f'\n[LOCKED] Sealed LOCK.json v1_pretest ({len(lock_files)} files, SHA256={sha256_file(DIR / "LOCK.json")[:16]}...) in {time.time() - t_start:.1f}s!', flush=True)


if __name__ == '__main__':
    main()
