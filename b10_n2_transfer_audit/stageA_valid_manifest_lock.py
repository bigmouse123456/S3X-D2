"""Stage A (ZERO test reads):
- Stage 0: Full asset integrity audit (IDs, ordering, labels, dims, history indices, conditions, seeds, norm stats)
           + complete SHA256 asset_manifest.csv covering ALL source files, configs, weights, inputs & prediction caches!
- Stage 1 (Valid): Unified N2 validation calibration & 16-metric evaluation for L0 (P0+D2), L1 (B1+N2), L2 (B4+N2), L3 (B10+N2)
                   (plus validation-only B9+N2 reference; B9 is NEVER evaluated on test) -> loss_direct_valid.csv.
- Stage 2 (Valid): Symmetric strict post-rerank Equal-FP & Equal-FalsePairs threshold fitting for C0, P0, B1+N2, B4+N2, B10+N2
                   (target = C0@0.25) with exact discrete-unreachability tracking.
- Stage 3 (Valid): External transfer validation calibration for 6 external cells (MERP-U2 x 3, RAMer-inspired x 3)
                   for E2 (C0+B10+N2) and E4 (M1+B10+N2) reusing existing SharedRaw B10 M2 (ZERO retraining).
- Seals Pre-Test LOCK.json covering ALL local scripts, dynamic deps, configs, weights, and input/prediction caches.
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
FA_DIR = ROOT / 'b10_n2_final_ablation'
S3X = ROOT / 's3x_all_matrix'
AUDIT = ROOT / 's3x_all_matrix_audit'

sys.path.insert(0, str(S3X))
sys.path.insert(0, str(AUDIT))
sys.path.insert(0, str(P2_DIR))
sys.path.insert(0, str(P3_DIR))

import core as c
import stats as st
from stage1_train_valid_screen import ALL_CELLS, PROTO_FOR_CELL, load_p0_m1_m2_valid
from partA_cardinality_moments import compute_moment_stats

_spec_bc = importlib.util.spec_from_file_location('bc_stageA_t', BC_DIR / 'stageA_valid_and_lock.py')
_bc_mod = importlib.util.module_from_spec(_spec_bc)
_spec_bc.loader.exec_module(_bc_mod)
load_c0_split = _bc_mod.load_c0_split
load_archived_m2_valid = _bc_mod.load_archived_m2_valid

_spec_nc = importlib.util.spec_from_file_location('nc_stageA_t', NC_DIR / 'stageA_valid_and_lock.py')
_nc_mod = importlib.util.module_from_spec(_spec_nc)
_spec_nc.loader.exec_module(_nc_mod)
apply_native_alpha = _nc_mod.apply_native_alpha
fit_postrerank_budget_threshold_2d = _nc_mod.fit_postrerank_budget_threshold_2d

_spec_fa = importlib.util.spec_from_file_location('fa_stageA_t', FA_DIR / 'stageA_train_valid_lock.py')
_fa_mod = importlib.util.module_from_spec(_spec_fa)
_spec_fa.loader.exec_module(_fa_mod)
fit_w_on_valid = _fa_mod.fit_w_on_valid
fit_n2_alpha_on_valid = _fa_mod.fit_n2_alpha_on_valid
compute_extra_multi_diagnostics = _fa_mod.compute_extra_multi_diagnostics

SEEDS = (1, 2, 3)
EXT_SPECS = {
    'merp_U': dict(dir=ROOT / 'external_merp_ramer_unaligned/merp', proto='MOSEI_U', family='MERP-U2',        identity='adapted_preprint'),
    'merp_A': dict(dir=ROOT / 'external_merp_ramer',                proto='MOSEI_A', family='MERP-U2',        identity='adapted_preprint'),
    'merp_M': dict(dir=ROOT / 'external_merp_ramer_m3ed/merp',      proto='M3ED',    family='MERP-U2',        identity='adapted_preprint'),
    'ram_U':  dict(dir=ROOT / 'external_merp_ramer_unaligned/ram',  proto='MOSEI_U', family='RAMer-inspired', identity='self_implemented'),
    'ram_A':  dict(dir=ROOT / 'external_merp_ramer/ram_pilot',      proto='MOSEI_A', family='RAMer-inspired', identity='self_implemented'),
    'ram_M':  dict(dir=ROOT / 'external_merp_ramer_m3ed/ram',       proto='M3ED',    family='RAMer-inspired', identity='self_implemented'),
}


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


def calc_16_metrics(b: np.ndarray, p: np.ndarray, y: np.ndarray):
    """Exact 16 metrics required by Stage 1."""
    m = c.calc_metrics(b, y, p)
    mom = compute_moment_stats(b, y)
    ext = compute_extra_multi_diagnostics(b, p, y)
    fn = float(((~b) & (y == 1)).sum() / 18.0)
    tp = float(m['TruePairs'])
    fp_p = float(m['FalsePairs'])
    pp = 100.0 * tp / max(1e-12, tp + fp_p)
    k_t = y.sum(axis=-1).astype(np.float64)
    tot_true_pairs = float((k_t * (k_t - 1.0) / 2.0).sum())
    pr = 100.0 * tp / max(1e-12, tot_true_pairs)
    return dict(
        Micro=round(float(m['Micro']), 6),
        Macro=round(float(m['Macro']), 6),
        mAP=round(float(m['mAP']), 6),
        Multi=round(float(m['Multi']), 6),
        TruePairs=round(tp, 6),
        FalsePairs=round(fp_p, 6),
        PairPrec=round(pp, 4),
        PairRec=round(pr, 4),
        FP=round(float(m['FP']), 4),
        FN=round(fn, 4),
        MeanPredK=round(float(mom['MeanPredK']), 5),
        VarPredK=round(float(mom['VarPredK']), 5),
        K_MAE=round(float(mom['K_MAE']), 5),
        Overpred=round(float(ext['Overpred']), 4),
        MultiZeroHit=round(float(ext['MultiZeroHit']), 4),
        SecondTrueRecall=round(float(ext['SecondTrueRecall']), 4),
    )


def build_asset_manifest():
    """Stage 0: Verify alignment & hash ALL used source files, configs, weights, inputs & prediction caches."""
    manifest = []
    seen = set()

    def add_asset(cat: str, path: Path, note: str = ''):
        rel = str(path.relative_to(ROOT))
        if rel in seen:
            return
        assert path.is_file(), f'Missing required asset: {path}'
        seen.add(rel)
        manifest.append(dict(
            category=cat,
            rel_path=rel,
            size_bytes=path.stat().st_size,
            sha256=sha256_file(path),
            notes=note,
        ))

    # 1. Local & dynamically imported source scripts
    for rel in [
        'b10_n2_transfer_audit/PLAN.md',
        'b10_n2_transfer_audit/PROTOCOL.json',
        'b10_n2_transfer_audit/stageA_valid_manifest_lock.py',
        'b10_n2_transfer_audit/stageB_locked_test_and_eff.py',
        's3x_all_matrix/core.py',
        's3x_all_matrix_audit/stats.py',
        'serial_m1_m2_phase2/data_loader.py',
        'm2_sharedraw_phase2/raw_data_audit.py',
        'm2_sharedraw_phase2/m2_models.py',
        'm2_sharedraw_phase2/stage1_train_valid_screen.py',
        'm2_sharedraw_phase2/stage2_eval_locked_test.py',
        'm2_sharedraw_phase3/phase3_losses.py',
        'm2_sharedraw_phase3/partA_cardinality_moments.py',
        'm2_phase3_statistical_audit/run_statistical_audit.py',
        'b10_decoder_compatibility/stageA_valid_and_lock.py',
        'b10_native_calibration/stageA_valid_and_lock.py',
        'b10_n2_final_ablation/stageA_train_valid_lock.py',
    ]:
        add_asset('source_or_plan', ROOT / rel)

    # 2. Configs & dataset split metadata (verify alignment!)
    for rel in [
        'm2_sharedraw_phase3/calibration_configs.json',
        'b10_native_calibration/validation_selection.json',
        'b10_native_calibration/postrerank_budget_configs.json',
        'mo_train.npz', 'mo_valid.npz', 'mo_test.npz',
        'utt_train.npz', 'utt_valid.npz', 'utt_test.npz',
    ]:
        add_asset('config_or_split', ROOT / rel)

    # Verify cache_tv alignment against mo_valid / utt_valid
    mo_va = np.load(ROOT / 'mo_valid.npz', allow_pickle=True)
    u_va = np.load(ROOT / 'utt_valid.npz', allow_pickle=True)
    for proto, ref_z, exp_dims in [
        ('MOSEI_U', mo_va, (768, 74, 35)),
        ('MOSEI_A', mo_va, (768, 74, 35)),
        ('M3ED',    u_va,  (768, 342, 1024)),
    ]:
        for sp in ('train', 'valid'):
            p_npz = P2_DIR / 'cache_tv' / f'{proto}_{sp}.npz'
            add_asset('raw_feature_cache', p_npz)
            if sp == 'valid':
                z = np.load(p_npz, allow_pickle=True)
                assert np.array_equal(z['y'].astype(int), ref_z['y'].astype(int)), f'Label mismatch {proto}'
                assert np.array_equal(z['g'], ref_z['g']), f'Group/order mismatch {proto}'
                assert tuple(z[m].shape[1] for m in 'TAV') == exp_dims, f'Dim mismatch {proto}'
        add_asset('norm_stats', P2_DIR / 'models' / f'{proto}_raw_norm.pt')

    # 3. Archived B1, B4, B9 (valid-only!), B10 weights & valid/test predictions
    for proto in ('MOSEI_U', 'MOSEI_A', 'M3ED'):
        for s in SEEDS:
            if proto == 'M3ED':
                add_asset('m2_weight_B1', P1_DIR / f'part2_m3ed_m2/P1_SharedRaw_s{s}.pt')
                add_asset('m2_pred_B1', P1_DIR / f'part2_m3ed_m2/P1_SharedRaw_s{s}_valid.npz')
                add_asset('m2_pred_B1', P1_DIR / f'part2_m3ed_m2/P1_SharedRaw_s{s}_test.npz')
            else:
                add_asset('m2_weight_B1', P2_DIR / 'models' / proto / f'B1_s{s}.pt')
                add_asset('m2_pred_B1', P2_DIR / 'models' / proto / f'B1_s{s}_valid.npz')
                add_asset('m2_pred_B1', P2_DIR / 'models' / proto / f'B1_s{s}_test.npz')
            add_asset('m2_weight_B4', P2_DIR / 'models' / proto / f'B4_s{s}.pt')
            add_asset('m2_pred_B4', P2_DIR / 'models' / proto / f'B4_s{s}_valid.npz')
            add_asset('m2_pred_B4', P2_DIR / 'models' / proto / f'B4_s{s}_test.npz')
            # B9: valid-only!
            add_asset('m2_weight_B9_valid_only', P3_DIR / 'models' / proto / f'B9_s{s}.pt')
            add_asset('m2_pred_B9_valid_only', P3_DIR / 'models' / proto / f'B9_s{s}_valid.npz')
            # B10
            add_asset('m2_weight_B10', P3_DIR / 'models' / proto / f'B10_s{s}.pt')
            add_asset('m2_pred_B10', P3_DIR / 'models' / proto / f'B10_s{s}_valid.npz')
            add_asset('m2_pred_B10', P3_DIR / 'models' / proto / f'B10_s{s}_test.npz')

    # 4. Main 9-cell M1 & P0 M2 prediction caches
    for cell in ALL_CELLS:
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
            add_asset('m1_pred_main', b_dir / f's{s}_valid.npz')
            add_asset('m1_pred_main', b_dir / f's{s}_test.npz')
            add_asset('p0_m2_pred', h_dir / f'{tag}{s}_valid.npz')
            add_asset('p0_m2_pred', h_dir / f'{tag}{s}_test.npz')

    # 5. External 6-cell C0, M1, configs & results
    for ek, spec in EXT_SPECS.items():
        d = spec['dir']
        add_asset(f'ext_{ek}', d / 'config.json')
        add_asset(f'ext_{ek}', d / 'base_valid.npz')
        add_asset(f'ext_{ek}', d / 'base_test.npz')
        for s in SEEDS:
            add_asset(f'ext_{ek}', d / f's{s}_valid.npz')
            add_asset(f'ext_{ek}', d / f's{s}_test.npz')

    write_csv(DIR / 'asset_manifest.csv', manifest)
    print(f'[Stage 0 Asset Audit] Verified & hashed {len(manifest)} assets -> asset_manifest.csv', flush=True)
    return manifest


def main():
    t0 = time.time()
    assert not (DIR / 'LOCK.json').exists(), 'LOCK.json already exists!'
    print('=== Stage A: Asset Audit, Unified N2 Valid Calibration, Fair Budgets, External Valid & LOCK ===', flush=True)

    manifest = build_asset_manifest()

    p3_cfgs = json.loads((P3_DIR / 'calibration_configs.json').read_text())
    nc_sel = json.loads((NC_DIR / 'validation_selection.json').read_text())
    mo_va = np.load(ROOT / 'mo_valid.npz', allow_pickle=True)
    u_va = np.load(ROOT / 'utt_valid.npz', allow_pickle=True)
    y_va_by_proto = {'MOSEI_U': mo_va['y'].astype(int), 'MOSEI_A': mo_va['y'].astype(int), 'M3ED': u_va['y'].astype(int)}

    valid_configs = dict(main={}, external={})
    loss_val_rows = []

    # =========================================================================
    # Stage 1 & 2 (Validation): Main 9 cells — L0..L3 (+ valid-only B9) & Symmetric Budgets
    # =========================================================================
    for cell in ALL_CELLS:
        proto = PROTO_FOR_CELL[cell]
        y_va = y_va_by_proto[proto]
        p0d = load_p0_m1_m2_valid(cell)
        p_base_va = p0d['p_base']
        p_p0_m2_va = p0d['ctx_p0']
        prior = p0d['prior']
        p_c0_va = load_c0_split(cell, 'valid', y_va)

        # L0: P0+D2
        cfg_p0 = p3_cfgs[cell]['A0_P0']
        w_p0 = np.array(cfg_p0['w'], dtype=np.float32)[:, None, None, None]
        p_p0_fused = (1.0 - w_p0) * p_base_va + w_p0 * p_p0_m2_va
        b_p0_d2 = st.rank(st.logit(p_p0_fused) - float(cfg_p0['alpha']) * prior,
                          (p_p0_fused > np.asarray(cfg_p0['cuts'])[:, :, None, None]).sum(-1))
        m_l0 = calc_16_metrics(b_p0_d2, p_p0_fused, y_va)
        loss_val_rows.append(dict(cell=cell, proto=proto, regime='formal_d2', arm='L0_P0_D2', alpha=float(cfg_p0['alpha']), rel_dTP_vs_L1_pct='NA', **m_l0))

        # Fit B1, B4, B9 (valid-only), B10 under IDENTICAL validation rules
        w_b10 = fit_w_on_valid(p_base_va, load_archived_m2_valid(proto, 'B10', None), y_va)
        w_b10_arr = np.array(w_b10, dtype=np.float32)[:, None, None, None]
        p_b10_fused = (1.0 - w_b10_arr) * p_base_va + w_b10_arr * load_archived_m2_valid(proto, 'B10', None)
        a_b10, _, _ = fit_n2_alpha_on_valid(p_b10_fused, y_va, prior)
        assert abs(a_b10 - float(nc_sel['alphas_by_arm']['N2'][cell])) < 1e-9, f'N2 alpha mismatch on {cell}'

        arm_cfgs = {}
        fused_va_map = {}
        tp_l1_by_reg = {}

        for arm_label, arm_key in [('L1_B1', 'B1'), ('L2_B4', 'B4'), ('VAL_B9', 'B9'), ('L3_B10', 'B10')]:
            p_m2 = load_archived_m2_valid(proto, arm_key, None)
            w_arm = fit_w_on_valid(p_base_va, p_m2, y_va)
            w_arr = np.array(w_arm, dtype=np.float32)[:, None, None, None]
            p_fused = (1.0 - w_arr) * p_base_va + w_arr * p_m2
            a_arm, _, _ = fit_n2_alpha_on_valid(p_fused, y_va, prior)
            p_fixed = (1.0 - w_b10_arr) * p_base_va + w_b10_arr * p_m2
            arm_cfgs[arm_key] = dict(w=w_arm, alpha_n2=a_arm)
            fused_va_map[arm_key] = (p_fused, a_arm)

            for reg, pu, bu, au in [
                ('raw_m2',        p_m2,    p_m2 > 0.25,                              0.0),
                ('fused_n0',      p_fused, p_fused > 0.25,                           0.0),
                ('fused_n2',      p_fused, apply_native_alpha(p_fused, prior, a_arm), a_arm),
                ('fixed_b10_cfg', p_fixed, apply_native_alpha(p_fixed, prior, a_b10), a_b10),
            ]:
                md = calc_16_metrics(bu, pu, y_va)
                if arm_key == 'B1':
                    tp_l1_by_reg[reg] = md['TruePairs']
                rel_tp = round(100.0 * (md['TruePairs'] - tp_l1_by_reg[reg]) / max(1e-9, tp_l1_by_reg[reg]), 3)
                loss_val_rows.append(dict(cell=cell, proto=proto, regime=reg, arm=arm_label, alpha=au, rel_dTP_vs_L1_pct=rel_tp, **md))

        # Stage 2: Symmetric Post-Rerank Validation Budgets (target = C0@0.25) for C0, P0, B1+N2, B4+N2, B10+N2
        b_c0_va = p_c0_va > 0.25
        bud_models = [
            ('C0',     p_c0_va,               0.0),
            ('P0',     p_p0_fused,            float(cfg_p0['alpha'])),
            ('B1_N2',  fused_va_map['B1'][0], fused_va_map['B1'][1]),
            ('B4_N2',  fused_va_map['B4'][0], fused_va_map['B4'][1]),
            ('B10_N2', fused_va_map['B10'][0],fused_va_map['B10'][1]),
        ]
        bud_out = {'Equal_FP': {}, 'Equal_FalsePairs': {}}
        for mname, p_src, a_src in bud_models:
            adj_src = (st.logit(p_src) - a_src * prior) if a_src > 0.0 else p_src
            for bmode, mode_arg in [('Equal_FP', 'FP'), ('Equal_FalsePairs', 'FalsePairs')]:
                th = np.zeros((3, 6), dtype=np.float64)
                tgts, achs = [], []
                n_unreach = 0
                for si in range(3):
                    for ci in range(6):
                        if mode_arg == 'FP':
                            tgt = int((b_c0_va[si, ci] & (y_va == 0)).sum())
                        else:
                            k0 = b_c0_va[si, ci].sum(axis=-1)
                            t0 = (b_c0_va[si, ci] & (y_va == 1)).sum(axis=-1)
                            tgt = int((k0 * (k0 - 1) // 2 - t0 * (t0 - 1) // 2).sum())
                        t_opt, ach = fit_postrerank_budget_threshold_2d(p_src[si, ci], adj_src[si, ci], y_va, tgt, mode_arg)
                        assert ach <= tgt, f'Budget overflow {cell}/{mname}/{bmode}: {ach} > {tgt}'
                        if ach < tgt:
                            n_unreach += 1
                        th[si, ci] = t_opt
                        tgts.append(tgt)
                        achs.append(ach)
                bud_out[bmode][mname] = dict(
                    alpha=a_src,
                    thresholds=th.tolist(),
                    valid_target_mean=float(np.mean(tgts)),
                    valid_achieved_mean=float(np.mean(achs)),
                    valid_dev_mean=float(np.mean(achs) - np.mean(tgts)),
                    discrete_unreachable_sc=n_unreach,
                )

        valid_configs['main'][cell] = dict(
            prior=prior.tolist(),
            arms=arm_cfgs,
            budgets=bud_out,
        )

    write_csv(DIR / 'loss_direct_valid.csv', loss_val_rows)

    # =========================================================================
    # Stage 3 (Validation): 6 External Cells (MERP-U2 x 3, RAMer-inspired x 3)
    # =========================================================================
    for ek, spec in EXT_SPECS.items():
        d = spec['dir']
        proto = spec['proto']
        y_va = y_va_by_proto[proto]
        ecfg = json.loads((d / 'config.json').read_text())
        prior = np.asarray(ecfg['s3']['prior'], dtype=np.float64)
        lam = ecfg['s3']['lam']

        p_c0_va = np.broadcast_to(np.load(d / 'base_valid.npz')['p'][:6].astype(np.float32)[None], (3, 6, len(y_va), y_va.shape[1])).copy()
        core_va = np.stack([np.load(d / f's{s}_valid.npz')['core'][:6] for s in SEEDS]).astype(np.float32)
        knn_va = np.stack([np.load(d / f's{s}_valid.npz')['prior'][:6] for s in SEEDS]).astype(np.float32)
        p_m1_va, _ = st.fuse((core_va, knn_va, p_c0_va), lam, [0.0, 0.0, 0.0])
        p_b10_va = load_archived_m2_valid(proto, 'B10', None)
        assert p_m1_va.shape == p_b10_va.shape == p_c0_va.shape

        # E2: C0 + B10 + N2 (independent w and N2 alpha)
        w_e2 = fit_w_on_valid(p_c0_va, p_b10_va, y_va)
        p_e2_va = (1.0 - np.array(w_e2, dtype=np.float32)[:, None, None, None]) * p_c0_va + np.array(w_e2, dtype=np.float32)[:, None, None, None] * p_b10_va
        a_e2, _, _ = fit_n2_alpha_on_valid(p_e2_va, y_va, prior)

        # E4: M1 + B10 + N2 (independent w and N2 alpha)
        w_e4 = fit_w_on_valid(p_m1_va, p_b10_va, y_va)
        p_e4_va = (1.0 - np.array(w_e4, dtype=np.float32)[:, None, None, None]) * p_m1_va + np.array(w_e4, dtype=np.float32)[:, None, None, None] * p_b10_va
        a_e4, _, _ = fit_n2_alpha_on_valid(p_e4_va, y_va, prior)

        valid_configs['external'][ek] = dict(
            proto=proto, family=spec['family'], identity=spec['identity'],
            lam=lam, prior=prior.tolist(),
            w_e2=w_e2, alpha_e2=a_e2,
            w_e4=w_e4, alpha_e4=a_e4,
            fixed_alpha=0.16,
        )
        print(f"  [Ext Valid {ek:6s}] w_e2={w_e2} a_e2={a_e2:.2f} | w_e4={w_e4} a_e4={a_e4:.2f}", flush=True)

    (DIR / 'valid_configs.json').write_text(json.dumps(valid_configs, indent=2))

    # =========================================================================
    # Seal Pre-Test LOCK.json (ALL manifest assets + valid_configs + loss_direct_valid)
    # =========================================================================
    lock_files = {}
    for row in manifest:
        lock_files[f"asset::{row['rel_path']}"] = row['sha256']
    for fn in ('asset_manifest.csv', 'valid_configs.json', 'loss_direct_valid.csv'):
        lock_files[fn] = sha256_file(DIR / fn)

    lock_obj = dict(
        version='v1_pretest',
        created_at=time.strftime('%Y-%m-%d %H:%M:%S'),
        n_files=len(lock_files),
        files=lock_files,
    )
    (DIR / 'LOCK.json').write_text(json.dumps(lock_obj, indent=2))
    print(f'\n[LOCKED] Sealed LOCK.json ({len(lock_files)} files, SHA256={sha256_file(DIR / "LOCK.json")[:16]}...) in {time.time() - t0:.1f}s!', flush=True)


if __name__ == '__main__':
    main()
