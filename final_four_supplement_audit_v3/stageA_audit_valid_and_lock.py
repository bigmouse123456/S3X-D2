"""Stage A (STRICT ZERO TEST-LABEL / TEST-PREDICTION READS):
1. Verifies final_unified_c4srr15_ablation/LOCK.json (19/19 SHA256).
2. Builds asset_manifest.csv, experiment_inventory.csv, and m1_mechanism_inventory.csv.
3. Fits ALL validation-only calibration configs for P0-1, P0-2 (strict post-rerank budgets),
   P0-3 (matched-training M1 variants + partial cells), and P1-1 (external 6 cells).
4. Saves all_valid_configs.json & b10_budget_valid_configs.json.
5. Seals immutable LOCK.json (fails if already exists) covering Stage A, Stage B, configs,
   manifests, and static upstream dependencies BEFORE Stage B runs.
"""
import csv
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score as AP

DIR = Path(__file__).resolve().parent
ROOT = DIR.parent
S3X = ROOT / 's3x_all_matrix'
AUDIT = ROOT / 's3x_all_matrix_audit'
P1_DIR = ROOT / 'upstream_ranking_phase1'
P2_DIR = ROOT / 'm2_sharedraw_phase2'
P3_DIR = ROOT / 'm2_sharedraw_phase3'
BC_DIR = ROOT / 'b10_decoder_compatibility'
NC_DIR = ROOT / 'b10_native_calibration'
FA_DIR = ROOT / 'b10_n2_final_ablation'
TA_DIR = ROOT / 'b10_n2_transfer_audit'
OP_DIR = ROOT / 'b10_operating_point_audit'
UNI_DIR = ROOT / 'final_unified_c4srr15_ablation'
SUP_DIR = AUDIT / 'nine/supplement'
V5_LDDU = ROOT / 'icml_rebuttal_suite/v5_lddu_2x2/lddu_mean'

sys.path.insert(0, str(S3X))
sys.path.insert(0, str(AUDIT))
sys.path.insert(0, str(P2_DIR))
sys.path.insert(0, str(UNI_DIR))

import stats as st
from stage1_train_valid_screen import ALL_CELLS, PROTO_FOR_CELL, load_p0_m1_m2_valid
from stageA_valid_cv_and_lock import sha256_file, write_csv, logit_safe, apply_c4_srr

_spec_bc = importlib.util.spec_from_file_location('bc_f4a', BC_DIR / 'stageA_valid_and_lock.py')
_bc_mod = importlib.util.module_from_spec(_spec_bc)
_spec_bc.loader.exec_module(_bc_mod)
load_archived_m2_valid = _bc_mod.load_archived_m2_valid
load_c0_split = _bc_mod.load_c0_split

_spec_fa = importlib.util.spec_from_file_location('fa_f4a', FA_DIR / 'stageA_train_valid_lock.py')
_fa_mod = importlib.util.module_from_spec(_spec_fa)
_spec_fa.loader.exec_module(_fa_mod)
fit_w_on_valid = _fa_mod.fit_w_on_valid
fit_n2_alpha_on_valid = _fa_mod.fit_n2_alpha_on_valid

SEEDS = (1, 2, 3)

# Matched-training historical M1 mechanism ablation directories
M1_MATCHED_SPECS = {
    'mosei768_unaligned_tailor': dict(mean=SUP_DIR / 'U_mean', random=SUP_DIR / 'U_random'),
    'mosei768_aligned_tailor':   dict(mean=SUP_DIR / 'A_mean', random=SUP_DIR / 'A_random'),
    'm3ed_tailor':               dict(mean=SUP_DIR / 'M_mean', random=SUP_DIR / 'M_random'),
    'mosei768_unaligned_lddu':   dict(mean=V5_LDDU,            random=None),
}

EXT_SPECS = {
    'merp_U': dict(dir=ROOT / 'external_merp_ramer_unaligned/merp', proto='MOSEI_U', family='MERP-U2',        identity='adapted_preprint'),
    'merp_A': dict(dir=ROOT / 'external_merp_ramer',                proto='MOSEI_A', family='MERP-U2',        identity='adapted_preprint'),
    'merp_M': dict(dir=ROOT / 'external_merp_ramer_m3ed/merp',      proto='M3ED',    family='MERP-U2',        identity='adapted_preprint'),
    'ram_U':  dict(dir=ROOT / 'external_merp_ramer_unaligned/ram',  proto='MOSEI_U', family='RAMer-inspired', identity='self_implemented'),
    'ram_A':  dict(dir=ROOT / 'external_merp_ramer/ram_pilot',      proto='MOSEI_A', family='RAMer-inspired', identity='self_implemented'),
    'ram_M':  dict(dir=ROOT / 'external_merp_ramer_m3ed/ram',       proto='M3ED',    family='RAMer-inspired', identity='self_implemented'),
}


def fit_lam_exact(core_va, knn_va, y_va):
    C, L = core_va.shape[1], y_va.shape[1]
    n = min(3, C)
    yy = np.tile(y_va, (n, 1))
    lam_grid = [i / 50.0 for i in range(19)]
    lam = []
    for ai, bi in zip(core_va, knn_va):
        row = []
        for j in range(0, C, n):
            aj = ai[j:j + n].reshape(-1, L)
            bj = bi[j:j + n].reshape(-1, L)
            best_v, best_sc = 0.0, -1.0
            for v in lam_grid:
                p = (1.0 - v) * aj + v * bj
                sc = float(AP(yy, p, average='macro') + AP(yy.ravel(), p.ravel()))
                if sc > best_sc:
                    best_sc, best_v = sc, v
            row.append(best_v)
        lam.append(row)
    return lam


def post_rerank_cost(b_2d, y_b, budget_type):
    if budget_type == 'falsepairs':
        kp = b_2d.sum(axis=-1).astype(np.float64)
        kt = (b_2d & y_b).sum(axis=-1).astype(np.float64)
        return float(((kp * (kp - 1.0) - kt * (kt - 1.0)) / 2.0).sum())
    elif budget_type == 'fp':
        return float((b_2d & ~y_b).sum())
    elif budget_type == 'predcount':
        return float(b_2d.sum())
    raise ValueError(budget_type)


def fit_strict_postrerank_budget_thr(p_cand_va, y_va, pi_tr, mu_cand, prior, target_b_b10, budget_type):
    """Fit per-(seed, cond) logit threshold on validation so post-rerank C4_srr15 cost is
    the nearest achievable <= target_cost (strictly non-increasing in threshold).
    Returns (thrs [3,6], target_costs [3,6], actual_costs [3,6], residuals [3,6]).
    """
    S, C, N, L = p_cand_va.shape
    y_b = (y_va > 0)
    lg = logit_safe(p_cand_va)
    s_all = (lg
             + 0.5 * (logit_safe(pi_tr)[None, None, None, :] - logit_safe(mu_cand)[None, :, None, :])
             + 0.1 * (1.0 - p_cand_va.astype(np.float64).sum(axis=-1, keepdims=True)))
    sc_all = s_all - 0.15 * np.asarray(prior, dtype=np.float64)
    ord_all = np.argsort(-sc_all, axis=-1, kind='mergesort')
    rk_all = np.empty_like(ord_all)
    np.put_along_axis(rk_all, ord_all, np.arange(L, dtype=ord_all.dtype), axis=-1)

    thrs = np.zeros((S, C), dtype=np.float64)
    tgt_costs = np.zeros((S, C), dtype=np.float64)
    act_costs = np.zeros((S, C), dtype=np.float64)
    resids = np.zeros((S, C), dtype=np.float64)

    for si in range(S):
        for ci in range(C):
            budget = post_rerank_cost(target_b_b10[si, ci], y_b, budget_type)
            tgt_costs[si, ci] = budget
            s_sc = s_all[si, ci]
            rk_sc = rk_all[si, ci]

            # Bisection over exact score range [min-1, max+1] (cost is monotonically non-increasing in thr)
            lo = float(s_sc.min()) - 1.0
            hi = float(s_sc.max()) + 1.0
            for _ in range(44):
                mid = 0.5 * (lo + hi)
                k_m = (s_sc > mid).sum(axis=-1)
                b_m = rk_sc < k_m[:, None]
                c_m = post_rerank_cost(b_m, y_b, budget_type)
                if c_m > budget:
                    lo = mid
                else:
                    hi = mid
            k_f = (s_sc > hi).sum(axis=-1)
            b_f = rk_sc < k_f[:, None]
            c_f = post_rerank_cost(b_f, y_b, budget_type)
            thrs[si, ci] = hi
            act_costs[si, ci] = c_f
            resids[si, ci] = c_f - budget
    return thrs, tgt_costs, act_costs, resids


def verify_upstream_uni_lock():
    lp = UNI_DIR / 'LOCK.json'
    assert lp.is_file(), 'final_unified_c4srr15_ablation/LOCK.json missing!'
    lk = json.loads(lp.read_text())
    ok = 0
    for k, exp in lk['files'].items():
        fp = (ROOT / k[5:]) if k.startswith('dep::') else (UNI_DIR / k)
        assert fp.is_file() and sha256_file(fp) == exp, f'Upstream LOCK mismatch: {k}'
        ok += 1
    print(f'[UPSTREAM LOCK OK] final_unified_c4srr15_ablation: {ok}/{len(lk["files"])} SHA256 verified.', flush=True)
    return ok


def main():
    t0 = time.time()
    assert not (DIR / 'LOCK.json').exists(), 'LOCK.json already exists! Refusing to overwrite.'
    print('=== Stage A: Asset Audit, Validation-Only Calibration & Pre-Test LOCK ===', flush=True)
    verify_upstream_uni_lock()

    uni_cfgs = json.loads((UNI_DIR / 'full_valid_configs.json').read_text())
    ta_cfgs = json.loads((TA_DIR / 'valid_configs.json').read_text())

    mo_tr, mo_va = np.load(ROOT / 'mo_train.npz', allow_pickle=True), np.load(ROOT / 'mo_valid.npz', allow_pickle=True)
    u_tr, u_va = np.load(ROOT / 'utt_train.npz', allow_pickle=True), np.load(ROOT / 'utt_valid.npz', allow_pickle=True)
    pi_by_proto = {'MOSEI_U': mo_tr['y'].mean(0), 'MOSEI_A': mo_tr['y'].mean(0), 'M3ED': u_tr['y'].mean(0)}
    y_va_by_proto = {'MOSEI_U': mo_va['y'].astype(int), 'MOSEI_A': mo_va['y'].astype(int), 'M3ED': u_va['y'].astype(int)}

    # Verify M3ED B1 identity against upstream_ranking_phase1/part2_m3ed_m2/P1_SharedRaw_s*_valid.npz
    p_b1_m3ed_loader = load_archived_m2_valid('M3ED', 'B1', None)
    p_b1_m3ed_p1 = np.stack([np.load(P1_DIR / f'part2_m3ed_m2/P1_SharedRaw_s{s}_valid.npz')['p'][:6] for s in SEEDS]).astype(np.float32)
    b1_m3ed_maxdiff = float(np.max(np.abs(p_b1_m3ed_loader - p_b1_m3ed_p1)))
    assert b1_m3ed_maxdiff == 0.0, f'M3ED B1 mismatch: {b1_m3ed_maxdiff}'
    print(f'[IDENTITY VERIFIED] M3ED B1 == upstream_ranking_phase1/part2_m3ed_m2/P1_SharedRaw (max_diff={b1_m3ed_maxdiff})', flush=True)

    # 1. Build asset_manifest.csv & experiment_inventory.csv
    manifest_paths = [
        DIR / 'PLAN.md', DIR / 'PROTOCOL.json',
        DIR / 'stageA_audit_valid_and_lock.py', DIR / 'stageB_locked_eval.py',
        UNI_DIR / 'stageA_valid_cv_and_lock.py', UNI_DIR / 'full_valid_configs.json', UNI_DIR / 'LOCK.json',
        S3X / 'core.py', AUDIT / 'stats.py', P2_DIR / 'stage1_train_valid_screen.py', P2_DIR / 'stage2_eval_locked_test.py',
        P3_DIR / 'calibration_configs.json', BC_DIR / 'stageA_valid_and_lock.py', NC_DIR / 'stageA_valid_and_lock.py',
        FA_DIR / 'stageA_train_valid_lock.py', FA_DIR / 'stageB_locked_test.py', TA_DIR / 'valid_configs.json',
        OP_DIR / 'EFFICIENCY_AUDIT.md', OP_DIR / 'latency_end_to_end.csv', OP_DIR / 'parameter_breakdown_corrected.csv',
        UNI_DIR / 'latency_batch_and_single_us.json',
        ROOT / 'mo_train.npz', ROOT / 'mo_valid.npz', ROOT / 'utt_train.npz', ROOT / 'utt_valid.npz',
    ]
    # Add M2 B1/B4/B10 valid caches
    for proto in ('MOSEI_U', 'MOSEI_A', 'M3ED'):
        for s in SEEDS:
            if proto == 'M3ED':
                manifest_paths.append(P1_DIR / f'part2_m3ed_m2/P1_SharedRaw_s{s}_valid.npz')
            else:
                manifest_paths.append(P2_DIR / 'models' / proto / f'B1_s{s}_valid.npz')
            manifest_paths.append(P2_DIR / 'models' / proto / f'B4_s{s}_valid.npz')
            manifest_paths.append(P3_DIR / 'models' / proto / f'B10_s{s}_valid.npz')
    # Add matched M1 ablation valid caches
    for cell, sp in M1_MATCHED_SPECS.items():
        for kind in ('mean', 'random'):
            if sp[kind] is not None:
                for s in SEEDS:
                    manifest_paths.append(sp[kind] / f's{s}_valid.npz')
    # Add external valid caches
    for ek, sp in EXT_SPECS.items():
        manifest_paths.append(sp['dir'] / 'config.json')
        manifest_paths.append(sp['dir'] / 'base_valid.npz')
        for s in SEEDS:
            manifest_paths.append(sp['dir'] / f's{s}_valid.npz')

    seen = set()
    asset_rows = []
    for fp in manifest_paths:
        rel = str(fp.relative_to(ROOT))
        if rel in seen:
            continue
        seen.add(rel)
        assert fp.is_file(), f'Missing asset: {fp}'
        asset_rows.append(dict(
            rel_path=rel,
            size_bytes=fp.stat().st_size,
            sha256=sha256_file(fp),
        ))
    write_csv(DIR / 'asset_manifest.csv', asset_rows)

    # Experiment inventory
    inv_rows = []
    for cell in ALL_CELLS:
        proto = PROTO_FOR_CELL[cell]
        ms = M1_MATCHED_SPECS.get(cell, {})
        inv_rows.append(dict(
            task='P0-1_P0-2_Main', protocol=proto, backbone=cell.split('_')[-1], model_version='OrigM1+B10+C4_srr15',
            seeds='1,2,3', has_valid_cfg=True, reusable=True, needs_retrain=False,
            missing_controls='none', note='Shared B10 across 3 backbones per protocol',
        ))
        inv_rows.append(dict(
            task='P0-3_M1_Mechanism', protocol=proto, backbone=cell.split('_')[-1], model_version='R0..R5',
            seeds='1,2,3', has_valid_cfg=True,
            reusable=bool(ms.get('mean') is not None),
            needs_retrain=False,
            missing_controls=('none' if (ms.get('mean') and ms.get('random')) else ('R2_random' if ms.get('mean') else 'R1_mean,R2_random,R4_mean_vote')),
            note=('Full matched R0..R5' if (ms.get('mean') and ms.get('random')) else ('Matched 2x2 (R0,R1,R3,R4,R5)' if ms.get('mean') else 'Partial R0,R3,R5 inference/vote only')),
        ))
    for ek, sp in EXT_SPECS.items():
        inv_rows.append(dict(
            task='P1-1_External', protocol=sp['proto'], backbone=sp['family'], model_version=sp['identity'],
            seeds='1,2,3', has_valid_cfg=True, reusable=True, needs_retrain=False,
            missing_controls='none', note=f'External {ek} ({sp["identity"]})',
        ))
    write_csv(DIR / 'experiment_inventory.csv', inv_rows)

    # M1 mechanism detailed inventory
    m1_inv_rows = []
    for cell in ALL_CELLS:
        proto = PROTO_FOR_CELL[cell]
        ms = M1_MATCHED_SPECS.get(cell, {})
        has_mean = ms.get('mean') is not None
        has_rand = ms.get('random') is not None
        m1_inv_rows.append(dict(
            cell=cell, proto=proto,
            R0_C0='available',
            R1_Mean_noVote=('matched_trained:' + str(ms['mean'].relative_to(ROOT))) if has_mean else 'missing_weights',
            R2_Random_noVote=('matched_trained:' + str(ms['random'].relative_to(ROOT))) if has_rand else 'missing_weights',
            R3_CCA_noVote='available_from_OrigM1_core',
            R4_Mean_Vote=('matched_trained:' + str(ms['mean'].relative_to(ROOT))) if has_mean else 'missing_weights',
            R5_CCA_Vote='available_from_OrigM1',
            full_2x2_available=bool(has_mean),
            full_R0_R5_available=bool(has_mean and has_rand),
        ))
    write_csv(DIR / 'm1_mechanism_inventory.csv', m1_inv_rows)

    # =========================================================================
    # 2. Validation-Only Calibration Configs (ZERO Test Reads)
    # =========================================================================
    all_cfgs = dict(p0_1_standalone_b10={}, p0_2_b1_b4_b10={}, p0_3_m1_mech={}, p1_1_external={})
    budget_cfgs = {}

    # P0-1: Standalone B10 mu per protocol (explicitly 3 shared protocol models)
    for proto in ('MOSEI_U', 'MOSEI_A', 'M3ED'):
        p_b10_va = load_archived_m2_valid(proto, 'B10', None)
        mu_b10 = p_b10_va.astype(np.float64).mean(axis=(0, 2))
        all_cfgs['p0_1_standalone_b10'][proto] = dict(
            shared_across_backbones=True,
            mu_b10=mu_b10.tolist(),
            pi_train=pi_by_proto[proto].tolist(),
        )

    # P0-2: B1, B4, B10 under OrigM1 + M2 + C4_srr15 + strict post-rerank budgets
    for cell in ALL_CELLS:
        proto = PROTO_FOR_CELL[cell]
        y_va = y_va_by_proto[proto]
        pi_tr = pi_by_proto[proto]
        uc = uni_cfgs[cell]
        prior = np.asarray(uc['prior_n2'], dtype=np.float64)
        p0d = load_p0_m1_m2_valid(cell)
        core_va, knn_va = p0d['core'], p0d['knn']
        lam = uc['lam']
        pb_m1, _ = st.fuse((core_va, knn_va, core_va), lam, [0.0, 0.0, 0.0])

        fused_va_by_loss = {}
        loss_meta = {}
        for lname in ('B1', 'B4', 'B10'):
            pm_va = load_archived_m2_valid(proto, lname, None)
            w_l = uc['w_m1_b10'] if lname == 'B10' else fit_w_on_valid(pb_m1, pm_va, y_va)
            w_arr = np.asarray(w_l, dtype=np.float32)[:, None, None, None]
            pf_va = (1.0 - w_arr) * pb_m1 + w_arr * pm_va
            mu_l = pf_va.astype(np.float64).mean(axis=(0, 2))
            fused_va_by_loss[lname] = pf_va
            loss_meta[lname] = dict(w=w_l, mu=mu_l.tolist())

        # Target B10 native C4_srr15 on valid
        b_t0_va, _ = apply_c4_srr(fused_va_by_loss['B10'], pi_tr, np.asarray(loss_meta['B10']['mu']), prior, 0.5, 0.1, 0.15)
        cell_bud = {}
        for lname in ('B1', 'B4'):
            cell_bud[lname] = {}
            for btype in ('falsepairs', 'fp', 'predcount'):
                thrs, tgt_c, act_c, res_c = fit_strict_postrerank_budget_thr(
                    fused_va_by_loss[lname], y_va, pi_tr, np.asarray(loss_meta[lname]['mu']), prior, b_t0_va, btype
                )
                cell_bud[lname][btype] = dict(
                    thrs=thrs.tolist(),
                    valid_target_mean=round(float(tgt_c.mean()), 4),
                    valid_actual_mean=round(float(act_c.mean()), 4),
                    valid_residual_mean=round(float(res_c.mean()), 4),
                    valid_max_abs_resid=round(float(np.max(np.abs(res_c))), 4),
                    n_extra_thresholds=18,
                )
        all_cfgs['p0_2_b1_b4_b10'][cell] = loss_meta
        budget_cfgs[cell] = cell_bud
        print(f"  [P0-2 Valid {cell:24s}] B1_FP_resid={cell_bud['B1']['falsepairs']['valid_residual_mean']:+.2f} "
              f"B4_FP_resid={cell_bud['B4']['falsepairs']['valid_residual_mean']:+.2f}", flush=True)

    # P0-3: M1 mechanism variants (independent valid lam, w, mu)
    for cell in ALL_CELLS:
        proto = PROTO_FOR_CELL[cell]
        y_va = y_va_by_proto[proto]
        uc = uni_cfgs[cell]
        p0d = load_p0_m1_m2_valid(cell)
        p_b10_va = load_archived_m2_valid(proto, 'B10', None)
        ms = M1_MATCHED_SPECS.get(cell, {})

        v_cfgs = {}
        # R0 (C0), R3 (CCA no vote), R5 (CCA + vote) always available
        # R3 uses core_va directly (lam=0)
        w_r3 = fit_w_on_valid(p0d['core'], p_b10_va, y_va)
        pf_r3 = (1.0 - np.asarray(w_r3, dtype=np.float32)[:, None, None, None]) * p0d['core'] + np.asarray(w_r3, dtype=np.float32)[:, None, None, None] * p_b10_va
        v_cfgs['R3_CCA_noVote'] = dict(lam=[[0.0, 0.0]] * 3, w=w_r3, mu=pf_r3.astype(np.float64).mean(axis=(0, 2)).tolist())
        v_cfgs['R5_CCA_Vote'] = dict(lam=uc['lam'], w=uc['w_m1_b10'], mu=uc['mu_m1_b10'])
        v_cfgs['R0_C0'] = dict(w=uc['w_c0_b10'], mu=uc['mu_c0_b10'])

        if ms.get('mean') is not None:
            mdir = ms['mean']
            m_core = np.stack([np.load(mdir / f's{s}_valid.npz')['core'][:6] for s in SEEDS]).astype(np.float32)
            # R1: Mean no vote (lam=0)
            w_r1 = fit_w_on_valid(m_core, p_b10_va, y_va)
            pf_r1 = (1.0 - np.asarray(w_r1, dtype=np.float32)[:, None, None, None]) * m_core + np.asarray(w_r1, dtype=np.float32)[:, None, None, None] * p_b10_va
            v_cfgs['R1_Mean_noVote'] = dict(lam=[[0.0, 0.0]] * 3, w=w_r1, mu=pf_r1.astype(np.float64).mean(axis=(0, 2)).tolist())

            # R4: Mean + legal CCA kNN vote (using same legal p0d['knn']!)
            lam_r4 = fit_lam_exact(m_core, p0d['knn'], y_va)
            pb_r4, _ = st.fuse((m_core, p0d['knn'], p_b10_va), lam_r4, [0.0, 0.0, 0.0])
            w_r4 = fit_w_on_valid(pb_r4, p_b10_va, y_va)
            pf_r4 = (1.0 - np.asarray(w_r4, dtype=np.float32)[:, None, None, None]) * pb_r4 + np.asarray(w_r4, dtype=np.float32)[:, None, None, None] * p_b10_va
            v_cfgs['R4_Mean_Vote'] = dict(lam=lam_r4, w=w_r4, mu=pf_r4.astype(np.float64).mean(axis=(0, 2)).tolist())

        if ms.get('random') is not None:
            rdir = ms['random']
            r_core = np.stack([np.load(rdir / f's{s}_valid.npz')['core'][:6] for s in SEEDS]).astype(np.float32)
            w_r2 = fit_w_on_valid(r_core, p_b10_va, y_va)
            pf_r2 = (1.0 - np.asarray(w_r2, dtype=np.float32)[:, None, None, None]) * r_core + np.asarray(w_r2, dtype=np.float32)[:, None, None, None] * p_b10_va
            v_cfgs['R2_Random_noVote'] = dict(lam=[[0.0, 0.0]] * 3, w=w_r2, mu=pf_r2.astype(np.float64).mean(axis=(0, 2)).tolist())

        all_cfgs['p0_3_m1_mech'][cell] = v_cfgs

    # P1-1: External 6 cells (strictly external validation)
    for ek, sp in EXT_SPECS.items():
        d = sp['dir']
        proto = sp['proto']
        y_va = y_va_by_proto[proto]
        ec = ta_cfgs['external'][ek]
        lam = ec['lam']
        prior = np.asarray(ec['prior'], dtype=np.float64)

        p_c0_va = np.broadcast_to(np.load(d / 'base_valid.npz')['p'][:6].astype(np.float32)[None], (3, 6, len(y_va), y_va.shape[1])).copy()
        core_va = np.stack([np.load(d / f's{s}_valid.npz')['core'][:6] for s in SEEDS]).astype(np.float32)
        knn_va = np.stack([np.load(d / f's{s}_valid.npz')['prior'][:6] for s in SEEDS]).astype(np.float32)
        p_m1_va, _ = st.fuse((core_va, knn_va, p_c0_va), lam, [0.0, 0.0, 0.0])
        p_b10_va = load_archived_m2_valid(proto, 'B10', None)

        w_e2 = ec['w_e2']
        w_e2_arr = np.asarray(w_e2, dtype=np.float32)[:, None, None, None]
        pf_e2 = (1.0 - w_e2_arr) * p_c0_va + w_e2_arr * p_b10_va
        mu_e2 = pf_e2.astype(np.float64).mean(axis=(0, 2))

        w_e4 = ec['w_e4']
        w_e4_arr = np.asarray(w_e4, dtype=np.float32)[:, None, None, None]
        pf_e4 = (1.0 - w_e4_arr) * p_m1_va + w_e4_arr * p_b10_va
        mu_e4 = pf_e4.astype(np.float64).mean(axis=(0, 2))

        all_cfgs['p1_1_external'][ek] = dict(
            proto=proto, family=sp['family'], identity=sp['identity'],
            lam=lam, prior=prior.tolist(), pi_train=pi_by_proto[proto].tolist(),
            w_e2=w_e2, mu_e2=mu_e2.tolist(),
            w_e4=w_e4, mu_e4=mu_e4.tolist(),
            alpha_e5=float(ec['alpha_e4']),
        )

    (DIR / 'all_valid_configs.json').write_text(json.dumps(all_cfgs, indent=2))
    (DIR / 'b10_budget_valid_configs.json').write_text(json.dumps(budget_cfgs, indent=2))

    # =========================================================================
    # 3. Seal Immutable Pre-Test LOCK.json
    # =========================================================================
    lock_files = {}
    for fn in [
        'PLAN.md', 'PROTOCOL.json', 'stageA_audit_valid_and_lock.py', 'stageB_locked_eval.py',
        'asset_manifest.csv', 'experiment_inventory.csv', 'm1_mechanism_inventory.csv',
        'all_valid_configs.json', 'b10_budget_valid_configs.json',
    ]:
        lock_files[fn] = sha256_file(DIR / fn)
    for row in asset_rows:
        if not row['rel_path'].startswith(f'{DIR.name}/'):
            lock_files[f"dep::{row['rel_path']}"] = row['sha256']

    lock_obj = dict(
        experiment='final_four_supplement_audit',
        study_nature='retrospective_exploratory_verification_on_reused_benchmarks',
        files=lock_files,
        timestamp=time.strftime('%Y-%m-%d %H:%M:%S'),
    )
    (DIR / 'LOCK.json').write_text(json.dumps(lock_obj, indent=2))
    print(f'[LOCK SEALED] {len(lock_files)} static files hashed in LOCK.json ({time.time()-t0:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
