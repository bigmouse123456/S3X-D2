"""Stage A (Validation-Only + Pre-Test LOCK.json):
- NEVER reads any test split!
- Stage 0: Audits R3's indirect validation D1 dependency (M1 count -> D1 cuts -> D1 K -> alpha -> R3).
- Stage 1: Fits N0, N1 (ref), N2, N3, N4, N5 strictly on validation using K_native = sum(p > 0.25) with ZERO D1 access;
           runs Leave-One-Cell-Out, Leave-One-Backbone-Out, and Leave-One-Protocol-Out sensitivity.
- Stage 2: Fixed alpha sensitivity on validation (0.00, 0.05, ..., 0.30).
- Stage 3: Applies pre-locked validation selection rules to lock N0, N1, N2 + <=1 extra simplified candidate from {N3, N4, N5}.
- Stage 5 (Valid side): Audits pre-rerank vs post-rerank valid budgets from b10_decoder_compatibility,
           and fits STRICT POST-RERANK validation thresholds for Equal-FP and Equal-FalsePairs budgets.
- Seals SHA256 LOCK.json covering ALL static scripts (including stageB_locked_test.py), local deps, input manifest, and valid configs.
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
P3_DIR = ROOT / 'm2_sharedraw_phase3'
P2_DIR = ROOT / 'm2_sharedraw_phase2'
P1_DIR = ROOT / 'upstream_ranking_phase1'
BC_DIR = ROOT / 'b10_decoder_compatibility'
S3X = ROOT / 's3x_all_matrix'
AUDIT = ROOT / 's3x_all_matrix_audit'

sys.path.insert(0, str(S3X))
sys.path.insert(0, str(AUDIT))
sys.path.insert(0, str(P2_DIR))
sys.path.insert(0, str(BC_DIR))

import core as c
import stats as st
from stage1_train_valid_screen import ALL_CELLS, PROTO_FOR_CELL, load_p0_m1_m2_valid

_spec_bc = importlib.util.spec_from_file_location('bc_stageA', BC_DIR / 'stageA_valid_and_lock.py')
_bc_mod = importlib.util.module_from_spec(_spec_bc)
_spec_bc.loader.exec_module(_bc_mod)
load_c0_split = _bc_mod.load_c0_split
load_archived_m2_valid = _bc_mod.load_archived_m2_valid

SEEDS = (1, 2, 3)
ALPHA_GRID = [round(i / 100.0, 2) for i in range(51)]
SENS_ALPHAS = (0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30)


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


def apply_native_alpha(p_fused: np.ndarray, prior: np.ndarray, alpha: float) -> np.ndarray:
    """Native-K (@0.25) + Prior-Adjusted Top-K (ZERO D1 dependency!)."""
    k_nat = (p_fused > 0.25).sum(axis=-1)
    if alpha == 0.0:
        return p_fused > 0.25
    adj = st.logit(p_fused) - float(alpha) * prior
    b = st.rank(adj, k_nat)
    assert np.array_equal(b.sum(axis=-1), k_nat)
    return b


def fit_postrerank_budget_threshold_2d(p_2d: np.ndarray, adj_2d: np.ndarray, y_2d: np.ndarray, budget: int, mode: str):
    """STRICT Post-Rerank Validation Budget Threshold Finder on [N, L].
    Threshold t on raw probability p_2d determines per-sample cardinality K_i(t) = sum_l I(p_i,l > t);
    then final prediction is TopK(adj_2d, K_i(t)) (exact same prior-reranked decoding!).
    Sweeps descending raw p_2d tie groups: each event increases K_i by 1, adding the next highest-adj_2d label of sample i!
    Strictly handles ties and discrete unreachability (never exceeds budget).
    """
    N, L = p_2d.shape
    # Pre-sort each sample's labels by adj_2d descending (exact stable order matching st.rank!)
    adj_order = np.argsort(-adj_2d, axis=-1, kind='stable')  # [N, L]
    y_by_rank = np.take_along_axis(y_2d, adj_order, axis=-1).astype(np.int32)  # [N, L]

    # Sweep raw p_2d descending; grouping exact ties so a threshold cannot split equal probabilities
    scores = p_2d.ravel().astype(np.float64)
    sample_idx = np.repeat(np.arange(N, dtype=np.int32), L)
    order = np.argsort(-scores, kind='stable')
    s_ord = scores[order]
    n_ord = sample_idx[order]
    tie_ends = np.flatnonzero(np.r_[s_ord[:-1] != s_ord[1:], True])

    k_cur = np.zeros(N, dtype=np.int64)
    tp_cur = np.zeros(N, dtype=np.int64)
    cur_cost = 0
    costs = np.empty(len(tie_ends), dtype=np.int64)
    prev = 0

    for gi, end in enumerate(tie_ends):
        for pos in range(prev, end + 1):
            si = n_ord[pos]
            rk = k_cur[si]  # 0-indexed next label to be added under prior-reranked order!
            yi = y_by_rank[si, rk]
            if mode == 'FP':
                if yi == 0:
                    cur_cost += 1
            elif mode == 'FalsePairs':
                if yi == 1:
                    cur_cost += (rk - tp_cur[si])
                    tp_cur[si] += 1
                else:
                    cur_cost += rk
            else:
                raise ValueError(mode)
            k_cur[si] = rk + 1
        costs[gi] = cur_cost
        prev = end + 1

    ok = np.flatnonzero(costs <= budget)
    if len(ok) == 0:
        return float(s_ord[0] + 1.0), 0
    last_g = int(ok[-1])
    end_pos = int(tie_ends[last_g])
    achieved = int(costs[last_g])
    if end_pos + 1 >= len(s_ord):
        return float(s_ord[-1] - 1e-6), achieved
    return float(0.5 * (s_ord[end_pos] + s_ord[end_pos + 1])), achieved


def fit_postrerank_thresholds_4d(p_4d, prior, alpha, y_2d, budgets_2d, mode):
    S, C = p_4d.shape[:2]
    adj_4d = p_4d if alpha == 0.0 else (st.logit(p_4d) - float(alpha) * prior)
    ths = np.zeros((S, C), dtype=np.float64)
    ach = np.zeros((S, C), dtype=np.int64)
    for s in range(S):
        for ci in range(C):
            t, a_c = fit_postrerank_budget_threshold_2d(p_4d[s, ci], adj_4d[s, ci], y_2d, int(budgets_2d[s, ci]), mode)
            ths[s, ci] = t
            ach[s, ci] = a_c
    # Direct verification against exact st.rank decoding
    k_chk = (p_4d > ths[:, :, None, None]).sum(axis=-1)
    b_chk = (p_4d > ths[:, :, None, None]) if alpha == 0.0 else st.rank(adj_4d, k_chk)
    if mode == 'FP':
        actual = (b_chk & (y_2d == 0)).sum(axis=(-1, -2))
    else:
        t_c = (b_chk & (y_2d == 1)).sum(axis=-1)
        actual = (k_chk * (k_chk - 1) // 2 - t_c * (t_c - 1) // 2).sum(axis=-1)
    assert np.array_equal(actual, ach), f'Post-rerank sweep verification mismatch! {actual} vs {ach}'
    assert (actual <= budgets_2d).all(), 'Post-rerank budget exceeded on valid!'
    return ths, ach


def select_global_alpha(cell_list, sweep_grid):
    """Select single global alpha maximizing mean Macro over cell_list subject to:
    mean Micro >= mean N0 - 0.05 AND every cell Micro >= cell N0 - 0.10.
    """
    best_a, best_ma = 0.0, -1e9
    for a in ALPHA_GRID:
        dmis = [sweep_grid[(c_, a)]['Micro'] - sweep_grid[(c_, 0.0)]['Micro'] for c_ in cell_list]
        mas = [sweep_grid[(c_, a)]['Macro'] for c_ in cell_list]
        if (np.mean(dmis) >= -0.05) and all(d >= -0.10 for d in dmis):
            ma_m = float(np.mean(mas))
            if ma_m > best_ma + 1e-12:
                best_ma = ma_m
                best_a = a
    return best_a


def main():
    t0 = time.time()
    assert not (DIR / 'LOCK.json').exists(), 'LOCK.json already exists!'
    print('=== Stage A: Validation-Only Native-K Calibration, Sensitivity, Post-Rerank Budgets & LOCK ===', flush=True)

    p3_cfgs = json.loads((P3_DIR / 'calibration_configs.json').read_text())
    bc_cfgs = json.loads((BC_DIR / 'valid_configs.json').read_text())

    # Cache validation fused probs & ground truth
    p_b10_va = {}
    p_p0_va = {}
    p_c0_va = {}
    p_c0b10_va = {}
    y_va_map = {}
    prior_map = {}
    p0_d2_va_metrics = {}
    dep_audit_rows = []
    sweep_grid = {}  # (cell, alpha) -> metrics dict

    for cell in ALL_CELLS:
        proto = PROTO_FOR_CELL[cell]
        y_va = np.load(P2_DIR / 'cache_tv' / f'{proto}_valid.npz')['y'].astype(int)
        y_va_map[cell] = y_va
        p0d = load_p0_m1_m2_valid(cell)
        prior = p0d['prior']
        prior_map[cell] = prior

        # P0 fused & D2 valid metrics
        cfg_p0 = p3_cfgs[cell]['A0_P0']
        _, pf_p0 = st.fuse((p0d['core'], p0d['knn'], p0d['ctx_p0']), cfg_p0['lam'], cfg_p0['w'])
        p_p0_va[cell] = pf_p0
        cuts_p0 = np.asarray(cfg_p0['cuts'], dtype=np.float64)[:, :, None, None]
        b_p0_d2 = st.rank(st.logit(pf_p0) - float(cfg_p0['alpha']) * prior, (pf_p0 > cuts_p0).sum(-1))
        p0_d2_va_metrics[cell] = c.calc_metrics(b_p0_d2, y_va, pf_p0)

        # C0 & C0+B10 fused
        c0_va = load_c0_split(cell, 'valid', y_va)
        p_c0_va[cell] = c0_va
        b10_m2_va = load_archived_m2_valid(proto, 'B10', p0d['ctx_p0'])
        cfg_c0b10 = bc_cfgs['c0_b10'][cell]
        w_c0 = np.array(cfg_c0b10['w'], dtype=np.float32)[:, None, None, None]
        p_c0b10_va[cell] = (1.0 - w_c0) * c0_va + w_c0 * b10_m2_va

        # B10 fused (ONLY uses archived lam & w; NO D1 cuts read for N2-N5!)
        cfg_b10 = p3_cfgs[cell]['B10']
        _, pf_b10 = st.fuse((p0d['core'], p0d['knn'], b10_m2_va), cfg_b10['lam'], cfg_b10['w'])
        p_b10_va[cell] = pf_b10

        # Full alpha sweep 0.00..0.50 under Native-K (ZERO D1 access!)
        for a in ALPHA_GRID:
            b_a = apply_native_alpha(pf_b10, prior, a)
            m_a = c.calc_metrics(b_a, y_va, None)
            sweep_grid[(cell, a)] = m_a

        # Stage 0 dependency audit for N1 (archived D2 alpha)
        d2_alpha = float(cfg_b10['alpha'])
        m_n0 = sweep_grid[(cell, 0.0)]
        m_n1 = sweep_grid[(cell, round(d2_alpha, 2))]
        dmi_n1 = m_n1['Micro'] - m_n0['Micro']
        dep_audit_rows.append(dict(
            cell=cell, archived_D2_alpha=d2_alpha,
            valid_Micro_N0=round(m_n0['Micro'], 4), valid_Micro_N1=round(m_n1['Micro'], 4),
            valid_dMicro_N1_vs_N0=round(dmi_n1, 4),
            satisfies_native_Micro_minus_010=bool(dmi_n1 >= -0.10),
            satisfies_native_Micro_minus_005=bool(dmi_n1 >= -0.05),
            satisfies_native_Micro_ge_0=bool(dmi_n1 >= 0.0),
        ))

    # Stage 1: Fit N2, N3, N4 per-cell and N5 global alpha strictly on validation
    alphas_by_arm = {'N0': {}, 'N1': {}, 'N2': {}, 'N3': {}, 'N4': {}, 'N5': {}}
    sel_detail_rows = []
    for cell in ALL_CELLS:
        alphas_by_arm['N0'][cell] = 0.0
        alphas_by_arm['N1'][cell] = round(float(p3_cfgs[cell]['B10']['alpha']), 2)
        m0 = sweep_grid[(cell, 0.0)]

        for arm, tol in (('N2', -0.10), ('N3', 0.0), ('N4', -0.05)):
            best_a, best_ma = 0.0, -1e9
            for a in ALPHA_GRID:
                m = sweep_grid[(cell, a)]
                if m['Micro'] >= m0['Micro'] + tol - 1e-12:
                    if m['Macro'] > best_ma + 1e-12:
                        best_ma = m['Macro']
                        best_a = a
            alphas_by_arm[arm][cell] = best_a

    global_alpha_n5 = select_global_alpha(ALL_CELLS, sweep_grid)
    for cell in ALL_CELLS:
        alphas_by_arm['N5'][cell] = global_alpha_n5

    # Record alpha_selection_details.csv & valid_native_calibration.csv
    valid_cal_rows = []
    for cell in ALL_CELLS:
        m0 = sweep_grid[(cell, 0.0)]
        mp0 = p0_d2_va_metrics[cell]
        for arm in ('N0', 'N1', 'N2', 'N3', 'N4', 'N5'):
            a = alphas_by_arm[arm][cell]
            m = sweep_grid[(cell, a)]
            sel_detail_rows.append(dict(
                cell=cell, arm=arm, alpha=a,
                valid_Micro=m['Micro'], valid_Macro=m['Macro'], valid_Multi=m['Multi'],
                valid_TruePairs=m['TruePairs'], valid_FalsePairs=m['FalsePairs'],
                dMicro_vs_N0=m['Micro'] - m0['Micro'], dMacro_vs_N0=m['Macro'] - m0['Macro'],
            ))
            valid_cal_rows.append(dict(
                cell=cell, proto=PROTO_FOR_CELL[cell], arm=arm, alpha=a,
                **m,
                dMicro_vs_P0D2=m['Micro'] - mp0['Micro'],
                dMacro_vs_P0D2=m['Macro'] - mp0['Macro'],
                dMulti_vs_P0D2=m['Multi'] - mp0['Multi'],
                dTP_rel_vs_P0D2=100.0 * (m['TruePairs'] - mp0['TruePairs']) / max(1e-9, mp0['TruePairs']),
                dFP_vs_P0D2=m['FalsePairs'] - mp0['FalsePairs'],
                dMicro_vs_N1=m['Micro'] - sweep_grid[(cell, alphas_by_arm['N1'][cell])]['Micro'],
                dMacro_vs_N1=m['Macro'] - sweep_grid[(cell, alphas_by_arm['N1'][cell])]['Macro'],
                dMulti_vs_N1=m['Multi'] - sweep_grid[(cell, alphas_by_arm['N1'][cell])]['Multi'],
                dTP_rel_vs_N1=100.0 * (m['TruePairs'] - sweep_grid[(cell, alphas_by_arm['N1'][cell])]['TruePairs']) / max(1e-9, sweep_grid[(cell, alphas_by_arm['N1'][cell])]['TruePairs']),
                dFP_rel_vs_N1=100.0 * (m['FalsePairs'] - sweep_grid[(cell, alphas_by_arm['N1'][cell])]['FalsePairs']) / max(1e-9, sweep_grid[(cell, alphas_by_arm['N1'][cell])]['FalsePairs']),
            ))

    # Leave-One-Cell-Out, Leave-One-Backbone-Out, Leave-One-Protocol-Out for N5
    loco_rows, lobo_rows, lopo_rows = [], [], []
    for held in ALL_CELLS:
        tr_cells = [x for x in ALL_CELLS if x != held]
        a_cv = select_global_alpha(tr_cells, sweep_grid)
        m_cv = sweep_grid[(held, a_cv)]
        m_n0 = sweep_grid[(held, 0.0)]
        m_n2 = sweep_grid[(held, alphas_by_arm['N2'][held])]
        loco_rows.append(dict(
            held_out_cell=held, fitted_alpha=a_cv,
            Micro=m_cv['Micro'], Macro=m_cv['Macro'], Multi=m_cv['Multi'],
            TruePairs=m_cv['TruePairs'], FalsePairs=m_cv['FalsePairs'],
            dMicro_vs_N0=m_cv['Micro'] - m_n0['Micro'], dMacro_vs_N0=m_cv['Macro'] - m_n0['Macro'],
            dMacro_vs_N2=m_cv['Macro'] - m_n2['Macro'],
        ))
    for bb in ('carat', 'lddu', 'tailor'):
        tr_cells = [x for x in ALL_CELLS if not x.endswith(bb)]
        te_cells = [x for x in ALL_CELLS if x.endswith(bb)]
        a_cv = select_global_alpha(tr_cells, sweep_grid)
        for held in te_cells:
            m_cv = sweep_grid[(held, a_cv)]
            m_n0 = sweep_grid[(held, 0.0)]
            m_n2 = sweep_grid[(held, alphas_by_arm['N2'][held])]
            lobo_rows.append(dict(
                held_out_backbone=bb, cell=held, fitted_alpha=a_cv,
                Micro=m_cv['Micro'], Macro=m_cv['Macro'], Multi=m_cv['Multi'],
                dMicro_vs_N0=m_cv['Micro'] - m_n0['Micro'], dMacro_vs_N0=m_cv['Macro'] - m_n0['Macro'],
                dMacro_vs_N2=m_cv['Macro'] - m_n2['Macro'],
            ))
    for pr in ('MOSEI_U', 'MOSEI_A', 'M3ED'):
        tr_cells = [x for x in ALL_CELLS if PROTO_FOR_CELL[x] != pr]
        te_cells = [x for x in ALL_CELLS if PROTO_FOR_CELL[x] == pr]
        a_cv = select_global_alpha(tr_cells, sweep_grid)
        for held in te_cells:
            m_cv = sweep_grid[(held, a_cv)]
            m_n0 = sweep_grid[(held, 0.0)]
            m_n2 = sweep_grid[(held, alphas_by_arm['N2'][held])]
            lopo_rows.append(dict(
                held_out_protocol=pr, cell=held, fitted_alpha=a_cv,
                Micro=m_cv['Micro'], Macro=m_cv['Macro'], Multi=m_cv['Multi'],
                dMicro_vs_N0=m_cv['Micro'] - m_n0['Micro'], dMacro_vs_N0=m_cv['Macro'] - m_n0['Macro'],
                dMacro_vs_N2=m_cv['Macro'] - m_n2['Macro'],
            ))

    # Stage 2: Fixed alpha sensitivity (0.00..0.30 step 0.05) on validation
    sens_rows = []
    for a in SENS_ALPHAS:
        for cell in ALL_CELLS:
            m = sweep_grid[(cell, a)]
            b_a = apply_native_alpha(p_b10_va[cell], prior_map[cell], a)
            k = b_a.sum(-1).astype(np.float64)
            tp = (b_a & (y_va_map[cell] == 1)).sum(-1).astype(np.float64)
            pp = (tp * (tp - 1.0) / 2.0).sum(-1)
            pred_p = (k * (k - 1.0) / 2.0).sum(-1)
            kt = y_va_map[cell].sum(-1)
            gold_p = max(1.0, float((kt * (kt - 1) // 2).sum()))
            sens_rows.append(dict(
                cell=cell, proto=PROTO_FOR_CELL[cell], alpha=a,
                Micro=m['Micro'], Macro=m['Macro'], Multi=m['Multi'],
                TruePairs=m['TruePairs'], FalsePairs=m['FalsePairs'],
                PairPrecision=float((100.0 * pp / np.clip(pred_p, 1.0, None)).mean()),
                PairRecall=float(100.0 * pp.mean() / gold_p),
            ))

    # Stage 3: Pre-locked validation selection among {N3, N4, N5}
    print('\n=== Stage 1 & 3: Validation Summary for N0..N5 (ALL-9 Mean) ===')
    arm_val_summary = []
    for arm in ('N0', 'N1', 'N2', 'N3', 'N4', 'N5'):
        sub = [r for r in valid_cal_rows if r['arm'] == arm]
        l1_pass = sum(1 for r in sub if r['dMicro_vs_P0D2'] > 0 and r['dMacro_vs_P0D2'] > 0 and r['dMulti_vs_P0D2'] >= 0 and r['dFP_vs_P0D2'] < 0 and r['dTP_rel_vs_P0D2'] >= -1.0)
        l2_pass = sum(1 for r in sub if r['dMicro_vs_N1'] >= 0 and r['dMacro_vs_N1'] >= -0.10 and r['dMulti_vs_N1'] >= -0.10 and r['dTP_rel_vs_N1'] >= -1.0 and r['dFP_rel_vs_N1'] <= 0.5)
        mi_m = float(np.mean([r['Micro'] for r in sub]))
        ma_m = float(np.mean([r['Macro'] for r in sub]))
        mu_m = float(np.mean([r['Multi'] for r in sub]))
        tp_m = float(np.mean([r['TruePairs'] for r in sub]))
        fp_m = float(np.mean([r['FalsePairs'] for r in sub]))
        dmi_n0 = float(np.mean([r['Micro'] - sweep_grid[(r['cell'], 0.0)]['Micro'] for r in sub]))
        dmi_n1 = float(np.mean([r['dMicro_vs_N1'] for r in sub]))
        dma_n1 = float(np.mean([r['dMacro_vs_N1'] for r in sub]))
        info = dict(
            arm=arm, alphas=[alphas_by_arm[arm][c_] for c_ in ALL_CELLS],
            mean_Micro=mi_m, mean_Macro=ma_m, mean_Multi=mu_m,
            mean_TruePairs=tp_m, mean_FalsePairs=fp_m,
            dMicro_vs_N0=dmi_n0, dMicro_vs_N1=dmi_n1, dMacro_vs_N1=dma_n1,
            layer1_pass_vs_P0D2=l1_pass, layer2_pass_vs_B10R3=l2_pass,
        )
        arm_val_summary.append(info)
        print(f"  {arm} | Mi={mi_m:.3f} (vsN0:{dmi_n0:+.3f}) Ma={ma_m:.3f} (vsN1:{dma_n1:+.3f}) Mu={mu_m:.3f} "
              f"TP={tp_m:.1f} FP={fp_m:.1f} | L1={l1_pass}/9 L2={l2_pass}/9 | alphas={info['alphas']}", flush=True)

    # Select at most 1 extra simplified candidate from {N3, N4, N5}:
    # Rank by (layer1_pass, layer2_pass, is_N5_simpler, mean_Macro)
    extra_pool = [x for x in arm_val_summary if x['arm'] in ('N3', 'N4', 'N5')]
    extra_pool.sort(key=lambda x: (x['layer1_pass_vs_P0D2'], x['layer2_pass_vs_B10R3'], int(x['arm'] == 'N5'), x['mean_Macro']), reverse=True)
    selected_extra = extra_pool[0]['arm']
    locked_test_arms = ['N0', 'N1', 'N2'] + ([selected_extra] if selected_extra not in ('N0', 'N1', 'N2') else [])
    print(f"\n  [Pre-Locked Validation Selection] Selected extra simplified candidate: {selected_extra} (N5 global alpha={global_alpha_n5:.2f})", flush=True)
    print(f"  [Locked Test Arms] {locked_test_arms}", flush=True)

    # Stage 5 (Validation Side):
    # (a) Audit pre-rerank vs post-rerank valid budget of historical b10_decoder_compatibility thresholds
    # (b) Fit STRICT post-rerank validation thresholds for C0, P0, C0+B10, B10(D0/N0), B10+R3(N1), B10+N2, B10+selected_extra
    valid_budget_audit_rows = []
    postrerank_fp_ths = {}
    postrerank_fpair_ths = {}
    valid_budgets_ref = {}

    for cell in ALL_CELLS:
        y_va = y_va_map[cell]
        prior = prior_map[cell]
        c0_va = p_c0_va[cell]
        b_c0 = c0_va > 0.25
        fp_b = (b_c0 & (y_va == 0)).sum(axis=(-1, -2)).astype(np.int64)
        k_c0 = b_c0.sum(-1)
        tp_c0 = (b_c0 & (y_va == 1)).sum(-1)
        fpair_b = (k_c0 * (k_c0 - 1) // 2 - tp_c0 * (tp_c0 - 1) // 2).sum(-1).astype(np.int64)
        valid_budgets_ref[cell] = dict(fp_mean=float(fp_b.mean()), fpair_mean=float(fpair_b.mean()))

        # (a) Audit old pre-rerank thresholds on validation
        for bmode, th_src, b_tgt in [
            ('Equal_FP', bc_cfgs['equal_fp_thresholds'][cell], fp_b),
            ('Equal_FalsePairs', bc_cfgs['equal_falsepairs_thresholds'][cell], fpair_b),
        ]:
            for mname, p_src, al_val in [
                ('P0', p_p0_va[cell], float(p3_cfgs[cell]['A0_P0']['alpha'])),
                ('C0_B10', p_c0b10_va[cell], float(bc_cfgs['c0_b10'][cell]['alpha'])),
                ('B10', p_b10_va[cell], float(p3_cfgs[cell]['B10']['alpha'])),
            ]:
                th = np.asarray(th_src[mname], dtype=np.float64)[:, :, None, None]
                b_pre = p_src > th
                b_post = st.rank(st.logit(p_src) - al_val * prior, b_pre.sum(-1))
                def cost_of(bm):
                    if bmode == 'Equal_FP':
                        return float((bm & (y_va == 0)).sum((-1, -2)).mean())
                    kk = bm.sum(-1); tt = (bm & (y_va == 1)).sum(-1)
                    return float((kk * (kk - 1) // 2 - tt * (tt - 1) // 2).sum(-1).mean())
                c_pre, c_post = cost_of(b_pre), cost_of(b_post)
                valid_budget_audit_rows.append(dict(
                    cell=cell, budget_mode=bmode, model=mname,
                    target_C0_valid=float(b_tgt.mean()),
                    pre_rerank_valid=c_pre, pre_dev=c_pre - float(b_tgt.mean()),
                    post_rerank_valid=c_post, post_dev=c_post - float(b_tgt.mean()),
                    rerank_shift=c_post - c_pre,
                ))

        # (b) Fit STRICT post-rerank thresholds on validation
        postrerank_fp_ths[cell] = {}
        postrerank_fpair_ths[cell] = {}
        budget_models = [
            ('C0', c0_va, 0.0),
            ('P0', p_p0_va[cell], float(p3_cfgs[cell]['A0_P0']['alpha'])),
            ('C0_B10', p_c0b10_va[cell], float(bc_cfgs['c0_b10'][cell]['alpha'])),
            ('B10_N0', p_b10_va[cell], 0.0),
            ('B10_N1', p_b10_va[cell], alphas_by_arm['N1'][cell]),
            ('B10_N2', p_b10_va[cell], alphas_by_arm['N2'][cell]),
        ]
        if selected_extra not in ('N0', 'N1', 'N2'):
            budget_models.append((f'B10_{selected_extra}', p_b10_va[cell], alphas_by_arm[selected_extra][cell]))

        for mname, p_src, al_val in budget_models:
            th_fp, ach_fp = fit_postrerank_thresholds_4d(p_src, prior, al_val, y_va, fp_b, 'FP')
            th_fp2, ach_fp2 = fit_postrerank_thresholds_4d(p_src, prior, al_val, y_va, fpair_b, 'FalsePairs')
            postrerank_fp_ths[cell][mname] = dict(th=th_fp.tolist(), valid_achieved_mean=float(ach_fp.mean()), alpha=al_val)
            postrerank_fpair_ths[cell][mname] = dict(th=th_fp2.tolist(), valid_achieved_mean=float(ach_fp2.mean()), alpha=al_val)

    write_csv(DIR / 'valid_native_calibration.csv', valid_cal_rows)
    write_csv(DIR / 'alpha_sensitivity.csv', sens_rows)
    write_csv(DIR / 'alpha_selection_details.csv', sel_detail_rows)
    write_csv(DIR / 'leave_one_cell_out.csv', loco_rows)
    write_csv(DIR / 'leave_one_backbone_out.csv', lobo_rows)
    write_csv(DIR / 'leave_one_protocol_out.csv', lopo_rows)
    write_csv(DIR / 'equal_budget_valid_audit.csv', valid_budget_audit_rows)

    val_sel_obj = dict(
        global_alpha_N5=global_alpha_n5,
        selected_extra_candidate=selected_extra,
        locked_test_arms=locked_test_arms,
        alphas_by_arm=alphas_by_arm,
        dependency_audit=dep_audit_rows,
        arm_validation_summary=arm_val_summary,
    )
    (DIR / 'validation_selection.json').write_text(json.dumps(val_sel_obj, indent=2) + '\n')
    (DIR / 'postrerank_budget_configs.json').write_text(json.dumps(dict(
        valid_budgets_ref=valid_budgets_ref,
        equal_fp=postrerank_fp_ths,
        equal_falsepairs=postrerank_fpair_ths,
    ), indent=2) + '\n')

    # Seal SHA256 LOCK.json covering ALL static scripts, local deps, and configs (NO .log!)
    lock_files = {}
    for dep_name, dep_path in [
        ('dep::s3x_all_matrix/core.py', S3X / 'core.py'),
        ('dep::s3x_all_matrix_audit/stats.py', AUDIT / 'stats.py'),
        ('dep::m2_sharedraw_phase3/calibration_configs.json', P3_DIR / 'calibration_configs.json'),
        ('dep::b10_decoder_compatibility/valid_configs.json', BC_DIR / 'valid_configs.json'),
    ]:
        lock_files[dep_name] = sha256_file(dep_path)

    for p in sorted(DIR.rglob('*')):
        if not p.is_file() or p.name == 'LOCK.json' or p.suffix == '.log' or '__pycache__' in p.parts:
            continue
        if p.suffix in ('.py', '.json', '.md'):
            lock_files[str(p.relative_to(DIR))] = sha256_file(p)

    lock_obj = dict(
        timestamp=time.strftime('%Y-%m-%d %H:%M:%S'),
        type='b10_native_calibration_pre_test_lock',
        n_files=len(lock_files),
        files=lock_files,
    )
    (DIR / 'LOCK.json').write_text(json.dumps(lock_obj, indent=2) + '\n')
    print(f"\n[LOCKED] Sealed LOCK.json ({len(lock_files)} files, SHA256={sha256_file(DIR / 'LOCK.json')[:16]}...) in {time.time() - t0:.1f}s!", flush=True)


if __name__ == '__main__':
    main()
