"""Stage B (Locked Test Evaluation, Swap Analysis, Strict Post-Rerank Budgets & Holm-Bonferroni):
- Verifies 100% of LOCK.json SHA256 entries with ZERO skips BEFORE reading any test split!
- Stage 0 reproduction of P0+D2, B10+D0, B10+D2, B10+R3, C0+B10+R3.
- Stage 4: Evaluates ONLY locked test arms (N0, N1, N2 + selected_extra) with full per-sample K assertions
           and exact label-swap / class / single-vs-multi decomposition.
- Stage 5: Evaluates strict post-rerank Equal-FP & Equal-FalsePairs budgets on test (zero refitting!).
- Stage 6: 2,000-resample synchronized paired Bootstrap (STRICTLY [1:]), independent pure-NumPy cross-check,
           and REAL two-sided bootstrap p-values + Holm-Bonferroni correction -> holm_correction.csv.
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
BC_DIR = ROOT / 'b10_decoder_compatibility'
S3X = ROOT / 's3x_all_matrix'
AUDIT = ROOT / 's3x_all_matrix_audit'

sys.path.insert(0, str(S3X))
sys.path.insert(0, str(AUDIT))
sys.path.insert(0, str(P2_DIR))
sys.path.insert(0, str(P3_DIR))
sys.path.insert(0, str(BC_DIR))
sys.path.insert(0, str(DIR))

import core as c
import stats as st
from stageA_valid_and_lock import ALL_CELLS, PROTO_FOR_CELL, SEEDS, apply_native_alpha, write_csv, sha256_file
from partA_cardinality_moments import compute_moment_stats

_spec_p2 = importlib.util.spec_from_file_location('p2_eval_mod', P2_DIR / 'stage2_eval_locked_test.py')
_p2_mod = importlib.util.module_from_spec(_spec_p2)
_spec_p2.loader.exec_module(_p2_mod)
load_p0_m1_m2_test = _p2_mod.load_p0_m1_m2_test
full_metrics_with_fn = _p2_mod.full_metrics_with_fn
LABELS_MOSEI = _p2_mod.LABELS_MOSEI
LABELS_M3ED = _p2_mod.LABELS_M3ED

_spec_bc = importlib.util.spec_from_file_location('bc_stageA', BC_DIR / 'stageA_valid_and_lock.py')
_bc_mod = importlib.util.module_from_spec(_spec_bc)
_spec_bc.loader.exec_module(_bc_mod)
load_c0_split = _bc_mod.load_c0_split

def independent_bootstrap_verify(b_new_by_cell, b_ref_by_cell, y_by_proto, g_by_proto):
    """Completely independent pure-NumPy 2,000-resample bootstrap (NO st.boot call) to cross-check ALL-9."""
    def draw_w(g):
        _, idx = np.unique(g, return_inverse=True)
        G = int(idx.max()) + 1
        r = np.random.default_rng(126)
        ws = np.stack([np.bincount(i, minlength=G) for i in r.integers(G, size=(2000, G))]).astype(np.float64)
        return idx, ws

    idx_mo, w_mo = draw_w(g_by_proto['MOSEI_U'])
    idx_m3, w_m3 = draw_w(g_by_proto['M3ED'])

    diffs_mi, diffs_ma, diffs_tp, diffs_fp = [], [], [], []
    for cell in ALL_CELLS:
        proto = PROTO_FOR_CELL[cell]
        y = y_by_proto[proto]
        idx, ws = (idx_m3, w_m3) if proto == 'M3ED' else (idx_mo, w_mo)
        G = ws.shape[1]

        def boot_cell(b):
            tp = (b & (y == 1)).astype(np.float64)
            pr = b.astype(np.float64)
            k = b.sum(axis=-1).astype(np.float64)
            t = (b & (y == 1)).sum(axis=-1).astype(np.float64)
            tpair = t * (t - 1.0) / 2.0
            fpair = k * (k - 1.0) / 2.0 - tpair
            tp_g = np.zeros((G, 3, 6, y.shape[1]))
            pr_g = np.zeros((G, 3, 6, y.shape[1]))
            y_g = np.zeros((G, y.shape[1]))
            tpair_g = np.zeros((G, 3, 6))
            fpair_g = np.zeros((G, 3, 6))
            np.add.at(tp_g, idx, tp.transpose(2, 0, 1, 3))
            np.add.at(pr_g, idx, pr.transpose(2, 0, 1, 3))
            np.add.at(y_g, idx, y.astype(np.float64))
            np.add.at(tpair_g, idx, tpair.transpose(2, 0, 1))
            np.add.at(fpair_g, idx, fpair.transpose(2, 0, 1))

            tp_b = np.einsum('bg,gscl->bscl', ws, tp_g)
            den_b = np.einsum('bg,gscl->bscl', ws, pr_g) + (ws @ y_g)[:, None, None, :]
            mi_b = (200.0 * tp_b.sum(-1) / np.clip(den_b.sum(-1), 1.0, None)).mean(axis=(1, 2))
            ma_b = (200.0 * tp_b / np.clip(den_b, 1.0, None)).mean(axis=(1, 2, 3))
            tpair_b = np.einsum('bg,gsc->bsc', ws, tpair_g).mean(axis=(1, 2))
            fpair_b = np.einsum('bg,gsc->bsc', ws, fpair_g).mean(axis=(1, 2))
            return mi_b, ma_b, tpair_b, fpair_b

        n_mi, n_ma, n_tp, n_fp = boot_cell(b_new_by_cell[cell])
        r_mi, r_ma, r_tp, r_fp = boot_cell(b_ref_by_cell[cell])
        diffs_mi.append(n_mi - r_mi)
        diffs_ma.append(n_ma - r_ma)
        diffs_tp.append(n_tp - r_tp)
        diffs_fp.append(n_fp - r_fp)

    out = {}
    for k, arr_list in (('Micro', diffs_mi), ('Macro', diffs_ma), ('TruePairs', diffs_tp), ('FalsePairs', diffs_fp)):
        d = np.mean(arr_list, axis=0)
        assert d.shape == (2000,)
        lo, hi = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
        out[k] = dict(lo=lo, hi=hi, sd=float(np.std(d, ddof=1)))
    return out

_spec_aud = importlib.util.spec_from_file_location('aud_mod', ROOT / 'm2_phase3_statistical_audit/run_statistical_audit.py')
_aud_mod = importlib.util.module_from_spec(_spec_aud)
_spec_aud.loader.exec_module(_aud_mod)
boot_extended_11 = _aud_mod.boot_extended_11
load_archived_m2_split = _aud_mod.load_archived_m2_split

METRICS_MAIN = ('Micro', 'Macro', 'mAP', 'Multi', 'TruePairs', 'FalsePairs', 'PairPrec', 'PairRec', 'MeanPredK', 'VarPredK')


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
        assert actual == expected, f'LOCK mismatch for {key}'
        verified += 1
    assert verified == len(files) and verified > 0
    print(f'[LOCK VERIFIED] {verified}/{len(files)} files passed SHA256 check with ZERO skips!', flush=True)


def summarize_with_pvalue(v_new: np.ndarray, v_ref: np.ndarray, allow_zero_var=False):
    assert v_new.shape == (2001,) and v_ref.shape == (2001,)
    diff = v_new - v_ref
    pt = float(diff[0])
    reps = diff[1:]
    assert len(reps) == 2000
    sd = float(np.std(reps, ddof=1))
    if not allow_zero_var and abs(pt) > 1e-12:
        assert sd > 1e-12
    lo, hi = float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))
    sig = bool(lo > 0.0 or hi < 0.0)
    # Exact two-sided bootstrap p-value with +1 continuity correction
    B = len(reps)
    p_le = (1.0 + float(np.sum(reps <= 0.0))) / (B + 1.0)
    p_ge = (1.0 + float(np.sum(reps >= 0.0))) / (B + 1.0)
    pval = min(1.0, 2.0 * min(p_le, p_ge))
    return dict(
        val_new=float(v_new[0]), val_ref=float(v_ref[0]),
        delta=pt, boot_std=sd, lo=lo, hi=hi, sig=sig, p_raw=pval, n_boot=B,
    )


def apply_holm_bonferroni(rows):
    """Exact step-down Holm-Bonferroni adjustment on a list of dicts containing 'p_raw'."""
    m = len(rows)
    order = np.argsort([r['p_raw'] for r in rows], kind='stable')
    p_adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank_i, idx in enumerate(order):
        val = min(1.0, (m - rank_i) * rows[idx]['p_raw'])
        running_max = max(running_max, val)
        p_adj[idx] = running_max
    out = []
    for i, r in enumerate(rows):
        r2 = dict(r)
        r2['p_holm'] = float(p_adj[i])
        r2['sig_holm_005'] = bool(p_adj[i] < 0.05)
        out.append(r2)
    return out


def main():
    t0 = time.time()
    verify_lock_strict()

    p3_cfgs = json.loads((P3_DIR / 'calibration_configs.json').read_text())
    bc_cfgs = json.loads((BC_DIR / 'valid_configs.json').read_text())
    val_sel = json.loads((DIR / 'validation_selection.json').read_text())
    bud_cfgs = json.loads((DIR / 'postrerank_budget_configs.json').read_text())

    locked_arms = val_sel['locked_test_arms']  # e.g. ['N0', 'N1', 'N2', 'N4' or 'N5']
    selected_extra = val_sel['selected_extra_candidate']
    alphas_by_arm = val_sel['alphas_by_arm']
    print(f'  Locked test arms: {locked_arms} (selected_extra={selected_extra})', flush=True)

    with (BC_DIR / 'strong_baseline_comparison.csv').open() as f:
        ref_bc = {(r['cell'], r['arm']): r for r in csv.DictReader(f)}

    mo_te = np.load(ROOT / 'mo_test.npz', allow_pickle=True)
    u_te = np.load(ROOT / 'utt_test.npz', allow_pickle=True)
    y_by_proto = {'MOSEI_U': mo_te['y'].astype(int), 'MOSEI_A': mo_te['y'].astype(int), 'M3ED': u_te['y'].astype(int)}
    g_by_proto = {'MOSEI_U': mo_te['g'], 'MOSEI_A': mo_te['g'], 'M3ED': u_te['g']}
    draw_mo = st.draw(mo_te['g'], False)
    draw_m3 = st.draw(u_te['g'], False)

    summary_rows = []
    swap_rows = []
    eq_fp_rows = []
    eq_fpair_rows = []
    boot_store = {}
    b_store = {}
    max_repro_err = 0.0

    for cell in ALL_CELLS:
        proto = PROTO_FOR_CELL[cell]
        bb = cell.split('_')[-1]
        y_te = y_by_proto[proto]
        g_draw = draw_m3 if proto == 'M3ED' else draw_mo
        core_te, knn_te, ctx_p0_te = load_p0_m1_m2_test(cell)
        c0_te = load_c0_split(cell, 'test', y_te)
        lnames = LABELS_M3ED if proto == 'M3ED' else LABELS_MOSEI

        # P0+D2
        cfg_p0 = p3_cfgs[cell]['A0_P0']
        prior = np.asarray(cfg_p0['prior'], dtype=np.float64)
        _, pf_p0 = st.fuse((core_te, knn_te, ctx_p0_te), cfg_p0['lam'], cfg_p0['w'])
        b_p0_d2 = st.rank(st.logit(pf_p0) - float(cfg_p0['alpha']) * prior, (pf_p0 > np.asarray(cfg_p0['cuts'])[:, :, None, None]).sum(-1))
        boot_store[(cell, 'P0D2')] = boot_extended_11(b_p0_d2, pf_p0, y_te, g_draw)
        b_store[(cell, 'P0D2')] = b_p0_d2

        # B10 fused & D2
        b10_m2_te = load_archived_m2_split(proto, 'B10', 'test', ctx_p0_te)
        cfg_b10 = p3_cfgs[cell]['B10']
        _, pf_b10 = st.fuse((core_te, knn_te, b10_m2_te), cfg_b10['lam'], cfg_b10['w'])
        b_b10_d2 = st.rank(st.logit(pf_b10) - float(cfg_b10['alpha']) * prior, (pf_b10 > np.asarray(cfg_b10['cuts'])[:, :, None, None]).sum(-1))
        boot_store[(cell, 'B10D2')] = boot_extended_11(b_b10_d2, pf_b10, y_te, g_draw)
        b_store[(cell, 'B10D2')] = b_b10_d2

        # C0+B10+R3
        cfg_c0b10 = bc_cfgs['c0_b10'][cell]
        w_c0 = np.array(cfg_c0b10['w'], dtype=np.float32)[:, None, None, None]
        pf_c0b10 = (1.0 - w_c0) * c0_te + w_c0 * b10_m2_te
        b_c0b10_r3 = apply_native_alpha(pf_c0b10, prior, float(cfg_c0b10['alpha']))
        boot_store[(cell, 'C0B10R3')] = boot_extended_11(b_c0b10_r3, pf_c0b10, y_te, g_draw)

        # Locked Native-K arms (N0, N1, N2 + selected_extra)
        b_nat = {}
        k_n0 = (pf_b10 > 0.25).sum(-1)
        for arm in locked_arms:
            al = float(alphas_by_arm[arm][cell])
            ba = apply_native_alpha(pf_b10, prior, al)
            assert np.array_equal(ba.sum(-1), k_n0), f'Native K violated for {cell} {arm}!'
            b_nat[arm] = ba
            b_store[(cell, arm)] = ba
            boot_store[(cell, arm)] = boot_extended_11(ba, pf_b10, y_te, g_draw)

        # Stage 0 reproduction check against b10_decoder_compatibility/strong_baseline_comparison.csv
        for lbl, bchk, pchk in [
            ('P0+D2', b_p0_d2, pf_p0),
            ('B10+D0', b_nat['N0'], pf_b10),
            ('B10+D2', b_b10_d2, pf_b10),
            ('B10+R3', b_nat['N1'], pf_b10),
            ('C0+B10+R3', b_c0b10_r3, pf_c0b10),
        ]:
            m = full_metrics_with_fn(bchk, y_te, pchk)
            rref = ref_bc[(cell, lbl)]
            for k in ('Micro', 'Macro', 'mAP', 'Multi', 'TruePairs', 'FalsePairs'):
                max_repro_err = max(max_repro_err, abs(m[k] - float(rref[k])))

        # Record locked_test_summary.csv for P0D2, B10D2, C0B10R3, and locked_arms
        for akey, bm, pf, al_val in [
            ('P0+D2', b_p0_d2, pf_p0, float(cfg_p0['alpha'])),
            ('B10+D2', b_b10_d2, pf_b10, float(cfg_b10['alpha'])),
            ('C0+B10+R3', b_c0b10_r3, pf_c0b10, float(cfg_c0b10['alpha'])),
        ] + [(f'B10+{a}', b_nat[a], pf_b10, float(alphas_by_arm[a][cell])) for a in locked_arms]:
            m = full_metrics_with_fn(bm, y_te, pf)
            mom = compute_moment_stats(bm, y_te)
            summary_rows.append(dict(
                cell=cell, proto=proto, backbone=bb, arm=akey, alpha=al_val,
                **m, PairPrec=mom['PairPrec'], PairRec=mom['PairRec'],
                MeanPredK=mom['MeanPredK'], VarPredK=mom['VarPredK'], P_K3p=mom['P_K3p'],
            ))

        # Verify identical MeanPredK, VarPredK, and raw mAP across ALL locked_arms
        ref_n0 = [r for r in summary_rows if r['cell'] == cell and r['arm'] == 'B10+N0'][0]
        for a in locked_arms[1:]:
            ra = [r for r in summary_rows if r['cell'] == cell and r['arm'] == f'B10+{a}'][0]
            assert abs(ra['MeanPredK'] - ref_n0['MeanPredK']) < 1e-12
            assert abs(ra['VarPredK'] - ref_n0['VarPredK']) < 1e-12
            assert abs(ra['mAP'] - ref_n0['mAP']) < 1e-12
            assert abs((ra['TruePairs'] - ref_n0['TruePairs']) + (ra['FalsePairs'] - ref_n0['FalsePairs'])) < 1e-9

        # Stage 4: Swap decomposition (N1, N2, selected_extra vs N0)
        b0 = b_nat['N0']
        kt = y_te.sum(-1)
        for arm in [a for a in locked_arms if a != 'N0']:
            ba = b_nat[arm]
            added = ba & (~b0)
            removed = b0 & (~ba)
            # In fixed-K, every sample that changes has equal added & removed count!
            # Good swap = added is True (y==1) & removed is False (y==0) -> net dTP = added_true - removed_true
            add_true = float((added & (y_te == 1)).sum() / 18.0)
            rem_true = float((removed & (y_te == 1)).sum() / 18.0)
            add_false = float((added & (y_te == 0)).sum() / 18.0)
            rem_false = float((removed & (y_te == 0)).sum() / 18.0)
            # Single vs Multi emotion sample TP change
            m_sing = (kt == 1)
            m_mult = (kt >= 2)
            dtp_sing = float(((ba[:, :, m_sing, :] & (y_te[m_sing] == 1)).sum() - (b0[:, :, m_sing, :] & (y_te[m_sing] == 1)).sum()) / 18.0)
            dtp_mult = float(((ba[:, :, m_mult, :] & (y_te[m_mult] == 1)).sum() - (b0[:, :, m_mult, :] & (y_te[m_mult] == 1)).sum()) / 18.0)
            # Most frequent class (Happy on MOSEI idx 0; Neutral on M3ED idx 1) vs rare classes (lowest 2 prior)
            freq_idx = 0 if proto != 'M3ED' else 1
            rare_idxs = np.argsort(prior)[:2].tolist()
            dtp_freq = float(((ba[..., freq_idx] & (y_te[:, freq_idx] == 1)).sum() - (b0[..., freq_idx] & (y_te[:, freq_idx] == 1)).sum()) / 18.0)
            dtp_rare = float(sum(((ba[..., ri] & (y_te[:, ri] == 1)).sum() - (b0[..., ri] & (y_te[:, ri] == 1)).sum()) / 18.0 for ri in rare_idxs))

            swap_rows.append(dict(
                cell=cell, proto=proto, arm=arm, alpha=float(alphas_by_arm[arm][cell]),
                swaps_per_sc=float(added.sum() / 18.0),
                added_true_per_sc=add_true, removed_true_per_sc=rem_true,
                net_dTP_labels=add_true - rem_true,
                net_dTP_single_utt=dtp_sing, net_dTP_multi_utt=dtp_mult,
                net_dTP_top_freq_cls=dtp_freq, net_dTP_bottom2_rare_cls=dtp_rare,
            ))

        # Stage 5: Strict Post-Rerank Equal-FP & Equal-FalsePairs Budget on Test (ZERO refitting!)
        b_c0_ref = c0_te > 0.25
        c0_te_fp = float((b_c0_ref & (y_te == 0)).sum((-1, -2)).mean())
        c0_te_fpair = float(compute_moment_stats(b_c0_ref, y_te)['FalsePairs'])
        val_ref = bud_cfgs['valid_budgets_ref'][cell]

        p_map_bud = {
            'C0': c0_te, 'P0': pf_p0, 'C0_B10': pf_c0b10,
            'B10_N0': pf_b10, 'B10_N1': pf_b10, 'B10_N2': pf_b10,
        }
        if selected_extra not in ('N0', 'N1', 'N2'):
            p_map_bud[f'B10_{selected_extra}'] = pf_b10

        for bmode, cfg_b, out_rows, val_tgt, te_ref in [
            ('Equal_FP_PostRerank', bud_cfgs['equal_fp'][cell], eq_fp_rows, val_ref['fp_mean'], c0_te_fp),
            ('Equal_FalsePairs_PostRerank', bud_cfgs['equal_falsepairs'][cell], eq_fpair_rows, val_ref['fpair_mean'], c0_te_fpair),
        ]:
            for mname, info_b in cfg_b.items():
                p_src = p_map_bud[mname]
                th = np.asarray(info_b['th'], dtype=np.float64)[:, :, None, None]
                al_b = float(info_b['alpha'])
                k_b = (p_src > th).sum(-1)
                b_ev = (p_src > th) if al_b == 0.0 else st.rank(st.logit(p_src) - al_b * prior, k_b)
                m = full_metrics_with_fn(b_ev, y_te, p_src)
                act = m['FP'] if 'Equal_FP_' in bmode else m['FalsePairs']
                out_rows.append(dict(
                    cell=cell, proto=proto, model=mname, alpha=al_b,
                    valid_target=val_tgt, valid_achieved=info_b['valid_achieved_mean'],
                    valid_dev=info_b['valid_achieved_mean'] - val_tgt,
                    test_C0_ref=te_ref, test_actual=act, test_dev=act - te_ref,
                    **m,
                ))

    assert max_repro_err < 1e-9, f'Stage 0 repro error: {max_repro_err}'
    print(f'[Stage 0 Reproduction] Verified 45 rows (5 baselines x 9 cells): max_abs_diff = {max_repro_err:.2e}', flush=True)

    # Stage 6: Paired & Synchronized Dataset-Grouped Bootstrap + Real Holm-Bonferroni
    extra_key = selected_extra if selected_extra not in ('N0', 'N1', 'N2') else 'N2'
    primary_list = [
        ('N2', 'P0D2', 'Primary'),
        (extra_key, 'P0D2', 'Primary'),
        ('N2', 'N1', 'Primary'),
        (extra_key, 'N1', 'Primary'),
        ('N2', 'N0', 'Primary'),
        (extra_key, 'N0', 'Primary'),
    ]
    # Deduplicate while preserving order
    seen_c = set()
    primary_contrasts = []
    for item in primary_list:
        if (item[0], item[1]) not in seen_c:
            seen_c.add((item[0], item[1]))
            primary_contrasts.append(item)

    exploratory_contrasts = [
        ('N1', 'P0D2', 'Exploratory'),
        ('N0', 'P0D2', 'Exploratory'),
        ('N1', 'N0', 'Exploratory'),
        ('N2', 'B10D2', 'Exploratory'),
        (extra_key, 'B10D2', 'Exploratory'),
        ('N2', 'C0B10R3', 'Exploratory'),
    ]
    all_contrasts = primary_contrasts + [x for x in exploratory_contrasts if (x[0], x[1]) not in seen_c]

    paired_rows = []
    for cell in ALL_CELLS:
        for an, ar, tier in all_contrasts:
            for met in METRICS_MAIN:
                info = summarize_with_pvalue(boot_store[(cell, an)][met], boot_store[(cell, ar)][met], allow_zero_var=True)
                paired_rows.append(dict(cell=cell, tier=tier, contrast=f'{an}_vs_{ar}', metric=met, **info))

    groups = [('ALL_9', ALL_CELLS), ('MOSEI_6', ALL_CELLS[:6]), ('MOSEI_U_3', ALL_CELLS[:3]), ('MOSEI_A_3', ALL_CELLS[3:6]), ('M3ED_3', ALL_CELLS[6:])]
    sync_rows = []
    for gname, clist in groups:
        for an, ar, tier in all_contrasts:
            for met in METRICS_MAIN:
                vn = np.mean([boot_store[(c_, an)][met] for c_ in clist], axis=0)
                vr = np.mean([boot_store[(c_, ar)][met] for c_ in clist], axis=0)
                info = summarize_with_pvalue(vn, vr, allow_zero_var=True)
                sync_rows.append(dict(group=gname, tier=tier, contrast=f'{an}_vs_{ar}', metric=met, **info))

    # Real Holm-Bonferroni correction on the pre-defined Primary Family (ALL_9, 5 core metrics)
    holm_family = [
        r for r in sync_rows
        if r['group'] == 'ALL_9' and r['tier'] == 'Primary' and r['metric'] in ('Micro', 'Macro', 'Multi', 'TruePairs', 'FalsePairs')
    ]
    holm_rows = apply_holm_bonferroni(holm_family)

    # Independent pure-NumPy Bootstrap cross-check on N2 vs P0D2 and extra_key vs P0D2
    indep_report = {}
    for arm_chk in sorted(set(['N2', extra_key])):
        ichk = independent_bootstrap_verify(
            {c_: b_store[(c_, arm_chk)] for c_ in ALL_CELLS},
            {c_: b_store[(c_, 'P0D2')] for c_ in ALL_CELLS},
            y_by_proto, g_by_proto,
        )
        indep_report[f'{arm_chk}_vs_P0D2'] = {}
        for k in ('Micro', 'Macro', 'TruePairs', 'FalsePairs'):
            rs = [r for r in sync_rows if r['group'] == 'ALL_9' and r['contrast'] == f'{arm_chk}_vs_P0D2' and r['metric'] == k][0]
            diff_ci = max(abs(rs['lo'] - ichk[k]['lo']), abs(rs['hi'] - ichk[k]['hi']))
            assert diff_ci < 1e-9
            indep_report[f'{arm_chk}_vs_P0D2'][k] = dict(max_ci_diff=diff_ci, ci=[round(rs['lo'], 6), round(rs['hi'], 6)])
    print('[Independent Bootstrap Cross-Check] Passed (< 1e-9) on', list(indep_report.keys()), flush=True)

    write_csv(DIR / 'locked_test_summary.csv', summary_rows)
    write_csv(DIR / 'decoder_swap_analysis.csv', swap_rows)
    write_csv(DIR / 'equal_fp_postrerank.csv', eq_fp_rows)
    write_csv(DIR / 'equal_falsepairs_postrerank.csv', eq_fpair_rows)
    write_csv(DIR / 'paired_bootstrap.csv', paired_rows)
    write_csv(DIR / 'dataset_grouped_bootstrap.csv', sync_rows)
    write_csv(DIR / 'holm_correction.csv', holm_rows)
    (DIR / 'reproduction_check.json').write_text(json.dumps(dict(
        stage0_max_abs_diff=max_repro_err,
        locked_test_arms=locked_arms,
        independent_bootstrap_crosscheck=indep_report,
    ), indent=2) + '\n')

    # Print concise highlights
    print('\n=== LOCKED TEST HIGHLIGHTS (ALL-9 Synchronized Bootstrap) ===')
    for con in [f'{a}_vs_P0D2' for a in locked_arms] + [f'{a}_vs_N0' for a in locked_arms if a != 'N0'] + [f'{a}_vs_N1' for a in locked_arms if a not in ('N0', 'N1')]:
        sub = {r['metric']: r for r in sync_rows if r['group'] == 'ALL_9' and r['contrast'] == con}
        if not sub:
            continue
        print(f"  ALL_9 {con:12s} | Mi={sub['Micro']['delta']:+.3f}{'*' if sub['Micro']['sig'] else ' '} "
              f"Ma={sub['Macro']['delta']:+.3f}{'*' if sub['Macro']['sig'] else ' '} "
              f"Mu={sub['Multi']['delta']:+.3f}{'*' if sub['Multi']['sig'] else ' '} "
              f"TP={sub['TruePairs']['delta']:+.1f}{'*' if sub['TruePairs']['sig'] else ' '} "
              f"FP={sub['FalsePairs']['delta']:+.1f}{'*' if sub['FalsePairs']['sig'] else ' '}")

    print('\n=== STRICT POST-RERANK EQUAL BUDGETS (ALL-9 Mean) ===')
    for fname, rows in (('equal_fp_postrerank.csv', eq_fp_rows), ('equal_falsepairs_postrerank.csv', eq_fpair_rows)):
        print(f'  -- {fname} --')
        for mn in sorted(set(r['model'] for r in rows)):
            sub = [r for r in rows if r['model'] == mn]
            print(f"    {mn:8s} | val_dev={np.mean([r['valid_dev'] for r in sub]):+6.2f} te_dev={np.mean([r['test_dev'] for r in sub]):+6.1f} "
                  f"| Mi={np.mean([r['Micro'] for r in sub]):.3f} Ma={np.mean([r['Macro'] for r in sub]):.3f} "
                  f"TP={np.mean([r['TruePairs'] for r in sub]):5.1f} FP_p={np.mean([r['FalsePairs'] for r in sub]):6.1f}")

    print(f'\n[DONE Stage B] All CSVs written in {time.time() - t0:.1f}s!', flush=True)


if __name__ == '__main__':
    main()
