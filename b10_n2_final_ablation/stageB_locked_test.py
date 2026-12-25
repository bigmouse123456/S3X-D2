"""Stage B: Strict Pre-Test LOCK Verification, Stage 0 Reproduction, Stage 1 2x2x2 Module Ablation,
Stage 3 History & Diff 2x2 + H4 Test Evaluation, Stage 4 Fair Budget Paired Bootstrap,
and Stage 5 Family-Wise Holm-Bonferroni, M3ED 11-Drama LODO & Independent Pure-NumPy Cross-Check.
"""
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

DIR = Path(__file__).resolve().parent
ROOT = DIR.parent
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
from h_models import DecoupledHistoryM2, build_legal_random_past_mosei, build_legal_random_past_m3ed
from stageA_train_valid_lock import (
    ALL_CELLS, PROTO_FOR_CELL, SEEDS, H_SPECS,
    sha256_file, write_csv, apply_native_alpha, boot_extended_14, summarize_boot_vec,
)

_spec_p2 = importlib.util.spec_from_file_location('p2_eval_b', P2_DIR / 'stage2_eval_locked_test.py')
_p2_mod = importlib.util.module_from_spec(_spec_p2)
_spec_p2.loader.exec_module(_p2_mod)
load_p0_m1_m2_test = _p2_mod.load_p0_m1_m2_test
load_test_protos = _p2_mod.load_test_protos

_spec_bc = importlib.util.spec_from_file_location('bc_stageA_b', BC_DIR / 'stageA_valid_and_lock.py')
_bc_mod = importlib.util.module_from_spec(_spec_bc)
_spec_bc.loader.exec_module(_bc_mod)
load_c0_split = _bc_mod.load_c0_split

_spec_aud = importlib.util.spec_from_file_location('aud_mod_b', AUD_DIR / 'run_statistical_audit.py')
_aud_mod = importlib.util.module_from_spec(_spec_aud)
_spec_aud.loader.exec_module(_aud_mod)
load_archived_m2_split = _aud_mod.load_archived_m2_split

METRICS_10 = ('Micro', 'Macro', 'mAP', 'Multi', 'TruePairs', 'FalsePairs', 'PairPrec', 'PairRec', 'MeanPredK', 'VarPredK')
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32 = False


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
        assert actual == expected, f'LOCK SHA256 mismatch for {key}'
        verified += 1
    assert verified == len(files) and verified > 0
    print(f'[LOCK VERIFIED] {verified}/{len(files)} files passed SHA256 check with ZERO skips!', flush=True)


def apply_holm_family(rows_in):
    """Apply exact step-down Holm-Bonferroni correction within a single pre-registered family."""
    m = len(rows_in)
    order = sorted(range(m), key=lambda i: float(rows_in[i]['p_raw']))
    p_holm = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, float(rows_in[idx]['p_raw']) * (m - rank))
        running_max = max(running_max, adj)
        p_holm[idx] = running_max
    out = []
    for i, r in enumerate(rows_in):
        rr = dict(r)
        rr['p_holm'] = round(p_holm[i], 6)
        rr['sig_holm_005'] = bool(p_holm[i] < 0.05)
        out.append(rr)
    return out


def independent_numpy_boot_check(b_new_by_cell, b_ref_by_cell, y_by_proto, g_by_proto):
    """Pure-NumPy 2,000-resample grouped bootstrap (ZERO st.boot calls) to cross-check ALL-9."""
    def draw_w(g):
        _, idx = np.unique(g, return_inverse=True)
        G = int(idx.max()) + 1
        r = np.random.default_rng(126)
        ws = np.stack([np.bincount(i, minlength=G) for i in r.integers(G, size=(2000, G))]).astype(np.float64)
        return idx, ws

    idx_mo, w_mo = draw_w(g_by_proto['MOSEI_U'])
    idx_m3, w_m3 = draw_w(g_by_proto['M3ED'])
    diffs = {k: [] for k in ('Micro', 'Macro', 'TruePairs', 'FalsePairs')}
    for cell in ALL_CELLS:
        proto = PROTO_FOR_CELL[cell]
        y = y_by_proto[proto]
        idx, ws = (idx_m3, w_m3) if proto == 'M3ED' else (idx_mo, w_mo)
        G = ws.shape[1]

        def boot_c(b):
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

        n_mi, n_ma, n_tp, n_fp = boot_c(b_new_by_cell[cell])
        r_mi, r_ma, r_tp, r_fp = boot_c(b_ref_by_cell[cell])
        diffs['Micro'].append(n_mi - r_mi)
        diffs['Macro'].append(n_ma - r_ma)
        diffs['TruePairs'].append(n_tp - r_tp)
        diffs['FalsePairs'].append(n_fp - r_fp)

    out = {}
    for k, arr_list in diffs.items():
        d = np.mean(arr_list, axis=0)
        out[k] = dict(lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))
    return out


def eval_h_arm_test(proto: str, proto_te, arm: str, spec: dict, nb_idx_use, nb_val_use, device):
    """Run locked 3-seed H1..H4 weights on test split."""
    fix6_masks_f = torch.stack([c.MODE_MASKS[cn] for cn in c.FIX6]).float().to(device)
    X_te = proto_te['X_te']
    n_te = len(proto_te['y'])
    nb_i = torch.tensor(nb_idx_use, dtype=torch.long, device=device)
    nb_v = torch.tensor(nb_val_use, dtype=torch.float32, device=device)
    y_tr_prior = torch.zeros(proto_te['L'], device=device)  # overwritten by state_dict buffer

    preds = []
    for seed in SEEDS:
        net = DecoupledHistoryM2(
            proto_te['dims'], proto_te['L'], y_tr_prior,
            hidden=128, use_prior=True,
            use_diff=spec['use_diff'], zero_hist=spec['zero_hist'],
            keep_diff_when_zero=spec['keep_diff_when_zero'],
        ).to(device)
        sd = torch.load(DIR / 'models' / proto / f'{arm}_s{seed}.pt', map_location=device, weights_only=True)
        net.load_state_dict(sd, strict=True)
        net.eval()
        out = []
        with torch.no_grad():
            for ci in range(6):
                m_f = fix6_masks_f[ci][None].expand(n_te, 3)
                chunks = []
                for ids in torch.arange(n_te, device=device).split(512):
                    xb = [t[ids] for t in X_te]
                    nbx = [t[nb_i[ids]] for t in X_te]
                    chunks.append(torch.sigmoid(net(xb, nbx, m_f[ids], nb_v[ids])))
                out.append(torch.cat(chunks, dim=0))
        preds.append(torch.stack(out, dim=0).cpu().numpy().astype(np.float32))
    return np.stack(preds)


def boot_fp_and_cost(b: np.ndarray, y: np.ndarray, draw_info):
    """Return length-2001 bootstrap vectors for FP (per seed-cond)."""
    idx, ws = draw_info
    G = ws.shape[1]
    fp = (b & (y == 0)).sum(axis=-1).astype(np.float64)  # [3, 6, N]
    fp_g = np.zeros((G, 3, 6))
    np.add.at(fp_g, idx, fp.transpose(2, 0, 1))
    pt = float(fp.sum() / 18.0)
    reps = np.einsum('bg,gsc->bsc', ws[1:], fp_g).mean(axis=(1, 2))
    return np.concatenate([[pt], reps])


def apply_budget_thresholds(p_te, prior, alpha, thrs_3x6):
    """Apply locked per-(seed, cond) threshold on raw p_te -> K_i(t) -> TopK(logit(p)-alpha*prior, K_i)."""
    b = np.zeros_like(p_te, dtype=bool)
    adj = (st.logit(p_te) - float(alpha) * prior) if alpha > 0.0 else None
    for si in range(3):
        for ci in range(6):
            k_i = (p_te[si, ci] > float(thrs_3x6[si][ci])).sum(axis=-1)
            if alpha == 0.0:
                b[si, ci] = p_te[si, ci] > float(thrs_3x6[si][ci])
            else:
                b[si, ci] = st.rank(adj[si, ci], k_i)
    return b


def main():
    t0 = time.time()
    verify_lock_strict()
    device = torch.device('cuda:0')

    valid_cfgs = json.loads((DIR / 'valid_all_configs.json').read_text())
    p3_cfgs = json.loads((P3_DIR / 'calibration_configs.json').read_text())
    nc_budgets = json.loads((NC_DIR / 'postrerank_budget_configs.json').read_text())

    # Load test splits (ONLY AFTER LOCK VERIFICATION!)
    mo_te = np.load(ROOT / 'mo_test.npz', allow_pickle=True)
    u_te = np.load(ROOT / 'utt_test.npz', allow_pickle=True)
    y_by_proto = {'MOSEI_U': mo_te['y'].astype(int), 'MOSEI_A': mo_te['y'].astype(int), 'M3ED': u_te['y'].astype(int)}
    g_by_proto = {'MOSEI_U': mo_te['g'], 'MOSEI_A': mo_te['g'], 'M3ED': u_te['g']}
    draw_mo = st.draw(mo_te['g'], False)
    draw_m3 = st.draw(u_te['g'], False)

    # Legal RandomPast on test + append to history_randomization_audit.csv
    r_mo_te, rv_mo_te, aud_mo_te = build_legal_random_past_mosei('test')
    r_m3_te, rv_m3_te, aud_m3_te = build_legal_random_past_m3ed('test')
    with (DIR / 'history_randomization_audit.csv').open() as f:
        existing_rand = [r for r in csv.DictReader(f) if r['split'] != 'test']
    write_csv(DIR / 'history_randomization_audit.csv', existing_rand + [aud_mo_te, aud_m3_te])
    print(f"  [RandomPast Test Audit] MOSEI eff_rand={aud_mo_te['effectively_randomizable_rate_has_hist']:.3f} chg={aud_mo_te['set_changed_rate_has_hist']:.3f} | "
          f"M3ED eff_rand={aud_m3_te['effectively_randomizable_rate_has_hist']:.3f} chg={aud_m3_te['set_changed_rate_has_hist']:.3f}", flush=True)

    # Evaluate H1..H4 locked weights on test (GPU 0, ~5s)
    test_protos = load_test_protos(device)
    nb_hist_te_by_proto = {
        'MOSEI_U': test_protos['MOSEI_U']['nb_i'].cpu().numpy(),
        'MOSEI_A': test_protos['MOSEI_A']['nb_i'].cpu().numpy(),
        'M3ED':    test_protos['M3ED']['nb_i'].cpu().numpy(),
    }
    nb_val_te_by_proto = {
        'MOSEI_U': test_protos['MOSEI_U']['nb_v'].cpu().numpy(),
        'MOSEI_A': test_protos['MOSEI_A']['nb_v'].cpu().numpy(),
        'M3ED':    test_protos['M3ED']['nb_v'].cpu().numpy(),
    }
    h_te_preds = {}
    for proto in ('MOSEI_U', 'MOSEI_A', 'M3ED'):
        h_te_preds[(proto, 'H0')] = load_archived_m2_split(proto, 'B10', 'test', None)
        for h_arm, spec in H_SPECS.items():
            if spec['random_past']:
                ni, nv = (r_m3_te, rv_m3_te) if proto == 'M3ED' else (r_mo_te, rv_mo_te)
            else:
                ni, nv = nb_hist_te_by_proto[proto], nb_val_te_by_proto[proto]
            h_te_preds[(proto, h_arm)] = eval_h_arm_test(proto, test_protos[proto], h_arm, spec, ni, nv, device)

    # =========================================================================
    # Collect per-cell test predictions & boot vectors across Stages 1, 3, 4
    # =========================================================================
    mod_sum_rows = []
    mod_boot = {}        # (cell, arm_key) -> boot_extended_14
    mod_b_store = {}     # (cell, arm_key) -> bool[3,6,N,L]

    hist_rows = []
    hist_boot = {}       # (cell, regime, h_arm) -> boot_extended_14
    hist_sub_rows = []

    eq_fp_boot = {}      # (cell, model) -> boot_extended_14 + FP
    eq_fpr_boot = {}     # (cell, model) -> boot_extended_14 + FP
    eq_fp_meta = {}      # (cell, model) -> dict(val_tgt, val_ach, te_ref, te_act)
    eq_fpr_meta = {}

    m3ed_lodo_preds = {}  # (cell, arm_key) -> (b, p)

    for cell in ALL_CELLS:
        proto = PROTO_FOR_CELL[cell]
        y_te = y_by_proto[proto]
        draw = draw_m3 if proto == 'M3ED' else draw_mo
        vc = valid_cfgs[cell]
        prior = np.asarray(vc['prior'], dtype=np.float64)

        core_te, knn_te, p_p0_m2 = load_p0_m1_m2_test(cell)
        p_base, p_p0_fused = st.fuse((core_te, knn_te, p_p0_m2), p3_cfgs[cell]['A0_P0']['lam'], p3_cfgs[cell]['A0_P0']['w'])
        p_c0 = load_c0_split(cell, 'test', y_te)
        p_b10_m2 = h_te_preds[(proto, 'H0')]

        # Historical references
        cuts_p0 = np.asarray(p3_cfgs[cell]['A0_P0']['cuts'], dtype=np.float64)[:, :, None, None]
        b_p0_d2 = st.rank(st.logit(p_p0_fused) - float(p3_cfgs[cell]['A0_P0']['alpha']) * prior, (p_p0_fused > cuts_p0).sum(-1))

        w_b10 = np.array(vc['w_b10'], dtype=np.float32)[:, None, None, None]
        p_b10_fused = (1.0 - w_b10) * p_base + w_b10 * p_b10_m2
        cuts_b10 = np.asarray(p3_cfgs[cell]['B10']['cuts'], dtype=np.float64)[:, :, None, None]
        b_b10_d2 = st.rank(st.logit(p_b10_fused) - float(p3_cfgs[cell]['B10']['alpha']) * prior, (p_b10_fused > cuts_b10).sum(-1))
        b_b10_n1 = apply_native_alpha(p_b10_fused, prior, float(p3_cfgs[cell]['B10']['alpha']))
        b_b10_n5 = apply_native_alpha(p_b10_fused, prior, float(vc['n5_alpha']))

        # Stage 1: Exact 2x2x2 Module Ablation A0..A7
        w_a6 = np.array(vc['w_a6'], dtype=np.float32)[:, None, None, None]
        p_a2 = (1.0 - w_a6) * p_c0 + w_a6 * p_b10_m2

        arms_stage1 = [
            ('A0_C0',        p_c0,        p_c0 > 0.25,                                      0.0),
            ('A1_M1',        p_base,      p_base > 0.25,                                    0.0),
            ('A2_C0_B10',    p_a2,        p_a2 > 0.25,                                      0.0),
            ('A3_M1_B10',    p_b10_fused, p_b10_fused > 0.25,                               0.0),
            ('A4_C0_N2',     p_c0,        apply_native_alpha(p_c0, prior, vc['a4_alpha']),  vc['a4_alpha']),
            ('A5_M1_N2',     p_base,      apply_native_alpha(p_base, prior, vc['a5_alpha']),vc['a5_alpha']),
            ('A6_C0_B10_N2', p_a2,        apply_native_alpha(p_a2, prior, vc['a6_alpha']),  vc['a6_alpha']),
            ('A7_M1_B10_N2', p_b10_fused, apply_native_alpha(p_b10_fused, prior, vc['a7_alpha']), vc['a7_alpha']),
            ('REF_P0_D2',    p_p0_fused,  b_p0_d2,                                          float(p3_cfgs[cell]['A0_P0']['alpha'])),
            ('REF_B10_D2',   p_b10_fused, b_b10_d2,                                         float(p3_cfgs[cell]['B10']['alpha'])),
            ('REF_B10_N1',   p_b10_fused, b_b10_n1,                                         float(p3_cfgs[cell]['B10']['alpha'])),
            ('REF_B10_N5',   p_b10_fused, b_b10_n5,                                         float(vc['n5_alpha'])),
        ]
        for akey, p_use, b_use, a_val in arms_stage1:
            bd = boot_extended_14(b_use, y_te, p_use, draw)
            mod_boot[(cell, akey)] = bd
            mod_b_store[(cell, akey)] = b_use
            if proto == 'M3ED' and akey in ('A7_M1_B10_N2', 'A6_C0_B10_N2', 'A5_M1_N2', 'A3_M1_B10', 'REF_P0_D2'):
                m3ed_lodo_preds[(cell, akey)] = (b_use, p_use)
            mod_sum_rows.append(dict(
                cell=cell, proto=proto, arm=akey, alpha=a_val,
                Micro=round(float(bd['Micro'][0]), 6),
                Macro=round(float(bd['Macro'][0]), 6),
                mAP=round(float(bd['mAP'][0]), 6),
                Multi=round(float(bd['Multi'][0]), 6),
                TruePairs=round(float(bd['TruePairs'][0]), 6),
                FalsePairs=round(float(bd['FalsePairs'][0]), 6),
                PairPrec=round(float(bd['PairPrec'][0]), 4),
                PairRec=round(float(bd['PairRec'][0]), 4),
                MeanPredK=round(float(bd['MeanPredK'][0]), 5),
                VarPredK=round(float(bd['VarPredK'][0]), 5),
                Overpred=round(float(bd['Overpred'][0]), 4),
                MultiZeroHit=round(float(bd['MultiZeroHit'][0]), 4),
                SecondTrueRecall=round(float(bd['SecondTrueRecall'][0]), 4),
            ))

        # Stage 3: History & Diff 2x2 + H4 (4 regimes + 6 subgroups)
        k_hist_te = nb_val_te_by_proto[proto].sum(axis=1).astype(int)
        k_true_te = y_te.sum(axis=1).astype(int)
        sub_masks = {
            'has_hist':      k_hist_te > 0,
            'no_hist':       k_hist_te == 0,
            'short_hist_k1': k_hist_te == 1,
            'long_hist_k2':  k_hist_te == 2,
            'true_single':   k_true_te == 1,
            'true_multi':    k_true_te >= 2,
        }
        for h_arm in ('H0', 'H1', 'H2', 'H3', 'H4'):
            p_hm2 = h_te_preds[(proto, h_arm)]
            wh = np.array(vc['h_cfgs'][h_arm]['w'], dtype=np.float32)[:, None, None, None]
            ah = float(vc['h_cfgs'][h_arm]['alpha_n2'])
            p_hf = (1.0 - wh) * p_base + wh * p_hm2
            p_hfix = (1.0 - w_b10) * p_base + w_b10 * p_hm2

            h_regimes = [
                ('raw_m2',       p_hm2,  p_hm2 > 0.25,                              0.0),
                ('fused_n0',     p_hf,   p_hf > 0.25,                               0.0),
                ('fused_n2',     p_hf,   apply_native_alpha(p_hf, prior, ah),       ah),
                ('fixed_h0_cfg', p_hfix, apply_native_alpha(p_hfix, prior, vc['a7_alpha']), vc['a7_alpha']),
            ]
            for reg_name, p_use, b_use, a_val in h_regimes:
                bd = boot_extended_14(b_use, y_te, p_use, draw)
                hist_boot[(cell, reg_name, h_arm)] = bd
                if proto == 'M3ED' and reg_name == 'fused_n2':
                    m3ed_lodo_preds[(cell, f'HIST_{h_arm}')] = (b_use, p_use)
                hist_rows.append(dict(
                    cell=cell, proto=proto, regime=reg_name, arm=h_arm, alpha=a_val,
                    Micro=round(float(bd['Micro'][0]), 6),
                    Macro=round(float(bd['Macro'][0]), 6),
                    mAP=round(float(bd['mAP'][0]), 6),
                    Multi=round(float(bd['Multi'][0]), 6),
                    TruePairs=round(float(bd['TruePairs'][0]), 6),
                    FalsePairs=round(float(bd['FalsePairs'][0]), 6),
                    PairPrec=round(float(bd['PairPrec'][0]), 4),
                    PairRec=round(float(bd['PairRec'][0]), 4),
                    MeanPredK=round(float(bd['MeanPredK'][0]), 5),
                    VarPredK=round(float(bd['VarPredK'][0]), 5),
                ))
                if reg_name in ('raw_m2', 'fused_n2'):
                    for sname, smask in sub_masks.items():
                        n_sub = int(smask.sum())
                        if n_sub == 0:
                            continue
                        ms = c.calc_metrics(b_use[:, :, smask, :], y_te[smask], p_use[:, :, smask, :])
                        hist_sub_rows.append(dict(
                            cell=cell, proto=proto, regime=reg_name, arm=h_arm, subgroup=sname, n_samples=n_sub,
                            Micro=round(float(ms['Micro']), 4),
                            Macro=round(float(ms['Macro']), 4),
                            mAP=round(float(ms['mAP']), 4),
                            Multi=round(float(ms['Multi']), 4),
                            TruePairs=round(float(ms['TruePairs']), 3),
                            FalsePairs=round(float(ms['FalsePairs']), 3),
                        ))

        # Stage 4: Strict Post-Rerank Equal-FP & Equal-FalsePairs (reused + true C0+B10+N2)
        c0_fp_ref = float(((p_c0 > 0.25) & (y_te == 0)).sum() / 18.0)
        k_c0_te = (p_c0 > 0.25).sum(axis=-1)
        t_c0_te = ((p_c0 > 0.25) & (y_te == 1)).sum(axis=-1)
        c0_fpr_ref = float((k_c0_te * (k_c0_te - 1) // 2 - t_c0_te * (t_c0_te - 1) // 2).sum() / 18.0)

        w_c0b10_old = np.array(p3_cfgs[cell]['B10']['w'], dtype=np.float32)[:, None, None, None]
        p_c0b10_old = (1.0 - w_c0b10_old) * p_c0 + w_c0b10_old * p_b10_m2

        def _nc_cfg(mode_key, mkey):
            d = nc_budgets[mode_key][cell][mkey]
            tgt = nc_budgets['valid_budgets_ref'][cell]['fp_mean' if mode_key == 'equal_fp' else 'fpair_mean']
            return dict(thresholds=d['th'], valid_target=float(tgt), valid_achieved=float(d['valid_achieved_mean']))

        budget_models = [
            ('C0',        p_c0,        0.0,                                     _nc_cfg('equal_fp', 'C0'),       _nc_cfg('equal_falsepairs', 'C0')),
            ('P0',        p_p0_fused,  float(p3_cfgs[cell]['A0_P0']['alpha']),  _nc_cfg('equal_fp', 'P0'),       _nc_cfg('equal_falsepairs', 'P0')),
            ('C0_B10',    p_c0b10_old, float(p3_cfgs[cell]['B10']['alpha']),    _nc_cfg('equal_fp', 'C0_B10'),   _nc_cfg('equal_falsepairs', 'C0_B10')),
            ('C0_B10_N2', p_a2,        float(vc['a6_alpha']),                   vc['a6_postrerank_budgets']['Equal_FP'],  vc['a6_postrerank_budgets']['Equal_FalsePairs']),
            ('B10_N0',    p_b10_fused, 0.0,                                     _nc_cfg('equal_fp', 'B10_N0'),   _nc_cfg('equal_falsepairs', 'B10_N0')),
            ('B10_N1',    p_b10_fused, float(p3_cfgs[cell]['B10']['alpha']),    _nc_cfg('equal_fp', 'B10_N1'),   _nc_cfg('equal_falsepairs', 'B10_N1')),
            ('B10_N2',    p_b10_fused, float(vc['a7_alpha']),                   _nc_cfg('equal_fp', 'B10_N2'),   _nc_cfg('equal_falsepairs', 'B10_N2')),
            ('B10_N5',    p_b10_fused, float(vc['n5_alpha']),                   _nc_cfg('equal_fp', 'B10_N5'),   _nc_cfg('equal_falsepairs', 'B10_N5')),
        ]
        for mname, p_src, a_src, cfg_fp, cfg_fpr in budget_models:
            b_fp = apply_budget_thresholds(p_src, prior, a_src, cfg_fp['thresholds'])
            bd_fp = boot_extended_14(b_fp, y_te, p_src, draw)
            bd_fp['FP'] = boot_fp_and_cost(b_fp, y_te, draw)
            eq_fp_boot[(cell, mname)] = bd_fp
            eq_fp_meta[(cell, mname)] = dict(
                val_tgt=float(cfg_fp['valid_target']), val_ach=float(cfg_fp['valid_achieved']),
                te_ref=c0_fp_ref, te_act=float(bd_fp['FP'][0]),
            )

            b_fpr = apply_budget_thresholds(p_src, prior, a_src, cfg_fpr['thresholds'])
            bd_fpr = boot_extended_14(b_fpr, y_te, p_src, draw)
            bd_fpr['FP'] = boot_fp_and_cost(b_fpr, y_te, draw)
            eq_fpr_boot[(cell, mname)] = bd_fpr
            eq_fpr_meta[(cell, mname)] = dict(
                val_tgt=float(cfg_fpr['valid_target']), val_ach=float(cfg_fpr['valid_achieved']),
                te_ref=c0_fpr_ref, te_act=float(bd_fpr['FalsePairs'][0]),
            )

    write_csv(DIR / 'module_2x2x2_summary.csv', mod_sum_rows)
    write_csv(DIR / 'history_ablation.csv', hist_rows)
    write_csv(DIR / 'history_subgroups.csv', hist_sub_rows)

    # =========================================================================
    # Stage 0 Reproduction Verification (Exact 6 metrics of B10+N2)
    # =========================================================================
    ref_b10_n2 = dict(Micro=53.599219, Macro=35.314235, mAP=37.405952, Multi=51.577585, TruePairs=584.222222, FalsePairs=3784.314815)
    got_b10_n2 = {m: float(np.mean([mod_boot[(c_, 'A7_M1_B10_N2')][m][0] for c_ in ALL_CELLS])) for m in ref_b10_n2}
    max_repro_diff = max(abs(got_b10_n2[m] - ref_b10_n2[m]) for m in ref_b10_n2)
    assert max_repro_diff < 1e-5, f'Stage 0 B10+N2 repro mismatch: {max_repro_diff}'
    print(f'[Stage 0 Reproduction] B10+N2 ALL-9 matched 6 reference metrics: max_abs_diff = {max_repro_diff:.2e}', flush=True)

    # =========================================================================
    # Synchronized Grouped Bootstrap: Stage 1, Stage 3, Stage 4 + Family-Wise Holm
    # =========================================================================
    GROUPS = {
        'ALL_9':     ALL_CELLS,
        'MOSEI_6':   ALL_CELLS[:6],
        'MOSEI_U_3': ALL_CELLS[:3],
        'MOSEI_A_3': ALL_CELLS[3:6],
        'M3ED_3':    ALL_CELLS[6:],
    }

    # 1. Stage 1 Module Paired Bootstrap (per-cell)
    mod_pair_rows = []
    for cell in ALL_CELLS:
        for cname, k_new, k_ref in [
            ('A7_vs_A6',   'A7_M1_B10_N2', 'A6_C0_B10_N2'),
            ('A7_vs_A5',   'A7_M1_B10_N2', 'A5_M1_N2'),
            ('A7_vs_A3',   'A7_M1_B10_N2', 'A3_M1_B10'),
            ('A7_vs_A0',   'A7_M1_B10_N2', 'A0_C0'),
            ('A7_vs_P0D2', 'A7_M1_B10_N2', 'REF_P0_D2'),
            ('A7_vs_N5',   'A7_M1_B10_N2', 'REF_B10_N5'),
        ]:
            for m in METRICS_10:
                vn = mod_boot[(cell, k_new)][m]
                vr = mod_boot[(cell, k_ref)][m]
                sd = summarize_boot_vec(vn - vr)
                mod_pair_rows.append(dict(
                    cell=cell, contrast=cname, metric=m,
                    val_new=round(float(vn[0]), 6), val_ref=round(float(vr[0]), 6),
                    delta=round(sd['delta'], 6), boot_std=round(sd['boot_std'], 6),
                    lo=round(sd['lo'], 6), hi=round(sd['hi'], 6),
                    sig=sd['sig'], p_raw=round(sd['p_raw'], 6), n_boot=2000,
                ))
    write_csv(DIR / 'module_paired_bootstrap.csv', mod_pair_rows)

    # 2. Stage 1 Module Factorial Effects & 2x2x2 Interactions (Grouped)
    mod_fact_rows = []
    mod_inter_rows = []
    dgb_rows = []
    for gname, gcells in GROUPS.items():
        for m in METRICS_10:
            v = {ak: np.mean([mod_boot[(c_, ak)][m] for c_ in gcells], axis=0)
                 for ak in ('A0_C0', 'A1_M1', 'A2_C0_B10', 'A3_M1_B10', 'A4_C0_N2', 'A5_M1_N2', 'A6_C0_B10_N2', 'A7_M1_B10_N2',
                            'REF_P0_D2', 'REF_B10_D2', 'REF_B10_N1', 'REF_B10_N5')}
            a0, a1, a2, a3 = v['A0_C0'], v['A1_M1'], v['A2_C0_B10'], v['A3_M1_B10']
            a4, a5, a6, a7 = v['A4_C0_N2'], v['A5_M1_N2'], v['A6_C0_B10_N2'], v['A7_M1_B10_N2']

            cond_and_marg = [
                ('A7_vs_A6',    'conditional_M1', a7 - a6),
                ('A7_vs_A5',    'conditional_M2', a7 - a5),
                ('A7_vs_A3',    'conditional_M3', a7 - a3),
                ('A7_vs_A0',    'full_system',    a7 - a0),
                ('A7_vs_P0D2',  'vs_formal_P0D2', a7 - v['REF_P0_D2']),
                ('A7_vs_B10D2', 'vs_B10D2',       a7 - v['REF_B10_D2']),
                ('A7_vs_N5',    'vs_global_N5',   a7 - v['REF_B10_N5']),
                ('M1_marginal', 'avg_marginal',   0.25 * ((a1 - a0) + (a3 - a2) + (a5 - a4) + (a7 - a6))),
                ('M2_marginal', 'avg_marginal',   0.25 * ((a2 - a0) + (a3 - a1) + (a6 - a4) + (a7 - a5))),
                ('M3_marginal', 'avg_marginal',   0.25 * ((a4 - a0) + (a5 - a1) + (a6 - a2) + (a7 - a3))),
            ]
            for ename, etype, diff in cond_and_marg:
                sd = summarize_boot_vec(diff)
                row = dict(group=gname, effect=ename, effect_type=etype, metric=m,
                           delta=round(sd['delta'], 6), boot_std=round(sd['boot_std'], 6),
                           lo=round(sd['lo'], 6), hi=round(sd['hi'], 6),
                           sig=sd['sig'], p_raw=round(sd['p_raw'], 6), n_boot=2000)
                mod_fact_rows.append(row)
                if ename in ('A7_vs_A6', 'A7_vs_A5', 'A7_vs_A3', 'A7_vs_A0', 'A7_vs_P0D2', 'A7_vs_N5'):
                    dgb_rows.append(dict(group=gname, family='F1_module', contrast=ename, metric=m,
                                         delta=row['delta'], boot_std=row['boot_std'], lo=row['lo'], hi=row['hi'],
                                         sig=row['sig'], p_raw=row['p_raw'], n_boot=2000))

            inters = [
                ('M1xM2_inter',   '2way', 0.5 * (((a3 - a2) - (a1 - a0)) + ((a7 - a6) - (a5 - a4)))),
                ('M1xM3_inter',   '2way', 0.5 * (((a5 - a4) - (a1 - a0)) + ((a7 - a6) - (a3 - a2)))),
                ('M2xM3_inter',   '2way', 0.5 * (((a6 - a4) - (a2 - a0)) + ((a7 - a5) - (a3 - a1)))),
                ('M1xM2xM3_inter','3way', ((a7 - a6) - (a5 - a4)) - ((a3 - a2) - (a1 - a0))),
            ]
            for iname, itype, diff in inters:
                sd = summarize_boot_vec(diff)
                mod_inter_rows.append(dict(
                    group=gname, interaction=iname, order=itype, metric=m,
                    delta=round(sd['delta'], 6), boot_std=round(sd['boot_std'], 6),
                    lo=round(sd['lo'], 6), hi=round(sd['hi'], 6),
                    sig=sd['sig'], p_raw=round(sd['p_raw'], 6), n_boot=2000,
                ))
    write_csv(DIR / 'module_factorial_effects.csv', mod_fact_rows)
    write_csv(DIR / 'module_interactions.csv', mod_inter_rows)

    # 3. Stage 3 History & Diff 2x2 Factorial Effects + H4
    hist_fact_rows = []
    for reg_name in ('raw_m2', 'fused_n0', 'fused_n2', 'fixed_h0_cfg'):
        for gname, gcells in GROUPS.items():
            for m in METRICS_10:
                h = {k: np.mean([hist_boot[(c_, reg_name, k)][m] for c_ in gcells], axis=0) for k in ('H0', 'H1', 'H2', 'H3', 'H4')}
                h_effects = [
                    ('H0_vs_H1',       'full_vs_legacy_zero', h['H0'] - h['H1']),
                    ('H0_vs_H2',       'real_vs_zerocontent', h['H0'] - h['H2']),
                    ('H0_vs_H3',       'diff_with_realhist',  h['H0'] - h['H3']),
                    ('H0_vs_H4',       'real_vs_randompast',  h['H0'] - h['H4']),
                    ('H2_vs_H1',       'diff_under_zero',     h['H2'] - h['H1']),
                    ('H3_vs_H1',       'real_without_diff',   h['H3'] - h['H1']),
                    ('Content_main',   '2x2_main',            0.5 * ((h['H0'] - h['H2']) + (h['H3'] - h['H1']))),
                    ('Diff_main',      '2x2_main',            0.5 * ((h['H0'] - h['H3']) + (h['H2'] - h['H1']))),
                    ('Content_x_Diff', '2x2_interaction',     h['H0'] - h['H2'] - h['H3'] + h['H1']),
                ]
                for ename, etype, diff in h_effects:
                    sd = summarize_boot_vec(diff)
                    row = dict(group=gname, regime=reg_name, effect=ename, effect_type=etype, metric=m,
                               delta=round(sd['delta'], 6), boot_std=round(sd['boot_std'], 6),
                               lo=round(sd['lo'], 6), hi=round(sd['hi'], 6),
                               sig=sd['sig'], p_raw=round(sd['p_raw'], 6), n_boot=2000)
                    hist_fact_rows.append(row)
                    if reg_name == 'fused_n2' and ename in ('H0_vs_H1', 'H0_vs_H2', 'H0_vs_H3', 'H0_vs_H4'):
                        dgb_rows.append(dict(group=gname, family='F2_history', contrast=ename, metric=m,
                                             delta=row['delta'], boot_std=row['boot_std'], lo=row['lo'], hi=row['hi'],
                                             sig=row['sig'], p_raw=row['p_raw'], n_boot=2000))
    write_csv(DIR / 'history_factorial_effects.csv', hist_fact_rows)

    # 4. Stage 4 Equal-FP & Equal-FalsePairs Synchronized Paired Bootstrap
    BUDGET_METRICS = ('Micro', 'Macro', 'Multi', 'TruePairs', 'FalsePairs', 'FP', 'PairPrec', 'PairRec')
    for bmode, bstore, bmeta, out_csv, cost_key, fam_prefix in [
        ('Equal_FP',         eq_fp_boot,  eq_fp_meta,  'equal_fp_paired.csv',         'FP',         'EqFP'),
        ('Equal_FalsePairs', eq_fpr_boot, eq_fpr_meta, 'equal_falsepairs_paired.csv', 'FalsePairs', 'EqFPair'),
    ]:
        rows_b = []
        for gname, gcells in GROUPS.items():
            # First write per-model summary + test budget deviation CI vs C0
            for mname in ('C0', 'P0', 'C0_B10', 'C0_B10_N2', 'B10_N0', 'B10_N1', 'B10_N2', 'B10_N5'):
                v_cost = np.mean([bstore[(c_, mname)][cost_key] for c_ in gcells], axis=0)
                v_c0c  = np.mean([bstore[(c_, 'C0')][cost_key]  for c_ in gcells], axis=0)
                dev_sd = summarize_boot_vec(v_cost - v_c0c)
                rows_b.append(dict(
                    row_type='model_summary', group=gname, contrast=mname, metric='ALL',
                    val_target=round(float(np.mean([bmeta[(c_, mname)]['val_tgt'] for c_ in gcells])), 3),
                    val_achieved=round(float(np.mean([bmeta[(c_, mname)]['val_ach'] for c_ in gcells])), 3),
                    test_actual_cost=round(float(v_cost[0]), 3),
                    test_budget_dev=round(dev_sd['delta'], 3),
                    test_budget_dev_lo=round(dev_sd['lo'], 3),
                    test_budget_dev_hi=round(dev_sd['hi'], 3),
                    val_new=round(float(np.mean([bstore[(c_, mname)]['Micro'][0] for c_ in gcells])), 4),
                    val_ref=round(float(np.mean([bstore[(c_, mname)]['Macro'][0] for c_ in gcells])), 4),
                    delta=round(float(np.mean([bstore[(c_, mname)]['TruePairs'][0] for c_ in gcells])), 3),
                    boot_std=0.0, lo=0.0, hi=0.0, sig=False, p_raw=1.0, n_boot=2000,
                ))
            # Paired Bootstrap contrasts: B10_N2 vs {C0, P0, C0_B10_N2, B10_N0}
            for ref_m in ('C0', 'P0', 'C0_B10_N2', 'B10_N0'):
                cname = f'{fam_prefix}_B10N2_vs_{ref_m.replace("_", "")}'
                for m in BUDGET_METRICS:
                    vn = np.mean([bstore[(c_, 'B10_N2')][m] for c_ in gcells], axis=0)
                    vr = np.mean([bstore[(c_, ref_m)][m] for c_ in gcells], axis=0)
                    sd = summarize_boot_vec(vn - vr)
                    rows_b.append(dict(
                        row_type='paired_contrast', group=gname, contrast=cname, metric=m,
                        val_target=round(float(np.mean([bmeta[(c_, 'B10_N2')]['val_tgt'] for c_ in gcells])), 3),
                        val_achieved=round(float(np.mean([bmeta[(c_, 'B10_N2')]['val_ach'] for c_ in gcells])), 3),
                        test_actual_cost=round(float(np.mean([bmeta[(c_, 'B10_N2')]['te_act'] for c_ in gcells])), 3),
                        test_budget_dev=round(float(np.mean([bmeta[(c_, 'B10_N2')]['te_act'] - bmeta[(c_, ref_m)]['te_act'] for c_ in gcells])), 3),
                        test_budget_dev_lo=0.0, test_budget_dev_hi=0.0,
                        val_new=round(float(vn[0]), 6), val_ref=round(float(vr[0]), 6),
                        delta=round(sd['delta'], 6), boot_std=round(sd['boot_std'], 6),
                        lo=round(sd['lo'], 6), hi=round(sd['hi'], 6),
                        sig=sd['sig'], p_raw=round(sd['p_raw'], 6), n_boot=2000,
                    ))
                    if m in ('Micro', 'Macro', 'TruePairs'):
                        dgb_rows.append(dict(group=gname, family='F4_budget', contrast=cname, metric=m,
                                             delta=round(sd['delta'], 6), boot_std=round(sd['boot_std'], 6),
                                             lo=round(sd['lo'], 6), hi=round(sd['hi'], 6),
                                             sig=sd['sig'], p_raw=round(sd['p_raw'], 6), n_boot=2000))
        write_csv(DIR / out_csv, rows_b)

    write_csv(DIR / 'dataset_grouped_bootstrap.csv', dgb_rows)

    # =========================================================================
    # Stage 5A: Pre-Registered Family-Wise Holm-Bonferroni Correction (F1..F4)
    # =========================================================================
    holm_all = []
    # F1: Module contributions (ALL_9, 4 contrasts x 5 metrics = 20 tests)
    f1 = [r for r in dgb_rows if r['group'] == 'ALL_9' and r['family'] == 'F1_module'
          and r['contrast'] in ('A7_vs_A6', 'A7_vs_A5', 'A7_vs_A3', 'A7_vs_A0')
          and r['metric'] in ('Micro', 'Macro', 'Multi', 'TruePairs', 'FalsePairs')]
    holm_all.extend(apply_holm_family(f1))

    # F2: History & Diff (ALL_9, 4 contrasts x 5 metrics = 20 tests)
    f2 = [r for r in dgb_rows if r['group'] == 'ALL_9' and r['family'] == 'F2_history'
          and r['contrast'] in ('H0_vs_H1', 'H0_vs_H2', 'H0_vs_H3', 'H0_vs_H4')
          and r['metric'] in ('Micro', 'Macro', 'Multi', 'TruePairs', 'FalsePairs')]
    holm_all.extend(apply_holm_family(f2))

    # F3: Loss 2x2 valid mechanism (ALL_9_VALID, fused_n2, 3 effects x 5 metrics = 15 tests)
    with (DIR / 'loss_interactions.csv').open() as f:
        li_rows = list(csv.DictReader(f))
    f3 = [dict(group=r['group'], family='F3_loss_valid', contrast=r['effect'], metric=r['metric'],
               delta=float(r['delta']), boot_std=float(r['boot_std']), lo=float(r['lo']), hi=float(r['hi']),
               sig=(r['sig'] == 'True'), p_raw=float(r['p_raw']), n_boot=2000)
          for r in li_rows if r['group'] == 'ALL_9_VALID' and r['regime'] == 'fused_n2'
          and r['effect'] in ('MultiRank_main', 'PairCount_main', 'Loss_interaction')
          and r['metric'] in ('Micro', 'Macro', 'Multi', 'TruePairs', 'FalsePairs')]
    holm_all.extend(apply_holm_family(f3))

    # F4: Equal budgets (ALL_9, 8 contrasts x 3 metrics = 24 tests)
    f4 = [r for r in dgb_rows if r['group'] == 'ALL_9' and r['family'] == 'F4_budget'
          and r['metric'] in ('Micro', 'Macro', 'TruePairs')]
    holm_all.extend(apply_holm_family(f4))
    write_csv(DIR / 'holm_correction.csv', holm_all)

    # =========================================================================
    # Stage 5B: M3ED 11-Drama LODO Sensitivity
    # =========================================================================
    dramas = sorted(set(str(x) for x in g_by_proto['M3ED']))
    lodo_rows = []
    for cell in ALL_CELLS[6:]:
        y_m3 = y_by_proto['M3ED']
        g_m3 = np.array([str(x) for x in g_by_proto['M3ED']])
        for cname, k_new, k_ref in [
            ('A7_vs_P0D2', 'A7_M1_B10_N2', 'REF_P0_D2'),
            ('A7_vs_A6',   'A7_M1_B10_N2', 'A6_C0_B10_N2'),
            ('A7_vs_A5',   'A7_M1_B10_N2', 'A5_M1_N2'),
            ('A7_vs_A3',   'A7_M1_B10_N2', 'A3_M1_B10'),
            ('H0_vs_H1',   'HIST_H0',      'HIST_H1'),
            ('H0_vs_H4',   'HIST_H0',      'HIST_H4'),
        ]:
            bn, pn = m3ed_lodo_preds[(cell, k_new)]
            br, pr = m3ed_lodo_preds[(cell, k_ref)]
            for dr in dramas:
                keep = g_m3 != dr
                mn = c.calc_metrics(bn[:, :, keep, :], y_m3[keep], pn[:, :, keep, :])
                mr = c.calc_metrics(br[:, :, keep, :], y_m3[keep], pr[:, :, keep, :])
                lodo_rows.append(dict(
                    cell=cell, contrast=cname, dropped_drama=dr,
                    dMicro=round(float(mn['Micro'] - mr['Micro']), 4),
                    dMacro=round(float(mn['Macro'] - mr['Macro']), 4),
                    dMulti=round(float(mn['Multi'] - mr['Multi']), 4),
                    dTruePairs=round(float(mn['TruePairs'] - mr['TruePairs']), 3),
                    dFalsePairs=round(float(mn['FalsePairs'] - mr['FalsePairs']), 3),
                ))
    write_csv(DIR / 'm3ed_lodo.csv', lodo_rows)

    # =========================================================================
    # Stage 5C: Independent Pure-NumPy Bootstrap Cross-Check
    # =========================================================================
    indep_chk = {}
    for cname, k_new, k_ref in [
        ('A7_vs_P0D2', 'A7_M1_B10_N2', 'REF_P0_D2'),
        ('A7_vs_A6',   'A7_M1_B10_N2', 'A6_C0_B10_N2'),
    ]:
        bn_map = {c_: mod_b_store[(c_, k_new)] for c_ in ALL_CELLS}
        br_map = {c_: mod_b_store[(c_, k_ref)] for c_ in ALL_CELLS}
        ind = independent_numpy_boot_check(bn_map, br_map, y_by_proto, g_by_proto)
        indep_chk[cname] = {}
        for m in ('Micro', 'Macro', 'TruePairs', 'FalsePairs'):
            row_m = [r for r in dgb_rows if r['group'] == 'ALL_9' and r['contrast'] == cname and r['metric'] == m][0]
            err = max(abs(ind[m]['lo'] - row_m['lo']), abs(ind[m]['hi'] - row_m['hi']))
            assert err < 1e-5, f'Independent Bootstrap mismatch on {cname}/{m}: {err}'
            indep_chk[cname][m] = dict(max_ci_diff=err, ci=[round(ind[m]['lo'], 6), round(ind[m]['hi'], 6)])

    repro_obj = dict(
        stage0_b10_n2_ref=ref_b10_n2,
        stage0_b10_n2_got={k: round(v, 6) for k, v in got_b10_n2.items()},
        stage0_max_abs_diff=max_repro_diff,
        independent_bootstrap_crosscheck=indep_chk,
    )
    (DIR / 'reproduction_check.json').write_text(json.dumps(repro_obj, indent=2))
    print(f'[Independent Bootstrap Cross-Check] PASSED (< 1e-5) on {list(indep_chk.keys())}', flush=True)
    print(f'\n[DONE Stage B] All locked test evaluations & statistics completed in {time.time() - t0:.1f}s!', flush=True)


if __name__ == '__main__':
    main()
