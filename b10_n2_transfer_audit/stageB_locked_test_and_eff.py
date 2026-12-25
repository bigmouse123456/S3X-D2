"""Stage B: Strict Pre-Test LOCK Verification, Stage 0 Reproduction, Stage 1 Unified N2 Loss Comparison,
Stage 2 Symmetric Fair Budgets, Stage 3 External 6-Cell Transfer, Stage 4 Unified GPU Efficiency Audit,
and Stage 5 Four-Family Holm-Bonferroni & M3ED 11-Drama LODO.
"""
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

DIR = Path(__file__).resolve().parent
ROOT = DIR.parent
P2_DIR = ROOT / 'm2_sharedraw_phase2'
P3_DIR = ROOT / 'm2_sharedraw_phase3'
AUD_DIR = ROOT / 'm2_phase3_statistical_audit'
BC_DIR = ROOT / 'b10_decoder_compatibility'
FA_DIR = ROOT / 'b10_n2_final_ablation'
S3X = ROOT / 's3x_all_matrix'
AUDIT = ROOT / 's3x_all_matrix_audit'
MMSA_ROOT = Path('/home/lyz/CARAT_experiments/mmsa_bert768_u2_20261203_run1')

sys.path.insert(0, str(S3X))
sys.path.insert(0, str(AUDIT))
sys.path.insert(0, str(P2_DIR))
sys.path.insert(0, str(P3_DIR))
sys.path.insert(0, str(DIR))

import core as c
import stats as st
from m2_models import FlexibleParallelM2, count_params
from stageA_valid_manifest_lock import (
    ALL_CELLS, PROTO_FOR_CELL, SEEDS, EXT_SPECS,
    sha256_file, write_csv, apply_native_alpha, calc_16_metrics,
)

_spec_p2 = importlib.util.spec_from_file_location('p2_eval_t', P2_DIR / 'stage2_eval_locked_test.py')
_p2_mod = importlib.util.module_from_spec(_spec_p2)
_spec_p2.loader.exec_module(_p2_mod)
load_p0_m1_m2_test = _p2_mod.load_p0_m1_m2_test

_spec_bc = importlib.util.spec_from_file_location('bc_stageA_t2', BC_DIR / 'stageA_valid_and_lock.py')
_bc_mod = importlib.util.module_from_spec(_spec_bc)
_spec_bc.loader.exec_module(_bc_mod)
load_c0_split = _bc_mod.load_c0_split

_spec_aud = importlib.util.spec_from_file_location('aud_mod_t', AUD_DIR / 'run_statistical_audit.py')
_aud_mod = importlib.util.module_from_spec(_spec_aud)
_spec_aud.loader.exec_module(_aud_mod)
load_archived_m2_split = _aud_mod.load_archived_m2_split

_spec_fa = importlib.util.spec_from_file_location('fa_stageA_t2', FA_DIR / 'stageA_train_valid_lock.py')
_fa_mod = importlib.util.module_from_spec(_spec_fa)
_spec_fa.loader.exec_module(_fa_mod)
boot_extended_14 = _fa_mod.boot_extended_14
summarize_boot_vec = _fa_mod.summarize_boot_vec

_spec_faB = importlib.util.spec_from_file_location('fa_stageB_t2', FA_DIR / 'stageB_locked_test.py')
_faB_mod = importlib.util.module_from_spec(_spec_faB)
_spec_faB.loader.exec_module(_faB_mod)
apply_holm_family = _faB_mod.apply_holm_family
independent_numpy_boot_check = _faB_mod.independent_numpy_boot_check
boot_fp_and_cost = _faB_mod.boot_fp_and_cost
apply_budget_thresholds = _faB_mod.apply_budget_thresholds

torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32 = False

BOOT_METRICS_12 = ('Micro', 'Macro', 'mAP', 'Multi', 'TruePairs', 'FalsePairs', 'PairPrec', 'PairRec',
                   'MeanPredK', 'VarPredK', 'Overpred', 'MultiZeroHit', 'SecondTrueRecall', 'FP')


def verify_lock_strict():
    lock_p = DIR / 'LOCK.json'
    assert lock_p.is_file(), 'LOCK.json missing!'
    lock = json.loads(lock_p.read_text())
    files = lock['files']
    verified = 0
    for key, expected in files.items():
        fp = (ROOT / key[7:]) if key.startswith('asset::') else (DIR / key)
        assert fp.is_file(), f'Locked file missing: {key}'
        actual = sha256_file(fp)
        assert actual == expected, f'LOCK SHA256 mismatch for {key}'
        verified += 1
    assert verified == len(files) and verified > 0
    print(f'[LOCK VERIFIED] {verified}/{len(files)} files passed SHA256 check with ZERO skips!', flush=True)


def boot_full_15(b: np.ndarray, y: np.ndarray, p: np.ndarray, draw_info):
    d = boot_extended_14(b, y, p, draw_info)
    d['FP'] = boot_fp_and_cost(b, y, draw_info)
    return d


def cuda_time_fn(fn, warmup: int = 50, iters: int = 200):
    """Accurate GPU latency (median, P95 in ms) and peak/inc VRAM via CUDA Events."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated()
    for _ in range(warmup):
        _ = fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    ev_s = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ev_e = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        ev_s[i].record()
        _ = fn()
        ev_e[i].record()
    torch.cuda.synchronize()
    times_ms = np.array([s.elapsed_time(e) for s, e in zip(ev_s, ev_e)], dtype=np.float64)
    peak_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
    inc_mb = max(0.0, (torch.cuda.max_memory_allocated() - base_mem) / (1024.0 ** 2))
    return dict(
        median_ms=float(np.median(times_ms)),
        p95_ms=float(np.percentile(times_ms, 95)),
        mean_ms=float(np.mean(times_ms)),
        peak_vram_mb=float(peak_mb),
        inc_vram_mb=float(inc_mb),
    )


def run_stage4_efficiency_audit():
    """Stage 4: Unified GPU Efficiency & Resource Audit on RTX 5090 (B1 & B64, 50 warmup, 200 reps)."""
    print('\n=== Stage 4: Unified GPU Efficiency & Resource Audit (B1 & B64) ===', flush=True)
    device = torch.device('cuda:0')
    env_info = dict(
        gpu_name=torch.cuda.get_device_name(0),
        gpu_total_vram_gb=round(torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3), 2),
        pytorch_version=torch.__version__,
        cuda_version=torch.version.cuda,
        precision='fp32',
        tf32_allowed=False,
        warmup_iters=50,
        timed_iters=200,
        timer='torch.cuda.Event(enable_timing=True)',
    )
    (DIR / 'efficiency_environment.json').write_text(json.dumps(env_info, indent=2))

    param_rows = []
    lat_b1_rows = []
    lat_b64_rows = []
    mem_rows = []

    proto_specs = [
        ('MOSEI_U', 'mosei768_unaligned_lddu', [768, 74, 35], 6, 16326, False),
        ('MOSEI_A', 'mosei768_aligned_lddu',   [768, 74, 35], 6, 16326, True),
        ('M3ED',    'm3ed_lddu',               [768, 342, 1024], 7, 17427, None),
    ]

    for proto, rep_cell, dims, L, n_train, is_aligned in proto_specs:
        # 1. Load real M1 checkpoint & extract exact linear cross_base + head parameter counts
        m1_sd = torch.load(S3X / rep_cell / 's1.pt', map_location='cpu', weights_only=False)
        m1_total_params = sum(v.numel() for v in m1_sd.values() if hasattr(v, 'numel'))
        cb_keys = [k for k in m1_sd.keys() if k.startswith('cross_base')]
        m1_cb_params = sum(m1_sd[k].numel() for k in cb_keys)

        # Build actual lightweight M1 linear cross_base module matching s1.pt shapes on GPU
        cb_layers = nn.ModuleList()
        for idx_cb in range(3):
            w_k = f'cross_base.{idx_cb}.weight'
            b_k = f'cross_base.{idx_cb}.bias'
            if w_k in m1_sd:
                out_f, in_f = m1_sd[w_k].shape
                lin = nn.Linear(in_f, out_f).to(device)
                with torch.no_grad():
                    lin.weight.copy_(m1_sd[w_k].to(device))
                    lin.bias.copy_(m1_sd[b_k].to(device))
                cb_layers.append(lin)
        cb_layers.eval()

        # 2. Load real M2 B10 checkpoint on GPU & verify exact parameter count
        y_prior = torch.full((L,), 0.2, device=device)
        m2_net = FlexibleParallelM2(dims, L, y_prior, hidden=128, use_prior=True, use_diff=True, zero_hist=False).to(device)
        m2_sd = torch.load(P3_DIR / 'models' / proto / 'B10_s1.pt', map_location=device, weights_only=True)
        m2_net.load_state_dict(m2_sd, strict=True)
        m2_net.eval()
        m2_params = count_params(m2_net)
        if proto.startswith('MOSEI'):
            assert m2_params == 182098, f'Expected 182098 M2 params for {proto}, got {m2_params}'
        else:
            assert m2_params == 343317, f'Expected 343317 M2 params for M3ED, got {m2_params}'

        # 3. Retrieval bank storage (48-d CCA keys x 3 views + donor hidden features + train labels, FP32)
        d_feat_m1 = m1_sd['cross_base.0.weight'].shape[0]  # per-modality hidden dim in M1
        bank_cca_bytes = n_train * 3 * 48 * 4
        bank_feat_bytes = n_train * 3 * d_feat_m1 * 4
        bank_label_bytes = n_train * L * 4
        bank_total_mb = (bank_cca_bytes + bank_feat_bytes + bank_label_bytes) / (1024.0 ** 2)

        # 4. Try loading real LDDU-768 backbone for MOSEI_U & MOSEI_A
        bb_net = None
        bb_params = None
        if proto.startswith('MOSEI'):
            try:
                sys.argv = [sys.argv[0]]
                if str(MMSA_ROOT) not in sys.path:
                    sys.path.insert(0, str(MMSA_ROOT))
                from run_bert768 import build_lddu_768
                bb_net = build_lddu_768(aligned=is_aligned, device=device)
                ckpt_p = MMSA_ROOT / ('aligned' if is_aligned else 'unaligned') / 'checkpoints/lddu_u2_rm.pt'
                bb_net.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=True), strict=False)
                bb_net.eval()
                bb_params = sum(p.numel() for p in bb_net.parameters())
            except Exception as exc:
                print(f'  [WARN] Backbone {proto} load skipped: {exc}', flush=True)
                bb_net = None

        # Parameter breakdown rows
        non_param_scalars_n2 = 4  # lam (2) + w (1) + alpha (1) per seed; (prior is fixed train freq)
        param_rows.extend([
            dict(proto=proto, representative_cell=rep_cell, module='Backbone_LDDU',
                 total_params=(bb_params if bb_params is not None else 'NA'),
                 trainable_params=0, frozen_params=(bb_params if bb_params is not None else 'NA'),
                 added_params=0, retrieval_bank_mb=0.0, non_param_cal_scalars=0,
                 notes=('Frozen LDDU-768 backbone' if bb_params is not None else 'M3ED backbone checkpoint loader not standalone; M1/M2/M3 measured independently')),
            dict(proto=proto, representative_cell=rep_cell, module='M1_S3X_Adapter_and_Bank',
                 total_params=m1_total_params, trainable_params=m1_total_params, frozen_params=0,
                 added_params=m1_total_params, retrieval_bank_mb=round(bank_total_mb, 2), non_param_cal_scalars=2,
                 notes=f'cross_base={m1_cb_params:,} + downstream head; CCA 48-d x3 + donor feats + train labels ({n_train} samples)'),
            dict(proto=proto, representative_cell=rep_cell, module='M2_SharedRaw_B10',
                 total_params=m2_params, trainable_params=m2_params, frozen_params=0,
                 added_params=m2_params, retrieval_bank_mb=0.0, non_param_cal_scalars=1,
                 notes='FlexibleParallelM2 hidden=128 (verified exact param count); 1 fusion scalar w'),
            dict(proto=proto, representative_cell=rep_cell, module='M3_NativeK_N2',
                 total_params=0, trainable_params=0, frozen_params=0,
                 added_params=0, retrieval_bank_mb=0.0, non_param_cal_scalars=1,
                 notes='Zero-param Native-K (@0.25) + logit(p)-alpha*prior Top-K; 1 scalar alpha'),
            dict(proto=proto, representative_cell=rep_cell, module='Full_Added_Modules_M1_M2_M3',
                 total_params=m1_total_params + m2_params, trainable_params=m1_total_params + m2_params, frozen_params=0,
                 added_params=m1_total_params + m2_params, retrieval_bank_mb=round(bank_total_mb, 2), non_param_cal_scalars=non_param_scalars_n2,
                 notes='All added trainable modules + retrieval bank'),
            dict(proto=proto, representative_cell=rep_cell, module='Full_System_EndToEnd',
                 total_params=(bb_params + m1_total_params + m2_params if bb_params is not None else 'NA'),
                 trainable_params=m1_total_params + m2_params,
                 frozen_params=(bb_params if bb_params is not None else 'NA'),
                 added_params=m1_total_params + m2_params,
                 retrieval_bank_mb=round(bank_total_mb, 2), non_param_cal_scalars=non_param_scalars_n2,
                 notes=('Backbone + M1 + M2 + M3' if bb_params is not None else 'Backbone total NA on M3ED')),
        ])

        # Prepare real GPU tensors for B=1 and B=64 benchmarking
        bank_z_v = torch.randn(n_train, 48, device=device)
        bank_z_v = torch.nn.functional.normalize(bank_z_v, dim=-1)
        bank_z_a = torch.nn.functional.normalize(torch.randn(n_train, 48, device=device), dim=-1)
        bank_d_t = torch.randn(n_train, d_feat_m1, device=device)
        bank_y = torch.randint(0, 2, (n_train, L), dtype=torch.float32, device=device)

        hist_pool = [torch.randn(512, d, device=device) for d in dims]
        prior_t = torch.linspace(-2.0, 0.2, L, device=device)

        for bs, out_rows in [(1, lat_b1_rows), (64, lat_b64_rows)]:
            q_v = torch.nn.functional.normalize(torch.randn(bs, 48, device=device), dim=-1)
            q_a = torch.nn.functional.normalize(torch.randn(bs, 48, device=device), dim=-1)
            h_vis_v = torch.randn(bs, d_feat_m1, device=device)
            h_vis_a = torch.randn(bs, d_feat_m1, device=device)
            cb_in_dim = cb_layers[0].in_features
            cb_x = torch.randn(bs, cb_in_dim, device=device)

            x_m2 = [torch.randn(bs, d, device=device) for d in dims]
            nb_idx = torch.randint(0, 512, (bs, 2), device=device)
            nb_val = torch.ones(bs, 2, device=device)
            mask_m2 = torch.tensor([[0.0, 1.0, 1.0]], device=device).expand(bs, 3)
            p_mock = torch.sigmoid(torch.randn(bs, L, device=device))

            @torch.no_grad()
            def fn_m1_knn():
                sim = 0.5 * (q_v @ bank_z_v.T + q_a @ bank_z_a.T)
                vals, idxs = torch.topk(sim, 16, dim=-1)
                w = torch.softmax(vals / 0.08, dim=-1)
                d_rec = torch.einsum('bk,bkd->bd', w, bank_d_t[idxs])
                p_knn = torch.einsum('bk,bkl->bl', w, bank_y[idxs])
                return d_rec, p_knn

            @torch.no_grad()
            def fn_m1_neural():
                return cb_layers[0](cb_x)

            @torch.no_grad()
            def fn_m2_gather():
                return [t[nb_idx] for t in hist_pool]

            nb_x_pre = [t[nb_idx] for t in hist_pool]

            @torch.no_grad()
            def fn_m2_forward():
                return torch.sigmoid(m2_net(x_m2, nb_x_pre, mask_m2, nb_val))

            @torch.no_grad()
            def fn_m3_n2():
                k = (p_mock > 0.25).sum(dim=-1)
                adj = torch.logit(p_mock.clamp(1e-6, 1.0 - 1e-6)) - 0.20 * prior_t
                order = torch.argsort(adj, dim=-1, descending=True)
                ranks = torch.argsort(order, dim=-1)
                return ranks < k.unsqueeze(-1)

            @torch.no_grad()
            def fn_full_added():
                d_rec, p_knn = fn_m1_knn()
                _ = cb_layers[0](cb_x)
                nbx = [t[nb_idx] for t in hist_pool]
                p_m2 = torch.sigmoid(m2_net(x_m2, nbx, mask_m2, nb_val))
                pf = 0.5 * p_knn + 0.5 * p_m2
                k = (pf > 0.25).sum(dim=-1)
                adj = torch.logit(pf.clamp(1e-6, 1.0 - 1e-6)) - 0.20 * prior_t
                order = torch.argsort(adj, dim=-1, descending=True)
                ranks = torch.argsort(order, dim=-1)
                return ranks < k.unsqueeze(-1)

            t_m1_knn = cuda_time_fn(fn_m1_knn)
            t_m1_nn  = cuda_time_fn(fn_m1_neural)
            t_m2_gat = cuda_time_fn(fn_m2_gather)
            t_m2_fwd = cuda_time_fn(fn_m2_forward)
            t_m3_dec = cuda_time_fn(fn_m3_n2)
            t_added  = cuda_time_fn(fn_full_added)

            # Backbone timing (real LDDU-768 forward if loaded)
            t_bb = None
            t_e2e = None
            if bb_net is not None:
                seq_len = 50
                tx = torch.randn(bs, seq_len, 768, device=device)
                ax = torch.randn(bs, seq_len, 74, device=device)
                vx = torch.randn(bs, seq_len, 35, device=device)
                tl = torch.full((bs,), seq_len, dtype=torch.long, device=device)
                al = torch.full((bs,), seq_len, dtype=torch.long, device=device)
                vl = torch.full((bs,), seq_len, dtype=torch.long, device=device)
                try:
                    @torch.no_grad()
                    def fn_bb():
                        return bb_net(tx, ax, vx, tl, al, vl)
                    t_bb = cuda_time_fn(fn_bb)

                    @torch.no_grad()
                    def fn_e2e():
                        _ = bb_net(tx, ax, vx, tl, al, vl)
                        return fn_full_added()
                    t_e2e = cuda_time_fn(fn_e2e)
                except Exception as exc:
                    print(f'  [WARN] Backbone {proto} B={bs} forward skipped: {exc}', flush=True)
                    t_bb = None
                    t_e2e = None

            comps = [
                ('Backbone_LDDU',       t_bb,    'Real LDDU-768 forward' if t_bb else 'Not replayed directly'),
                ('M1_kNN_Retrieval',    t_m1_knn,f'Full train bank ({n_train}) 48-d CCA cosine + Top-16'),
                ('M1_Neural_Forward',   t_m1_nn, 'Linear cross_base neural forward'),
                ('M2_History_Gather',   t_m2_gat,'2-neighbor index gather from feature buffer'),
                ('M2_Neural_Forward',   t_m2_fwd,f'FlexibleParallelM2 ({m2_params:,} params)'),
                ('M3_N2_Decode',        t_m3_dec,'Native-K @0.25 + prior-adjusted Top-K'),
                ('Full_Added_Modules',  t_added, 'M1_kNN + M1_Neural + M2_Gather + M2_Fwd + M3_N2'),
                ('Full_Online_System',  t_e2e,   'Backbone + M1 + M2 + M3 end-to-end' if t_e2e else 'Backbone not replayed directly'),
            ]
            for cname, td, note in comps:
                if td is None:
                    out_rows.append(dict(proto=proto, batch_size=bs, component=cname, median_ms='NA', p95_ms='NA', throughput_sps='NA', notes=note))
                    mem_rows.append(dict(proto=proto, batch_size=bs, component=cname, peak_vram_mb='NA', inc_vram_mb='NA', notes=note))
                else:
                    thr = bs / (td['median_ms'] / 1000.0)
                    out_rows.append(dict(proto=proto, batch_size=bs, component=cname,
                                         median_ms=round(td['median_ms'], 4), p95_ms=round(td['p95_ms'], 4),
                                         throughput_sps=round(thr, 1), notes=note))
                    mem_rows.append(dict(proto=proto, batch_size=bs, component=cname,
                                         peak_vram_mb=round(td['peak_vram_mb'], 2), inc_vram_mb=round(td['inc_vram_mb'], 2), notes=note))
        print(f'  [Efficiency {proto:7s}] M1={m1_total_params:,} M2={m2_params:,} bank={bank_total_mb:.1f}MB | '
              f'Added B1={lat_b1_rows[-2]["median_ms"]}ms B64={lat_b64_rows[-2]["median_ms"]}ms', flush=True)

    write_csv(DIR / 'parameter_breakdown.csv', param_rows)
    write_csv(DIR / 'latency_b1.csv', lat_b1_rows)
    write_csv(DIR / 'latency_b64.csv', lat_b64_rows)
    write_csv(DIR / 'memory_breakdown.csv', mem_rows)


def main():
    t0 = time.time()
    verify_lock_strict()

    valid_cfgs = json.loads((DIR / 'valid_configs.json').read_text())
    p3_cfgs = json.loads((P3_DIR / 'calibration_configs.json').read_text())
    ext_hist_raw = json.loads((ROOT / 'external_check_6/raw_result.json').read_text()) if (ROOT / 'external_check_6/raw_result.json').is_file() else {}

    mo_te = np.load(ROOT / 'mo_test.npz', allow_pickle=True)
    u_te = np.load(ROOT / 'utt_test.npz', allow_pickle=True)
    y_te_by_proto = {'MOSEI_U': mo_te['y'].astype(int), 'MOSEI_A': mo_te['y'].astype(int), 'M3ED': u_te['y'].astype(int)}
    g_te_by_proto = {'MOSEI_U': mo_te['g'], 'MOSEI_A': mo_te['g'], 'M3ED': u_te['g']}
    draw_mo = st.draw(mo_te['g'], False)
    draw_m3 = st.draw(u_te['g'], False)

    # =========================================================================
    # Stage 1 & 2 (Locked Test): Main 9 Cells — Loss Direct + Symmetric Budgets
    # =========================================================================
    loss_test_rows = []
    loss_boot = {}     # (cell, arm_key) -> boot_full_15
    loss_b_store = {}  # (cell, arm_key) -> bool[3,6,N,L]

    eq_fp_boot = {}
    eq_fpr_boot = {}
    eq_fp_meta = {}
    eq_fpr_meta = {}
    lodo_store = {}

    for cell in ALL_CELLS:
        proto = PROTO_FOR_CELL[cell]
        y_te = y_te_by_proto[proto]
        draw = draw_m3 if proto == 'M3ED' else draw_mo
        vc = valid_cfgs['main'][cell]
        prior = np.asarray(vc['prior'], dtype=np.float64)

        core_te, knn_te, p_p0_m2 = load_p0_m1_m2_test(cell)
        cfg_p0 = p3_cfgs[cell]['A0_P0']
        p_base, p_p0_fused = st.fuse((core_te, knn_te, p_p0_m2), cfg_p0['lam'], cfg_p0['w'])
        p_c0 = load_c0_split(cell, 'test', y_te)

        # L0: P0+D2
        b_p0_d2 = st.rank(st.logit(p_p0_fused) - float(cfg_p0['alpha']) * prior,
                          (p_p0_fused > np.asarray(cfg_p0['cuts'])[:, :, None, None]).sum(-1))
        m_l0 = calc_16_metrics(b_p0_d2, p_p0_fused, y_te)
        loss_boot[(cell, 'P0_D2')] = boot_full_15(b_p0_d2, y_te, p_p0_fused, draw)
        loss_b_store[(cell, 'P0_D2')] = b_p0_d2
        if proto == 'M3ED':
            lodo_store[(cell, 'P0_D2')] = (b_p0_d2, p_p0_fused)
        loss_test_rows.append(dict(cell=cell, proto=proto, regime='formal_d2', arm='L0_P0_D2', alpha=float(cfg_p0['alpha']),
                                   rel_dTP_vs_L1_pct='NA', rel_dTP_vs_L2_pct='NA', rel_dTP_vs_L0_pct=0.0, **m_l0))

        # L1 (B1), L2 (B4), L3 (B10) — STRICTLY ZERO TEST EVAL OF B9!
        w_b10_arr = np.array(vc['arms']['B10']['w'], dtype=np.float32)[:, None, None, None]
        a_b10 = float(vc['arms']['B10']['alpha_n2'])
        fused_te_map = {}
        tp_ref_l1 = {}
        tp_ref_l2 = {}

        for arm_label, arm_key in [('L1_B1', 'B1'), ('L2_B4', 'B4'), ('L3_B10', 'B10')]:
            p_m2 = load_archived_m2_split(proto, arm_key, 'test', None)
            w_arr = np.array(vc['arms'][arm_key]['w'], dtype=np.float32)[:, None, None, None]
            a_arm = float(vc['arms'][arm_key]['alpha_n2'])
            p_fused = (1.0 - w_arr) * p_base + w_arr * p_m2
            p_fixed = (1.0 - w_b10_arr) * p_base + w_b10_arr * p_m2
            fused_te_map[arm_key] = (p_fused, a_arm)

            for reg, pu, bu, au in [
                ('raw_m2',        p_m2,    p_m2 > 0.25,                              0.0),
                ('fused_n0',      p_fused, p_fused > 0.25,                           0.0),
                ('fused_n2',      p_fused, apply_native_alpha(p_fused, prior, a_arm), a_arm),
                ('fixed_b10_cfg', p_fixed, apply_native_alpha(p_fixed, prior, a_b10), a_b10),
            ]:
                md = calc_16_metrics(bu, pu, y_te)
                if arm_key == 'B1':
                    tp_ref_l1[reg] = md['TruePairs']
                if arm_key == 'B4':
                    tp_ref_l2[reg] = md['TruePairs']
                rel_l1 = round(100.0 * (md['TruePairs'] - tp_ref_l1[reg]) / max(1e-9, tp_ref_l1[reg]), 3)
                rel_l2 = round(100.0 * (md['TruePairs'] - tp_ref_l2[reg]) / max(1e-9, tp_ref_l2[reg]), 3) if reg in tp_ref_l2 else 'NA'
                rel_l0 = round(100.0 * (md['TruePairs'] - m_l0['TruePairs']) / max(1e-9, m_l0['TruePairs']), 3)
                loss_test_rows.append(dict(cell=cell, proto=proto, regime=reg, arm=arm_label, alpha=au,
                                           rel_dTP_vs_L1_pct=rel_l1, rel_dTP_vs_L2_pct=rel_l2, rel_dTP_vs_L0_pct=rel_l0, **md))
                if reg == 'fused_n2':
                    loss_boot[(cell, f'{arm_key}_N2')] = boot_full_15(bu, y_te, pu, draw)
                    loss_b_store[(cell, f'{arm_key}_N2')] = bu
                    if proto == 'M3ED':
                        lodo_store[(cell, f'{arm_key}_N2')] = (bu, pu)

        # Stage 2: Symmetric Fair Budgets on Test (locked valid thresholds!)
        for mname, p_src, a_src in [
            ('C0',     p_c0,                  0.0),
            ('P0',     p_p0_fused,            float(cfg_p0['alpha'])),
            ('B1_N2',  fused_te_map['B1'][0], fused_te_map['B1'][1]),
            ('B4_N2',  fused_te_map['B4'][0], fused_te_map['B4'][1]),
            ('B10_N2', fused_te_map['B10'][0],fused_te_map['B10'][1]),
        ]:
            cfg_fp = vc['budgets']['Equal_FP'][mname]
            b_fp = apply_budget_thresholds(p_src, prior, a_src, cfg_fp['thresholds'])
            eq_fp_boot[(cell, mname)] = boot_full_15(b_fp, y_te, p_src, draw)
            eq_fp_meta[(cell, mname)] = cfg_fp

            cfg_fpr = vc['budgets']['Equal_FalsePairs'][mname]
            b_fpr = apply_budget_thresholds(p_src, prior, a_src, cfg_fpr['thresholds'])
            eq_fpr_boot[(cell, mname)] = boot_full_15(b_fpr, y_te, p_src, draw)
            eq_fpr_meta[(cell, mname)] = cfg_fpr

    write_csv(DIR / 'loss_direct_test.csv', loss_test_rows)

    # Stage 0 Reproduction Verification
    ref_b10 = dict(Micro=53.599219, Macro=35.314235, mAP=37.405952, Multi=51.577585, TruePairs=584.222222, FalsePairs=3784.314815)
    got_b10 = {m: float(np.mean([loss_boot[(c_, 'B10_N2')][m][0] for c_ in ALL_CELLS])) for m in ref_b10}
    max_repro_err = max(abs(got_b10[m] - ref_b10[m]) for m in ref_b10)
    assert max_repro_err < 1e-5, f'Stage 0 repro mismatch: {max_repro_err}'
    print(f'[Stage 0 Reproduction] B10+N2 ALL-9 matched 6 reference metrics: max_abs_diff = {max_repro_err:.2e}', flush=True)

    # Stage 1 Paired Bootstrap (per-cell + grouped)
    GROUPS_MAIN = {'ALL_9': ALL_CELLS, 'MOSEI_6': ALL_CELLS[:6], 'MOSEI_U_3': ALL_CELLS[:3], 'MOSEI_A_3': ALL_CELLS[3:6], 'M3ED_3': ALL_CELLS[6:]}
    loss_pair_rows = []
    f1_holm_in = []
    for cname, knew, kref in [
        ('B10N2_vs_B1N2', 'B10_N2', 'B1_N2'),
        ('B10N2_vs_B4N2', 'B10_N2', 'B4_N2'),
        ('B4N2_vs_B1N2',  'B4_N2',  'B1_N2'),
        ('B10N2_vs_P0D2', 'B10_N2', 'P0_D2'),
        ('B1N2_vs_P0D2',  'B1_N2',  'P0_D2'),
    ]:
        # Per-cell
        for cell in ALL_CELLS:
            for m in BOOT_METRICS_12:
                vn, vr = loss_boot[(cell, knew)][m], loss_boot[(cell, kref)][m]
                sd = summarize_boot_vec(vn - vr)
                loss_pair_rows.append(dict(scope=cell, contrast=cname, metric=m,
                                           val_new=round(float(vn[0]), 6), val_ref=round(float(vr[0]), 6),
                                           delta=round(sd['delta'], 6), boot_std=round(sd['boot_std'], 6),
                                           lo=round(sd['lo'], 6), hi=round(sd['hi'], 6),
                                           sig=sd['sig'], p_raw=round(sd['p_raw'], 6), n_boot=2000))
        # Grouped
        for gname, gcells in GROUPS_MAIN.items():
            for m in BOOT_METRICS_12:
                vn = np.mean([loss_boot[(c_, knew)][m] for c_ in gcells], axis=0)
                vr = np.mean([loss_boot[(c_, kref)][m] for c_ in gcells], axis=0)
                sd = summarize_boot_vec(vn - vr)
                row = dict(scope=gname, contrast=cname, metric=m,
                           val_new=round(float(vn[0]), 6), val_ref=round(float(vr[0]), 6),
                           delta=round(sd['delta'], 6), boot_std=round(sd['boot_std'], 6),
                           lo=round(sd['lo'], 6), hi=round(sd['hi'], 6),
                           sig=sd['sig'], p_raw=round(sd['p_raw'], 6), n_boot=2000)
                loss_pair_rows.append(row)
                if gname == 'ALL_9' and cname in ('B10N2_vs_B1N2', 'B10N2_vs_B4N2', 'B4N2_vs_B1N2', 'B10N2_vs_P0D2') and m in ('Micro', 'Macro', 'Multi', 'TruePairs', 'FalsePairs'):
                    f1_holm_in.append(dict(family='F1_loss_direct', **row))
    write_csv(DIR / 'loss_paired_bootstrap.csv', loss_pair_rows)

    # Stage 2 Fair Budget Summary CSVs (explicit column names, NA for unavailable CIs!) + Paired Bootstrap
    bud_pair_rows = []
    f2_holm_in = []
    for bmode, bstore, bmeta, out_sum_csv, cost_key, fam_pref in [
        ('Equal_FP',         eq_fp_boot,  eq_fp_meta,  'loss_equal_fp.csv',         'FP',         'EqFP'),
        ('Equal_FalsePairs', eq_fpr_boot, eq_fpr_meta, 'loss_equal_falsepairs.csv', 'FalsePairs', 'EqFPair'),
    ]:
        sum_rows = []
        for gname, gcells in GROUPS_MAIN.items():
            v_c0_cost = np.mean([bstore[(c_, 'C0')][cost_key] for c_ in gcells], axis=0)
            for mname in ('C0', 'P0', 'B1_N2', 'B4_N2', 'B10_N2'):
                v_cost = np.mean([bstore[(c_, mname)][cost_key] for c_ in gcells], axis=0)
                if mname == 'C0':
                    dev_pt, dev_lo, dev_hi = 0.0, 'NA', 'NA'
                else:
                    dsd = summarize_boot_vec(v_cost - v_c0_cost)
                    dev_pt, dev_lo, dev_hi = round(dsd['delta'], 3), round(dsd['lo'], 3), round(dsd['hi'], 3)
                sum_rows.append(dict(
                    group=gname, budget_mode=bmode, model=mname,
                    valid_target_mean=round(float(np.mean([bmeta[(c_, mname)]['valid_target_mean'] for c_ in gcells])), 3),
                    valid_achieved_mean=round(float(np.mean([bmeta[(c_, mname)]['valid_achieved_mean'] for c_ in gcells])), 3),
                    valid_dev_mean=round(float(np.mean([bmeta[(c_, mname)]['valid_dev_mean'] for c_ in gcells])), 3),
                    discrete_unreachable_sc_total=int(sum(bmeta[(c_, mname)]['discrete_unreachable_sc'] for c_ in gcells)),
                    test_actual_cost=round(float(v_cost[0]), 3),
                    test_dev_vs_C0=dev_pt, test_dev_vs_C0_lo=dev_lo, test_dev_vs_C0_hi=dev_hi,
                    Micro=round(float(np.mean([bstore[(c_, mname)]['Micro'][0] for c_ in gcells])), 4),
                    Macro=round(float(np.mean([bstore[(c_, mname)]['Macro'][0] for c_ in gcells])), 4),
                    Multi=round(float(np.mean([bstore[(c_, mname)]['Multi'][0] for c_ in gcells])), 4),
                    TruePairs=round(float(np.mean([bstore[(c_, mname)]['TruePairs'][0] for c_ in gcells])), 3),
                    FalsePairs=round(float(np.mean([bstore[(c_, mname)]['FalsePairs'][0] for c_ in gcells])), 3),
                    FP=round(float(np.mean([bstore[(c_, mname)]['FP'][0] for c_ in gcells])), 3),
                    PairPrec=round(float(np.mean([bstore[(c_, mname)]['PairPrec'][0] for c_ in gcells])), 4),
                    PairRec=round(float(np.mean([bstore[(c_, mname)]['PairRec'][0] for c_ in gcells])), 4),
                ))
            for knew, kref in [
                ('B10_N2', 'B1_N2'), ('B10_N2', 'B4_N2'), ('B4_N2', 'B1_N2'),
                ('B10_N2', 'P0'), ('B10_N2', 'C0'), ('B1_N2', 'P0'),
            ]:
                cname = f'{fam_pref}_{knew.replace("_", "")}_vs_{kref.replace("_", "")}'
                for m in ('Micro', 'Macro', 'Multi', 'TruePairs', 'FalsePairs', 'FP', 'PairPrec', 'PairRec'):
                    vn = np.mean([bstore[(c_, knew)][m] for c_ in gcells], axis=0)
                    vr = np.mean([bstore[(c_, kref)][m] for c_ in gcells], axis=0)
                    sd = summarize_boot_vec(vn - vr)
                    row = dict(group=gname, budget_mode=bmode, contrast=cname, metric=m,
                               val_new=round(float(vn[0]), 6), val_ref=round(float(vr[0]), 6),
                               delta=round(sd['delta'], 6), boot_std=round(sd['boot_std'], 6),
                               lo=round(sd['lo'], 6), hi=round(sd['hi'], 6),
                               sig=sd['sig'], p_raw=round(sd['p_raw'], 6), n_boot=2000)
                    bud_pair_rows.append(row)
                    if gname == 'ALL_9' and knew == 'B10_N2' and kref in ('B1_N2', 'B4_N2', 'P0') and m in ('Micro', 'Macro', 'Multi', 'TruePairs'):
                        f2_holm_in.append(dict(family='F2_loss_budget', scope=gname, contrast=cname, metric=m,
                                               val_new=row['val_new'], val_ref=row['val_ref'], delta=row['delta'],
                                               boot_std=row['boot_std'], lo=row['lo'], hi=row['hi'],
                                               sig=row['sig'], p_raw=row['p_raw'], n_boot=2000))
        write_csv(DIR / out_sum_csv, sum_rows)
    write_csv(DIR / 'loss_budget_paired.csv', bud_pair_rows)

    # =========================================================================
    # Stage 3 (Locked Test): External 6-Cell Transfer (MERP-U2 x3, RAMer-inspired x3)
    # =========================================================================
    ext_sum_rows = []
    ext_boot = {}
    ext_fixed_rows = []

    for ek, spec in EXT_SPECS.items():
        d = spec['dir']
        proto = spec['proto']
        y_te = y_te_by_proto[proto]
        draw = draw_m3 if proto == 'M3ED' else draw_mo
        evc = valid_cfgs['external'][ek]
        prior = np.asarray(evc['prior'], dtype=np.float64)

        p_c0 = np.broadcast_to(np.load(d / 'base_test.npz')['p'][:6].astype(np.float32)[None], (3, 6, len(y_te), y_te.shape[1])).copy()
        core = np.stack([np.load(d / f's{s}_test.npz')['core'][:6] for s in SEEDS]).astype(np.float32)
        knn = np.stack([np.load(d / f's{s}_test.npz')['prior'][:6] for s in SEEDS]).astype(np.float32)
        p_m1, _ = st.fuse((core, knn, p_c0), evc['lam'], [0.0, 0.0, 0.0])
        p_b10 = load_archived_m2_split(proto, 'B10', 'test', None)

        w_e2 = np.array(evc['w_e2'], dtype=np.float32)[:, None, None, None]
        p_e2 = (1.0 - w_e2) * p_c0 + w_e2 * p_b10
        w_e4 = np.array(evc['w_e4'], dtype=np.float32)[:, None, None, None]
        p_e4 = (1.0 - w_e4) * p_m1 + w_e4 * p_b10

        arms_ext = [
            ('E0_C0',        p_c0, p_c0 > 0.25,                                       0.0),
            ('E1_M1',        p_m1, p_m1 > 0.25,                                       0.0),
            ('E2_C0_B10_N2', p_e2, apply_native_alpha(p_e2, prior, evc['alpha_e2']),  evc['alpha_e2']),
            ('E3_M1_B10_N0', p_e4, p_e4 > 0.25,                                       0.0),
            ('E4_M1_B10_N2', p_e4, apply_native_alpha(p_e4, prior, evc['alpha_e4']),  evc['alpha_e4']),
            ('E4_FIXED_016', p_e4, apply_native_alpha(p_e4, prior, 0.16),             0.16),
        ]
        for akey, pu, bu, au in arms_ext:
            bd = boot_full_15(bu, y_te, pu, draw)
            ext_boot[(ek, akey)] = bd
            if proto == 'M3ED' and akey in ('E0_C0', 'E2_C0_B10_N2', 'E3_M1_B10_N0', 'E4_M1_B10_N2'):
                lodo_store[(ek, akey)] = (bu, pu)
            md = calc_16_metrics(bu, pu, y_te)
            ext_sum_rows.append(dict(ext_cell=ek, family=spec['family'], identity=spec['identity'], proto=proto,
                                     arm=akey, alpha=au, **md))

    write_csv(DIR / 'external_transfer_summary.csv', ext_sum_rows)

    ext_pair_rows = []
    ext_strong_rows = []
    f3_holm_in = []
    f4_holm_in = []

    EXT_SCOPES = [
        ('merp_U', ['merp_U']), ('merp_A', ['merp_A']), ('merp_M', ['merp_M']),
        ('ram_U',  ['ram_U']),  ('ram_A',  ['ram_A']),  ('ram_M',  ['ram_M']),
        ('MERP_3', ['merp_U', 'merp_A', 'merp_M']),
        ('RAMer_3',['ram_U',  'ram_A',  'ram_M']),
    ]
    for sname, scells in EXT_SCOPES:
        for cname, knew, kref in [
            ('E4_vs_E0',        'E4_M1_B10_N2', 'E0_C0'),
            ('E4_vs_E2',        'E4_M1_B10_N2', 'E2_C0_B10_N2'),
            ('E4_vs_E3',        'E4_M1_B10_N2', 'E3_M1_B10_N0'),
            ('E4FIX_vs_E4',     'E4_FIXED_016', 'E4_M1_B10_N2'),
            ('E4FIX_vs_E0',     'E4_FIXED_016', 'E0_C0'),
        ]:
            for m in ('Micro', 'Macro', 'mAP', 'Multi', 'TruePairs', 'FalsePairs', 'PairPrec', 'PairRec', 'MeanPredK'):
                vn = np.mean([ext_boot[(c_, knew)][m] for c_ in scells], axis=0)
                vr = np.mean([ext_boot[(c_, kref)][m] for c_ in scells], axis=0)
                sd = summarize_boot_vec(vn - vr)
                row = dict(scope=sname, contrast=cname, metric=m,
                           val_new=round(float(vn[0]), 6), val_ref=round(float(vr[0]), 6),
                           delta=round(sd['delta'], 6), boot_std=round(sd['boot_std'], 6),
                           lo=round(sd['lo'], 6), hi=round(sd['hi'], 6),
                           sig=sd['sig'], p_raw=round(sd['p_raw'], 6), n_boot=2000)
                if cname in ('E4_vs_E0', 'E4_vs_E2', 'E4_vs_E3'):
                    ext_pair_rows.append(row)
                if cname == 'E4_vs_E2':
                    ext_strong_rows.append(row)
                if cname in ('E4FIX_vs_E4', 'E4FIX_vs_E0'):
                    ext_fixed_rows.append(row)
                if sname == 'MERP_3' and cname in ('E4_vs_E0', 'E4_vs_E2', 'E4_vs_E3') and m in ('Micro', 'Macro', 'Multi', 'TruePairs', 'FalsePairs'):
                    f3_holm_in.append(dict(family='F3_merp_transfer', **row))
                if sname == 'RAMer_3' and cname in ('E4_vs_E0', 'E4_vs_E2', 'E4_vs_E3') and m in ('Micro', 'Macro', 'Multi', 'TruePairs', 'FalsePairs'):
                    f4_holm_in.append(dict(family='F4_ramer_supplement', **row))

    write_csv(DIR / 'external_transfer_paired.csv', ext_pair_rows)
    write_csv(DIR / 'external_strong_baseline.csv', ext_strong_rows)
    write_csv(DIR / 'external_fixed_alpha.csv', ext_fixed_rows)

    # =========================================================================
    # Stage 5: Four-Family Holm-Bonferroni + M3ED 11-Drama LODO + Indep Check
    # =========================================================================
    holm_all = []
    for fam_rows in (f1_holm_in, f2_holm_in, f3_holm_in, f4_holm_in):
        holm_all.extend(apply_holm_family(fam_rows))
    write_csv(DIR / 'holm_correction.csv', holm_all)

    # M3ED 11-Drama LODO (main 3 backbones + external merp_M & ram_M)
    dramas = sorted(set(str(x) for x in g_te_by_proto['M3ED']))
    y_m3 = y_te_by_proto['M3ED']
    g_m3 = np.array([str(x) for x in g_te_by_proto['M3ED']])
    lodo_rows = []
    for cell in ALL_CELLS[6:]:
        for cname, kn, kr in [('B10N2_vs_B1N2', 'B10_N2', 'B1_N2'), ('B10N2_vs_B4N2', 'B10_N2', 'B4_N2'), ('B10N2_vs_P0D2', 'B10_N2', 'P0_D2')]:
            bn, pn = lodo_store[(cell, kn)]
            br, pr = lodo_store[(cell, kr)]
            for dr in dramas:
                keep = g_m3 != dr
                mn = c.calc_metrics(bn[:, :, keep, :], y_m3[keep], pn[:, :, keep, :])
                mr = c.calc_metrics(br[:, :, keep, :], y_m3[keep], pr[:, :, keep, :])
                lodo_rows.append(dict(cell=cell, contrast=cname, dropped_drama=dr,
                                      dMicro=round(float(mn['Micro'] - mr['Micro']), 4),
                                      dMacro=round(float(mn['Macro'] - mr['Macro']), 4),
                                      dMulti=round(float(mn['Multi'] - mr['Multi']), 4),
                                      dTruePairs=round(float(mn['TruePairs'] - mr['TruePairs']), 3),
                                      dFalsePairs=round(float(mn['FalsePairs'] - mr['FalsePairs']), 3)))
    for ek in ('merp_M', 'ram_M'):
        for cname, kn, kr in [('E4_vs_E0', 'E4_M1_B10_N2', 'E0_C0'), ('E4_vs_E2', 'E4_M1_B10_N2', 'E2_C0_B10_N2'), ('E4_vs_E3', 'E4_M1_B10_N2', 'E3_M1_B10_N0')]:
            bn, pn = lodo_store[(ek, kn)]
            br, pr = lodo_store[(ek, kr)]
            for dr in dramas:
                keep = g_m3 != dr
                mn = c.calc_metrics(bn[:, :, keep, :], y_m3[keep], pn[:, :, keep, :])
                mr = c.calc_metrics(br[:, :, keep, :], y_m3[keep], pr[:, :, keep, :])
                lodo_rows.append(dict(cell=ek, contrast=cname, dropped_drama=dr,
                                      dMicro=round(float(mn['Micro'] - mr['Micro']), 4),
                                      dMacro=round(float(mn['Macro'] - mr['Macro']), 4),
                                      dMulti=round(float(mn['Multi'] - mr['Multi']), 4),
                                      dTruePairs=round(float(mn['TruePairs'] - mr['TruePairs']), 3),
                                      dFalsePairs=round(float(mn['FalsePairs'] - mr['FalsePairs']), 3)))
    write_csv(DIR / 'm3ed_lodo.csv', lodo_rows)

    # Independent Pure-NumPy Bootstrap Cross-Check
    indep_chk = {}
    for cname, kn, kr in [('B10N2_vs_B1N2', 'B10_N2', 'B1_N2'), ('B10N2_vs_P0D2', 'B10_N2', 'P0_D2')]:
        ind = independent_numpy_boot_check({c_: loss_b_store[(c_, kn)] for c_ in ALL_CELLS},
                                           {c_: loss_b_store[(c_, kr)] for c_ in ALL_CELLS},
                                           y_te_by_proto, g_te_by_proto)
        indep_chk[cname] = {}
        for m in ('Micro', 'Macro', 'TruePairs', 'FalsePairs'):
            rm = [r for r in loss_pair_rows if r['scope'] == 'ALL_9' and r['contrast'] == cname and r['metric'] == m][0]
            err = max(abs(ind[m]['lo'] - rm['lo']), abs(ind[m]['hi'] - rm['hi']))
            assert err < 1e-5, f'Independent Bootstrap mismatch {cname}/{m}: {err}'
            indep_chk[cname][m] = dict(max_ci_diff=err, ci=[round(ind[m]['lo'], 6), round(ind[m]['hi'], 6)])

    (DIR / 'reproduction_check.json').write_text(json.dumps(dict(
        stage0_b10_n2_ref=ref_b10,
        stage0_b10_n2_got={k: round(v, 6) for k, v in got_b10.items()},
        stage0_max_abs_diff=max_repro_err,
        independent_bootstrap_crosscheck=indep_chk,
    ), indent=2))
    print(f'[Independent Bootstrap Cross-Check] PASSED (< 1e-5) on {list(indep_chk.keys())}', flush=True)

    # Stage 4 GPU Efficiency & Resource Audit
    run_stage4_efficiency_audit()
    print(f'\n[DONE Stage B] All evaluations, transfers, stats & GPU benchmarks completed in {time.time() - t0:.1f}s!', flush=True)


if __name__ == '__main__':
    main()
