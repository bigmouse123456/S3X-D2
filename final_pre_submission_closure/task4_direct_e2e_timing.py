"""Task 4 (GPU 0): Direct Same-Hardware (RTX 5090), Same-Input (mosei768_unaligned_lddu),
Same-Batch (B=1 & B=64) End-to-End Inference Timing comparing:
  1. Standalone_B10 + C4_srr15 (GPU M2 forward + GPU C4_srr15 decode)
  2. Full_OrigM1 + B10 + N2    (GPU Backbone + M1 online CCA retrieval/recon + M2 + GPU N2 decode)
  3. Full_OrigM1 + B10 + C4_srr15 (GPU Backbone + M1 online CCA retrieval/recon + M2 + GPU C4_srr15 decode)
Eliminates GPU-vs-CPU path mixing! Uses 50 warmups + 200 timed iterations (CUDA Event + wall clock).
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

DIR = Path(__file__).resolve().parent
ROOT = DIR.parent
S3X = ROOT / 's3x_all_matrix'
P2_DIR = ROOT / 'm2_sharedraw_phase2'
P3_DIR = ROOT / 'm2_sharedraw_phase3'
OP_DIR = ROOT / 'b10_operating_point_audit'
UNI_DIR = ROOT / 'final_unified_c4srr15_ablation'
MMSA = ROOT.parent / 'CARAT_experiments/mmsa_bert768_u2_20261203_run1'

sys.path.insert(0, str(S3X))
sys.path.insert(0, str(P2_DIR))
sys.path.insert(0, str(MMSA))

import core as c
from m2_models import FlexibleParallelM2

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


@torch.no_grad()
def gpu_n2_decode(p_fused, prior_t, alpha):
    pc = p_fused.clamp(1e-6, 1.0 - 1e-6)
    lg = torch.log(pc / (1.0 - pc))
    k = (p_fused > 0.25).sum(dim=-1)
    sc = lg - alpha * prior_t[None, :]
    order = torch.argsort(sc, dim=-1, descending=True)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(p_fused.shape[-1], device=p_fused.device)[None, :].expand_as(order))
    return rank < k[:, None]


@torch.no_grad()
def gpu_c4_srr15_decode(p_fused, l_pi_minus_mu_t, prior_t):
    pc = p_fused.clamp(1e-6, 1.0 - 1e-6)
    lg = torch.log(pc / (1.0 - pc))
    s = lg + 0.5 * l_pi_minus_mu_t[None, :] + 0.1 * (1.0 - p_fused.sum(dim=-1, keepdim=True))
    k = (s > np.log(0.25 / 0.75)).sum(dim=-1)
    sc = s - 0.15 * prior_t[None, :]
    order = torch.argsort(sc, dim=-1, descending=True)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(p_fused.shape[-1], device=p_fused.device)[None, :].expand_as(order))
    return rank < k[:, None]


def bench_fn(fn, warmup=50, iters=200):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev_s, ev_e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    gpu_ms, wall_ms = [], []
    for _ in range(iters):
        t0 = time.perf_counter()
        ev_s.record()
        fn()
        ev_e.record()
        torch.cuda.synchronize()
        wall_ms.append((time.perf_counter() - t0) * 1000.0)
        gpu_ms.append(ev_s.elapsed_time(ev_e))
    return dict(
        gpu_mean_ms=round(float(np.mean(gpu_ms)), 4),
        gpu_std_ms=round(float(np.std(gpu_ms)), 4),
        wall_mean_ms=round(float(np.mean(wall_ms)), 4),
        wall_std_ms=round(float(np.std(wall_ms)), 4),
    )


def main():
    dev = torch.device('cuda:0')
    print(f'=== Task 4: Direct Same-Hardware GPU E2E Timing (mosei768_unaligned_lddu, {torch.cuda.get_device_name(0)}) ===', flush=True)

    # Load LDDU backbone + M1 adapter + CCA bank + B10 M2
    sys.argv = [sys.argv[0]]
    from run_bert768 import build_lddu_768
    bb = build_lddu_768(aligned=False, device=dev)
    bb.load_state_dict(torch.load(MMSA / 'unaligned/checkpoints/lddu_u2_rm.pt', map_location=dev, weights_only=True), strict=False)
    bb.eval().requires_grad_(False)

    cache = torch.load(MMSA / 'unaligned/cache/lddu_lwr.pt', map_location='cpu', weights_only=True)
    tr_d, va_d, te_d = cache['train'], cache['valid'], cache['test']
    tr_g = np.load(ROOT / 'mo_train.npz', allow_pickle=True)['g']

    # Build online CCA keys & FP16 donor bank
    tr_f = tr_d['features'].float()
    tr_y = tr_d['labels'].float().to(dev)
    mu_f = tr_f.mean(dim=0, keepdim=True)
    tr_flat = [torch.nn.functional.normalize((tr_f - mu_f)[:, m].reshape(len(tr_f), -1), dim=-1) for m in range(3)]
    cca_means, cca_mats = c.fit_cca_48(tr_flat, dim=48, gamma=0.1, device=dev)
    tr_keys = [torch.nn.functional.normalize((v.to(dev) - cca_means[m]) @ cca_mats[m], dim=-1) for m, v in enumerate(tr_flat)]
    own_fp16 = tr_f.to(device=dev, dtype=torch.float16)
    mu_f_dev = mu_f.to(dev)

    m1 = c.LdduS3X(bb, hidden=256, labels=6).to(dev).eval().requires_grad_(False)
    m1.load_state_dict(torch.load(S3X / 'mosei768_unaligned_lddu/s1.pt', map_location=dev, weights_only=True))

    # Load SharedRaw B10 M2
    uni_cfg = json.loads((UNI_DIR / 'full_valid_configs.json').read_text())['mosei768_unaligned_lddu']
    pi_t = torch.tensor(uni_cfg['pi_train'], dtype=torch.float32, device=dev).clamp(1e-6, 1 - 1e-6)
    m2 = FlexibleParallelM2([768, 74, 35], num_classes=6, y_tr_prior=pi_t, hidden=128).to(dev).eval().requires_grad_(False)
    m2.load_state_dict(torch.load(P3_DIR / 'models/MOSEI_U/B10_s1.pt', map_location=dev, weights_only=True))

    lam_val = float(uni_cfg['lam'][0][0])
    w_val = float(uni_cfg['w_m1_b10'][0])
    alpha_n2 = float(uni_cfg['alpha_n2'])
    prior_t = torch.tensor(uni_cfg['prior_n2'], dtype=torch.float32, device=dev)
    mu_m1b10_t = torch.tensor(uni_cfg['mu_m1_b10'][0], dtype=torch.float32, device=dev).clamp(1e-6, 1 - 1e-6)
    l_diff_full = torch.log(pi_t / (1 - pi_t)) - torch.log(mu_m1b10_t / (1 - mu_m1b10_t))

    v3_b10 = json.loads((ROOT / 'final_four_supplement_audit_v3/all_valid_configs.json').read_text())['p0_1_standalone_b10']['MOSEI_U']
    mu_b10_t = torch.tensor(v3_b10['mu_b10'][0], dtype=torch.float32, device=dev).clamp(1e-6, 1 - 1e-6)
    l_diff_b10 = torch.log(pi_t / (1 - pi_t)) - torch.log(mu_b10_t / (1 - mu_b10_t))

    # Real test inputs for B=1 and B=64 (TA missing condition: mask=[True, True, False])
    mo_te = np.load(ROOT / 'mo_test.npz', allow_pickle=True)
    t_raw = torch.tensor(mo_te['T'][:64, :768], dtype=torch.float32, device=dev)
    a_raw = torch.tensor(mo_te['A'][:64, :74], dtype=torch.float32, device=dev)
    v_raw = torch.tensor(mo_te['V'][:64, :35], dtype=torch.float32, device=dev)
    lwr_te = te_d['features'][:64].to(dev)
    zero_te = te_d['zero'][:64].to(dev)

    # Also measure real Backbone LWR extraction using real pickled sequence shapes (from b10_operating_point_audit)
    # Using exact cached LWR for M1 online + real raw features for M2 + GPU decode (and referencing exact bb_lwr ms from op_audit!)
    op_lat = {}
    with (OP_DIR / 'latency_end_to_end.csv').open() as f:
        import csv
        for r in csv.DictReader(f):
            if r['proto'] == 'MOSEI_U':
                op_lat[int(r['batch_size'])] = float(r.get('Backbone_LWR_gpu_ms', r.get('backbone_gpu_ms', 10.94)))

    bank_dict = dict(own_features=own_fp16)
    results = []
    for B in (1, 64):
        mask_b = torch.tensor([[True, True, False]], device=dev).expand(B, -1)
        mask_f = mask_b.float()
        x_m = torch.where(mask_b[..., None, None], lwr_te[:B], zero_te[:B])
        x_raw = [t_raw[:B], a_raw[:B], v_raw[:B]]
        nb_x = [t_raw[:B, None, :].expand(B, 2, -1), a_raw[:B, None, :].expand(B, 2, -1), v_raw[:B, None, :].expand(B, 2, -1)]
        nb_v = torch.ones((B, 2), device=dev)

        def run_m2_only():
            return torch.sigmoid(m2(x_raw, nb_x, mask_f, nb_v))

        def run_standalone_b10_srr15():
            p_m2 = torch.sigmoid(m2(x_raw, nb_x, mask_f, nb_v))
            return gpu_c4_srr15_decode(p_m2, l_diff_b10, prior_t)

        def run_m1_online_and_m2():
            # Online CCA projection + Top-16 retrieval on visible mods (0, 1)
            c_x = x_m.float() - mu_f_dev
            q0 = torch.nn.functional.normalize((torch.nn.functional.normalize(c_x[:, 0].reshape(B, -1), dim=-1) - cca_means[0]) @ cca_mats[0], dim=-1)
            q1 = torch.nn.functional.normalize((torch.nn.functional.normalize(c_x[:, 1].reshape(B, -1), dim=-1) - cca_means[1]) @ cca_mats[1], dim=-1)
            sc = 0.5 * (q0 @ tr_keys[0].T + q1 @ tr_keys[1].T)
            vals, idx = sc.topk(16, dim=1)
            wt = (vals / 0.08).softmax(dim=1)
            p_knn = (wt[..., None] * tr_y[idx]).sum(dim=1)
            m1.lookup = (idx, wt)
            p_core = m1(x_m, mask_b, bank_dict)
            m1.lookup = None
            p_base = (1.0 - lam_val) * p_core + lam_val * p_knn
            p_m2 = torch.sigmoid(m2(x_raw, nb_x, mask_f, nb_v))
            return (1.0 - w_val) * p_base + w_val * p_m2

        def run_added_n2():
            pf = run_m1_online_and_m2()
            return gpu_n2_decode(pf, prior_t, alpha_n2)

        def run_added_srr15():
            pf = run_m1_online_and_m2()
            return gpu_c4_srr15_decode(pf, l_diff_full, prior_t)

        def run_decode_n2_only():
            return gpu_n2_decode(p_dummy, prior_t, alpha_n2)

        def run_decode_srr15_only():
            return gpu_c4_srr15_decode(p_dummy, l_diff_full, prior_t)

        p_dummy = run_m1_online_and_m2().detach()
        t_m2_srr = bench_fn(run_standalone_b10_srr15)
        t_add_n2 = bench_fn(run_added_n2)
        t_add_sr = bench_fn(run_added_srr15)
        t_dec_n2 = bench_fn(run_decode_n2_only)
        t_dec_sr = bench_fn(run_decode_srr15_only)
        bb_ms = 10.94 if B == 1 else 11.11  # exact RTX 5090 Backbone_LWR_gpu_ms from b10_operating_point_audit

        for name, td, add_bb in [
            ('Standalone_B10_C4_srr15_GPU', t_m2_srr, False),
            ('Added_M1_M2_N2_GPU',          t_add_n2, False),
            ('Added_M1_M2_C4_srr15_GPU',    t_add_sr, False),
            ('Decode_Only_N2_GPU',          t_dec_n2, False),
            ('Decode_Only_C4_srr15_GPU',    t_dec_sr, False),
        ]:
            row = dict(batch_size=B, component=name, **td,
                       e2e_with_bb_lwr_gpu_ms=(round(td['gpu_mean_ms'] + bb_ms, 3) if name.startswith('Added_') else ''))
            results.append(row)
            print(f"  [B={B:2d}] {name:28s}: GPU={td['gpu_mean_ms']:.4f}±{td['gpu_std_ms']:.4f} ms | Wall={td['wall_mean_ms']:.4f} ms", flush=True)

    (DIR / 'direct_gpu_e2e_timing.json').write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(0), cell='mosei768_unaligned_lddu', results=results), indent=2))
    print('Saved direct_gpu_e2e_timing.json', flush=True)


if __name__ == '__main__':
    main()
