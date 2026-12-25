"""Stage C (Locked Real Prediction Replay, Storage, Parameter Breakdown & End-to-End GPU Timing):
- Verifies 100% of LOCK.json with ZERO skips!
- Replays REAL MOSEI_U LDDU, MOSEI_A LDDU, and M3ED LDDU using exact core.py, run_bert768.py, run_lddu_m1m3.py, run_m3ed.py.
- Stage 6: Verifies exact prediction consistency against archived p_core, p_knn, p_m2, p_fused, K_native, final_prediction
           -> real_prediction_replay.csv.
- Exact storage (tensor.numel() * tensor.element_size()) -> retrieval_storage_corrected.csv.
- Exact parameter breakdown (backbone, M1 cross_base, M1 copied head, M1 buffers, M2 B10, M3 N2) -> parameter_breakdown_corrected.csv.
- Stage 7: Real GPU CUDA-Event + CPU wall-clock timing across ALL 6 missing conditions (TA, TV, AV, T, A, V)
           at B=1 and B=64 (50 warmup, 200 timed reps) for Online Retrieval, Precomputed Lookup & End-to-End
           with isolated VRAM measurement -> latency_online.csv, latency_precomputed.csv, latency_end_to_end.csv, memory_corrected.csv.
"""
import csv
import importlib.util
import inspect
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

DIR = Path(__file__).resolve().parent
ROOT = DIR.parent
P2_DIR = ROOT / 'm2_sharedraw_phase2'
P3_DIR = ROOT / 'm2_sharedraw_phase3'
TA_DIR = ROOT / 'b10_n2_transfer_audit'
S3X = ROOT / 's3x_all_matrix'
AUDIT = ROOT / 's3x_all_matrix_audit'
MMSA_ROOT = Path('/home/lyz/CARAT_experiments/mmsa_bert768_u2_20261203_run1')
MMSA_PROC = Path('/home/lyz/datasets/CMU-MOSEI/mmsa_bert/Processed')

sys.path.insert(0, str(S3X))
sys.path.insert(0, str(AUDIT))
sys.path.insert(0, str(P2_DIR))
sys.path.insert(0, str(P3_DIR))
sys.path.insert(0, str(ROOT / 'serial_m1_m2_phase2'))
sys.path.insert(0, str(DIR))

import core as c
import stats as st
from data_loader import build_mosei_history, build_m3ed_history  # also applies FP64 memory-efficient CCA patch!
from raw_data_audit import mean_pool_nonzero
from m2_models import FlexibleParallelM2
from stageA_valid_and_lock import sha256_file, write_csv, apply_native_alpha

_spec_m3 = importlib.util.spec_from_file_location('run_m3ed_mod', S3X / 'run_m3ed.py')
_m3_mod = importlib.util.module_from_spec(_spec_m3)
_spec_m3.loader.exec_module(_m3_mod)
standardize_utt_for_backbone = _m3_mod.standardize_utt_for_backbone
extract_lddu_m3ed = _m3_mod.extract_lddu_m3ed

torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32 = False


def verify_lock_strict():
    lock_p = DIR / 'LOCK.json'
    assert lock_p.is_file(), 'LOCK.json missing!'
    lock = json.loads(lock_p.read_text())
    files = lock['files']
    verified = 0
    for key, expected in files.items():
        if key.startswith('asset::'):
            raw_k = key[7:]
            fp = Path(raw_k) if raw_k.startswith('/') else (ROOT / raw_k)
        else:
            fp = DIR / key
        assert fp.is_file(), f'Locked file missing: {key}'
        actual = sha256_file(fp)
        assert actual == expected, f'LOCK SHA256 mismatch for {key}'
        verified += 1
    assert verified == len(files) and verified > 0
    print(f'[LOCK VERIFIED Stage C] {verified}/{len(files)} files passed SHA256 check with ZERO skips!', flush=True)


def cuda_and_wall_time(fn, warmup: int = 50, iters: int = 200):
    torch.cuda.synchronize()
    for _ in range(warmup):
        _ = fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated()

    ev_s = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ev_e = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    wall_ms = np.empty(iters, dtype=np.float64)
    for i in range(iters):
        t0 = time.perf_counter()
        ev_s[i].record()
        _ = fn()
        ev_e[i].record()
        torch.cuda.synchronize()
        wall_ms[i] = (time.perf_counter() - t0) * 1000.0

    gpu_ms = np.array([s.elapsed_time(e) for s, e in zip(ev_s, ev_e)], dtype=np.float64)
    peak_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
    inc_mb = max(0.0, (torch.cuda.max_memory_allocated() - base_mem) / (1024.0 ** 2))
    return dict(
        gpu_median_ms=float(np.median(gpu_ms)),
        gpu_mean_ms=float(np.mean(gpu_ms)),
        gpu_p95_ms=float(np.percentile(gpu_ms, 95)),
        wall_median_ms=float(np.median(wall_ms)),
        wall_p95_ms=float(np.percentile(wall_ms, 95)),
        peak_vram_mb=float(peak_mb),
        inc_vram_mb=float(inc_mb),
    )


@torch.no_grad()
def extract_mosei_lddu_lwr(model, pkl_split, aligned: bool, device, bs=128):
    """Exact MMSABertSplit + extract_lddu_lwr from run_bert768.py & run_lddu_m1m3.py returning [N, 3, 6, 256] (T, A, V)."""
    model.eval()
    T = torch.tensor(np.nan_to_num(np.asarray(pkl_split['text'], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0))
    A_np = np.asarray(pkl_split['audio'], dtype=np.float32).copy()
    A_np[A_np == -np.inf] = 0.0
    A = torch.tensor(np.nan_to_num(A_np, nan=0.0, posinf=0.0, neginf=0.0))
    V = torch.tensor(np.nan_to_num(np.asarray(pkl_split['vision'], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0))
    t_len = T.shape[1]
    va_mask_len = V.shape[1] if aligned else 50
    t_m = torch.ones((len(T), t_len), dtype=torch.long)
    a_m = torch.ones((len(T), va_mask_len), dtype=torch.long)
    v_m = torch.ones((len(T), va_mask_len), dtype=torch.long)
    lbl_in = torch.arange(6, dtype=torch.long, device=device)

    feats = []
    for ids in torch.arange(len(T)).split(bs):
        B = len(ids)
        tb, tmb = T[ids].to(device), t_m[ids].to(device)
        vb, vmb = V[ids].to(device), v_m[ids].to(device)
        ab, amb = A[ids].to(device), a_m[ids].to(device)
        lf = model.embedding_layer(lbl_in.unsqueeze(0).expand(B, -1))
        to, vo, ao = model.get_text_visual_audio_output(model.text_norm(tb), tmb, model.visual_norm(vb), vmb, model.audio_norm(ab), amb)
        l_vat = model.label_wise_attention(lf, vo, ao, to)
        feats.append(torch.stack((l_vat[2], l_vat[1], l_vat[0]), dim=1).cpu())
    return torch.cat(feats, dim=0), (T, t_m, V, v_m, A, a_m)


@torch.no_grad()
def build_online_bank_with_cca(tr_f_cpu, tr_y_np, va_f_cpu, te_f_cpu, tr_g, device):
    """Exact core.py build_m1_bank_and_donors while ALSO retaining mu, cca_means, cca_mats, tr_keys for REAL online retrieval!"""
    tr_f = tr_f_cpu.float()
    tr_y = torch.tensor(tr_y_np, dtype=torch.float32, device=device)
    mu = tr_f.mean(dim=0, keepdim=True)  # [1, 3, L, D]

    def flat_norm(feats):
        cf = feats.float() - mu
        return [F.normalize(cf[:, m].reshape(len(feats), -1), dim=-1) for m in range(3)]

    tr_flat = flat_norm(tr_f)
    means, mats = c.fit_cca_48(tr_flat, dim=48, gamma=0.1, device=device)

    def embed_views(flat_list):
        return [F.normalize((v.to(device) - means[m]) @ mats[m], dim=-1) for m, v in enumerate(flat_list)]

    tr_keys = embed_views(tr_flat)  # 3 x [N_tr, 48] FP32
    te_keys = embed_views(flat_norm(te_f_cpu))

    # Precompute test lookup (exact core.py FIX6)
    n_te = len(te_f_cpu)
    te_sel = torch.zeros((8, n_te, 16), dtype=torch.long, device=device)
    te_w = torch.zeros((8, n_te, 16), dtype=torch.float32, device=device)
    te_knn = torch.zeros((6, n_te, tr_y.shape[1]), dtype=torch.float32, device=device)
    for ci, cname in enumerate(c.FIX6):
        j = int(c.mask_code(c.MODE_MASKS[cname][None]))
        mods = [m for m, ch in enumerate('TAV') if ch in cname]
        for ids in torch.arange(n_te).split(256):
            ids_d = ids.to(device)
            score = sum(te_keys[m][ids_d] @ tr_keys[m].T for m in mods) / len(mods)
            vals, idx = score.topk(16, dim=1)
            wt = (vals / 0.08).softmax(dim=1)
            te_sel[j, ids_d] = idx
            te_w[j, ids_d] = wt
            te_knn[ci, ids_d] = (wt[..., None] * tr_y[idx]).sum(dim=1)

    return dict(
        own_features=tr_f.to(device=device, dtype=torch.float16),
        train_labels=tr_y,
        mu=mu.to(device=device, dtype=torch.float32),
        cca_means=[m.to(device) for m in means],
        cca_mats=[m.to(device) for m in mats],
        tr_keys=tr_keys,
        te_lookup=(te_sel, te_w),
        te_knn=te_knn.cpu().numpy(),
    )


def run_cell_audit(proto: str, cell: str, device, ta_cfg, p3_cfg):
    print(f'\n=== Real Inference & Efficiency Audit: {proto} ({cell}) ===', flush=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # 1. Load real backbone, real inputs, real features & real M2 raw features
    if proto.startswith('MOSEI'):
        is_aligned = (proto == 'MOSEI_A')
        pkl_name = 'aligned_50.pkl' if is_aligned else 'unaligned_50.pkl'
        with (MMSA_PROC / pkl_name).open('rb') as f:
            pkl = pickle.load(f)
        mo_tr = np.load(ROOT / 'mo_train.npz', allow_pickle=True)
        mo_te = np.load(ROOT / 'mo_test.npz', allow_pickle=True)
        y_tr, g_tr = mo_tr['y'].astype(int), mo_tr['g']
        y_te = mo_te['y'].astype(int)
        L, dims_m2 = 6, [768, 74, 35]

        sys.argv = [sys.argv[0]]
        if str(MMSA_ROOT) not in sys.path:
            sys.path.insert(0, str(MMSA_ROOT))
        from run_bert768 import build_lddu_768
        bb_model = build_lddu_768(aligned=is_aligned, device=device)
        ckpt_p = MMSA_ROOT / ('aligned' if is_aligned else 'unaligned') / 'checkpoints/lddu_u2_rm.pt'
        bb_model.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=True), strict=False)
        bb_model.eval().requires_grad_(False)

        tr_f, _ = extract_mosei_lddu_lwr(bb_model, pkl['train'], is_aligned, device)
        te_f, raw_te_seq = extract_mosei_lddu_lwr(bb_model, pkl['test'], is_aligned, device)

        # Real M2 normalized raw inputs + history on test
        nb_te_i, nb_te_v, _, _, _ = build_mosei_history('test')
        norm = torch.load(P2_DIR / 'models' / f'{proto}_raw_norm.pt', map_location='cpu', weights_only=False)
        X_m2_te = [
            torch.tensor((mean_pool_nonzero(pkl['test'][k]) - norm['means'][m]) / norm['stds'][m], dtype=torch.float32, device=device)
            for m, k in zip('TAV', ('text', 'audio', 'vision'))
        ]
    else:
        raw_u = {sp: dict(np.load(ROOT / f'utt_{sp}.npz', allow_pickle=True)) for sp in ('train', 'valid', 'test')}
        y_tr, g_tr = raw_u['train']['y'].astype(int), raw_u['train']['g']
        y_te = raw_u['test']['y'].astype(int)
        L, dims_m2 = 7, [768, 342, 1024]

        sys.path.insert(0, str(ROOT / 'context_backbone'))
        from run import build_backbone
        bb_out = build_backbone('m3_lddu')
        bb_model = (bb_out[0] if isinstance(bb_out, tuple) else bb_out).to(device)
        ckpt = torch.load(ROOT / 'context_backbone_v2/m3_lddu/B0_native1.pt', map_location=device, weights_only=False)
        st_bb = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
        bb_model.load_state_dict(st_bb, strict=False)
        bb_model.eval().requires_grad_(False)

        X_splits = standardize_utt_for_backbone(raw_u)
        caches, _ = extract_lddu_m3ed(bb_model, X_splits, device)
        tr_f, te_f = caches['train']['features'], caches['test']['features']
        X_te_u = X_splits['test'][0]
        raw_te_seq = (X_te_u[0], torch.ones((len(y_te), 1), dtype=torch.long),
                      X_te_u[2], torch.ones((len(y_te), 1), dtype=torch.long),
                      X_te_u[1], torch.ones((len(y_te), 1), dtype=torch.long))

        nb_te_i, nb_te_v, _, _, _ = build_m3ed_history('test')
        norm = torch.load(P2_DIR / 'models/M3ED_raw_norm.pt', map_location='cpu', weights_only=False)
        X_m2_te = [
            torch.tensor((raw_u['test'][m].astype(np.float32) - norm['means'][m]) / norm['stds'][m], dtype=torch.float32, device=device)
            for m in 'TAV'
        ]

    # 2. Build real M1 bank + load real LdduS3X (s1.pt) + real M2 B10 (B10_s1.pt)
    bank = build_online_bank_with_cca(tr_f, y_tr, None, te_f, g_tr, device)

    m1_net = c.LdduS3X(bb_model, hidden=256, labels=L).to(device)
    m1_sd = torch.load(S3X / cell / 's1.pt', map_location=device, weights_only=True)
    m1_net.load_state_dict(m1_sd, strict=True)
    m1_net.eval()

    m2_net = FlexibleParallelM2(dims_m2, L, torch.full((L,), 0.2, device=device), hidden=128).to(device)
    m2_sd = torch.load(P3_DIR / 'models' / proto / 'B10_s1.pt', map_location=device, weights_only=True)
    m2_net.load_state_dict(m2_sd, strict=True)
    m2_net.eval()

    # 3. Exact Parameter Breakdown (Backbone, M1 cross_base, M1 copied head, M1 buffers, M2, M3)
    bb_total = sum(p.numel() for p in bb_model.parameters())
    bb_bufs = sum(b.numel() for b in bb_model.buffers())
    m1_cb_params = sum(p.numel() for n, p in m1_net.named_parameters() if n.startswith('cross_base.'))
    m1_head_params = sum(p.numel() for n, p in m1_net.named_parameters() if not n.startswith('cross_base.'))
    m1_bufs = sum(b.numel() for b in m1_net.buffers())
    m2_params = sum(p.numel() for p in m2_net.parameters())
    m2_bufs = sum(b.numel() for b in m2_net.buffers())

    param_rows = [
        dict(proto=proto, cell=cell, component='Backbone_LDDU_Frozen', total_params=bb_total, newly_trained_params=0,
             copied_head_params=0, frozen_params=bb_total, buffers_numel=bb_bufs, non_param_scalars=0),
        dict(proto=proto, cell=cell, component='M1_cross_base_New', total_params=m1_cb_params, newly_trained_params=m1_cb_params,
             copied_head_params=0, frozen_params=0, buffers_numel=0, non_param_scalars=2),
        dict(proto=proto, cell=cell, component='M1_Copied_LDDU_Head', total_params=m1_head_params, newly_trained_params=m1_head_params,
             copied_head_params=m1_head_params, frozen_params=0, buffers_numel=m1_bufs, non_param_scalars=0),
        dict(proto=proto, cell=cell, component='M2_SharedRaw_B10', total_params=m2_params, newly_trained_params=m2_params,
             copied_head_params=0, frozen_params=0, buffers_numel=m2_bufs, non_param_scalars=1),
        dict(proto=proto, cell=cell, component='M3_NativeK_N2', total_params=0, newly_trained_params=0,
             copied_head_params=0, frozen_params=0, buffers_numel=0, non_param_scalars=1),
        dict(proto=proto, cell=cell, component='Full_Added_M1_M2_M3', total_params=m1_cb_params + m1_head_params + m2_params,
             newly_trained_params=m1_cb_params + m1_head_params + m2_params, copied_head_params=m1_head_params,
             frozen_params=0, buffers_numel=m1_bufs + m2_bufs, non_param_scalars=4),
        dict(proto=proto, cell=cell, component='Full_System_EndToEnd', total_params=bb_total + m1_cb_params + m1_head_params + m2_params,
             newly_trained_params=m1_cb_params + m1_head_params + m2_params, copied_head_params=m1_head_params,
             frozen_params=bb_total, buffers_numel=bb_bufs + m1_bufs + m2_bufs, non_param_scalars=4),
    ]

    # 4. Exact Retrieval Storage Breakdown (actual tensor.numel() * tensor.element_size())
    def mb(t):
        return (t.numel() * t.element_size()) / (1024.0 ** 2)

    s_own = mb(bank['own_features'])
    s_keys = sum(mb(k) for k in bank['tr_keys'])
    s_lbl = mb(bank['train_labels'])
    s_mu = mb(bank['mu'])
    s_cca_m = sum(mb(m) for m in bank['cca_means'])
    s_cca_w = sum(mb(w) for w in bank['cca_mats'])
    s_lkp_idx = mb(bank['te_lookup'][0])
    s_lkp_w = mb(bank['te_lookup'][1])
    min_online_mb = s_own + s_keys + s_lbl + s_mu + s_cca_m + s_cca_w
    precomp_extra_mb = s_lkp_idx + s_lkp_w

    storage_rows = [
        dict(proto=proto, cell=cell, tensor_name='own_features_fp16', shape=str(tuple(bank['own_features'].shape)), dtype=str(bank['own_features'].dtype), size_mib=round(s_own, 4), category='online_bank_required'),
        dict(proto=proto, cell=cell, tensor_name='cca_train_keys_3x48', shape=f"3x{tuple(bank['tr_keys'][0].shape)}", dtype=str(bank['tr_keys'][0].dtype), size_mib=round(s_keys, 4), category='online_bank_required'),
        dict(proto=proto, cell=cell, tensor_name='train_labels', shape=str(tuple(bank['train_labels'].shape)), dtype=str(bank['train_labels'].dtype), size_mib=round(s_lbl, 4), category='online_bank_required'),
        dict(proto=proto, cell=cell, tensor_name='train_feature_mean_mu', shape=str(tuple(bank['mu'].shape)), dtype=str(bank['mu'].dtype), size_mib=round(s_mu, 4), category='online_bank_required'),
        dict(proto=proto, cell=cell, tensor_name='cca_view_means', shape=f"3x{tuple(bank['cca_means'][0].shape)}", dtype=str(bank['cca_means'][0].dtype), size_mib=round(s_cca_m, 4), category='online_bank_required'),
        dict(proto=proto, cell=cell, tensor_name='cca_proj_mats', shape=f"3x{tuple(bank['cca_mats'][0].shape)}", dtype=str(bank['cca_mats'][0].dtype), size_mib=round(s_cca_w, 4), category='online_bank_required'),
        dict(proto=proto, cell=cell, tensor_name='TOTAL_MIN_ONLINE_BANK', shape='sum', dtype='mixed_fp16_fp32', size_mib=round(min_online_mb, 4), category='summary_online'),
        dict(proto=proto, cell=cell, tensor_name='precomp_test_lookup_idx', shape=str(tuple(bank['te_lookup'][0].shape)), dtype=str(bank['te_lookup'][0].dtype), size_mib=round(s_lkp_idx, 4), category='precomputed_extra'),
        dict(proto=proto, cell=cell, tensor_name='precomp_test_lookup_w', shape=str(tuple(bank['te_lookup'][1].shape)), dtype=str(bank['te_lookup'][1].dtype), size_mib=round(s_lkp_w, 4), category='precomputed_extra'),
        dict(proto=proto, cell=cell, tensor_name='TOTAL_PRECOMPUTED_EXTRA', shape='sum', dtype='int64_fp32', size_mib=round(precomp_extra_mb, 4), category='summary_precomputed'),
    ]

    # 5. Stage 6: REAL Prediction Replay Consistency Check (Seed 1, all 6 Fix6 conditions)
    n_te = len(y_te)
    p_core_live = np.zeros((6, n_te, L), dtype=np.float32)
    p_knn_live = bank['te_knn'].astype(np.float32)
    p_m2_live = np.zeros((6, n_te, L), dtype=np.float32)
    nb_i_t = torch.tensor(nb_te_i, dtype=torch.long, device=device)
    nb_v_t = torch.tensor(nb_te_v, dtype=torch.float32, device=device)

    with torch.no_grad():
        for ci, cname in enumerate(c.FIX6):
            avail = c.MODE_MASKS[cname].to(device)
            j = int(c.mask_code(avail[None]))
            m_f = avail.float()[None].expand(n_te, 3)
            for ids in torch.arange(n_te).split(256):
                ids_d = ids.to(device)
                f_b = te_f[ids].to(device)
                m1_net.lookup = (bank['te_lookup'][0][j, ids_d], bank['te_lookup'][1][j, ids_d])
                out_m1 = m1_net(f_b, avail[None].expand(len(ids), 3), bank, exclude_ids=None)
                p_core_live[ci, ids] = out_m1.cpu().numpy()
                xb = [t[ids_d] for t in X_m2_te]
                nbx = [t[nb_i_t[ids_d]] for t in X_m2_te]
                p_m2_live[ci, ids] = torch.sigmoid(m2_net(xb, nbx, m_f[ids_d], nb_v_t[ids_d])).cpu().numpy()

    # Compare against archived s1_test.npz & B10_s1_test.npz
    arch_m1 = np.load(S3X / cell / 's1_test.npz')
    p_core_arch = arch_m1['core'][:6].astype(np.float32)
    p_knn_arch = arch_m1['prior'][:6].astype(np.float32)
    p_m2_arch = np.load(P3_DIR / 'models' / proto / 'B10_s1_test.npz')['p'][:6].astype(np.float32)

    lam_s1 = p3_cfg['A0_P0']['lam'][0]
    w_s1 = float(ta_cfg['arms']['B10']['w'][0])
    prior = np.asarray(ta_cfg['prior'], dtype=np.float64)
    alpha_n2 = float(ta_cfg['arms']['B10']['alpha_n2'])

    # Exact st.fuse formula for seed 1 (lam has 2 entries: [lam_2mod, lam_1mod])
    lam_c = np.array([lam_s1[0] if len(cn) == 2 else lam_s1[1] for cn in c.FIX6], dtype=np.float32)[:, None, None]
    p_base_live = (1.0 - lam_c) * p_core_live + lam_c * p_knn_live
    p_base_arch = (1.0 - lam_c) * p_core_arch + lam_c * p_knn_arch
    p_fused_live = (1.0 - w_s1) * p_base_live + w_s1 * p_m2_live
    p_fused_arch = (1.0 - w_s1) * p_base_arch + w_s1 * p_m2_arch

    b_live = apply_native_alpha(p_fused_live[None], prior, alpha_n2)[0]
    b_arch = apply_native_alpha(p_fused_arch[None], prior, alpha_n2)[0]
    k_live = (p_fused_live > 0.25).sum(axis=-1)
    k_arch = (p_fused_arch > 0.25).sum(axis=-1)

    m_live = c.calc_metrics(b_live[None], y_te, p_fused_live[None])
    m_arch = c.calc_metrics(b_arch[None], y_te, p_fused_arch[None])

    replay_row = dict(
        proto=proto, cell=cell, seed=1,
        p_core_max_err=round(float(np.abs(p_core_live - p_core_arch).max()), 7),
        p_core_mae=round(float(np.abs(p_core_live - p_core_arch).mean()), 7),
        p_knn_max_err=round(float(np.abs(p_knn_live - p_knn_arch).max()), 7),
        p_knn_mae=round(float(np.abs(p_knn_live - p_knn_arch).mean()), 7),
        p_m2_max_err=round(float(np.abs(p_m2_live - p_m2_arch).max()), 7),
        p_m2_mae=round(float(np.abs(p_m2_live - p_m2_arch).mean()), 7),
        p_fused_max_err=round(float(np.abs(p_fused_live - p_fused_arch).max()), 7),
        p_fused_mae=round(float(np.abs(p_fused_live - p_fused_arch).mean()), 7),
        k_native_exact_match_rate=round(float((k_live == k_arch).mean()), 6),
        final_label_set_match_rate=round(float((b_live == b_arch).all(axis=-1).mean()), 6),
        micro_repro_diff=round(abs(float(m_live['Micro'] - m_arch['Micro'])), 6),
        macro_repro_diff=round(abs(float(m_live['Macro'] - m_arch['Macro'])), 6),
    )
    print(f"  [Replay Check {proto:7s}] core_mae={replay_row['p_core_mae']:.2e} knn_mae={replay_row['p_knn_mae']:.2e} "
          f"m2_mae={replay_row['p_m2_mae']:.2e} label_match={replay_row['final_label_set_match_rate']:.5f} "
          f"dMi={replay_row['micro_repro_diff']:.5f} dMa={replay_row['macro_repro_diff']:.5f}", flush=True)

    # 6. Stage 7: Real GPU Timing across ALL 6 missing conditions x B=1 & B=64
    prior_t = torch.tensor(prior, dtype=torch.float32, device=device)
    lbl_in = torch.arange(L, dtype=torch.long, device=device)

    lat_on_rows, lat_pre_rows, lat_e2e_rows, mem_rows = [], [], [], []
    T_seq, tm_seq, V_seq, vm_seq, A_seq, am_seq = raw_te_seq

    for bs in (1, 64):
        idx_b = torch.arange(bs, dtype=torch.long)
        idx_b_d = idx_b.to(device)
        tb, tmb = T_seq[idx_b].to(device), tm_seq[idx_b].to(device)
        vb, vmb = V_seq[idx_b].to(device), vm_seq[idx_b].to(device)
        ab, amb = A_seq[idx_b].to(device), am_seq[idx_b].to(device)
        f_b = te_f[idx_b].to(device)
        x_m2_b = [t[idx_b_d] for t in X_m2_te]
        nb_i_b = nb_i_t[idx_b_d]
        nb_v_b = nb_v_t[idx_b_d]

        for ci, cname in enumerate(c.FIX6):
            avail = c.MODE_MASKS[cname].to(device)
            avail_b = avail[None].expand(bs, 3)
            m_f_b = avail.float()[None].expand(bs, 3)
            j = int(c.mask_code(avail[None]))
            mods = [m for m, ch in enumerate('TAV') if ch in cname]
            lam_v = float(lam_s1[0] if len(cname) == 2 else lam_s1[1])

            # 1) Backbone missing-modality LWR feature extraction
            @torch.inference_mode()
            def fn_bb_extract():
                lf = bb_model.embedding_layer(lbl_in.unsqueeze(0).expand(bs, -1))
                to, vo, ao = bb_model.get_text_visual_audio_output(
                    bb_model.text_norm(tb), tmb, bb_model.visual_norm(vb), vmb, bb_model.audio_norm(ab), amb
                )
                l_vat = bb_model.label_wise_attention(lf, vo, ao, to)
                return torch.stack((l_vat[2], l_vat[1], l_vat[0]), dim=1)

            # 2) Complete M1 ONLINE retrieval + reconstruction + real LDDU downstream head
            @torch.inference_mode()
            def fn_m1_online(obs_lwr=f_b):
                cf = obs_lwr.float() - bank['mu']
                score = 0.0
                for m in mods:
                    flat = F.normalize(cf[:, m].reshape(bs, -1), dim=-1)
                    qk = F.normalize((flat - bank['cca_means'][m]) @ bank['cca_mats'][m], dim=-1)
                    score = score + (qk @ bank['tr_keys'][m].T)
                score = score / float(len(mods))
                vals, idx = score.topk(16, dim=1)
                wt = (vals / 0.08).softmax(dim=1)
                p_knn = (wt[..., None] * bank['train_labels'][idx]).sum(dim=1)
                m1_net.lookup = (idx, wt)
                p_core = m1_net(obs_lwr, avail_b, bank, exclude_ids=None)
                return p_core, p_knn

            # 3) Complete M1 PRECOMPUTED lookup + reconstruction + real LDDU downstream head
            pre_idx = bank['te_lookup'][0][j, idx_b_d]
            pre_w = bank['te_lookup'][1][j, idx_b_d]

            @torch.inference_mode()
            def fn_m1_precomp(obs_lwr=f_b):
                p_knn = (pre_w[..., None] * bank['train_labels'][pre_idx]).sum(dim=1)
                m1_net.lookup = (pre_idx, pre_w)
                p_core = m1_net(obs_lwr, avail_b, bank, exclude_ids=None)
                return p_core, p_knn

            # 4) M2 history gather + real FlexibleParallelM2 forward
            @torch.inference_mode()
            def fn_m2():
                nbx = [t[nb_i_b] for t in X_m2_te]
                return torch.sigmoid(m2_net(x_m2_b, nbx, m_f_b, nb_v_b))

            # 5) M3 real fusion + Native-K N2 decode
            pc0, pk0 = fn_m1_precomp()
            pm0 = fn_m2()

            @torch.inference_mode()
            def fn_m3_n2(p_core=pc0, p_knn=pk0, p_m2=pm0):
                p_base = (1.0 - lam_v) * p_core + lam_v * p_knn
                pf = (1.0 - w_s1) * p_base + w_s1 * p_m2
                k = (pf > 0.25).sum(dim=-1)
                adj = torch.logit(pf.clamp(1e-6, 1.0 - 1e-6)) - alpha_n2 * prior_t
                order = torch.argsort(adj, dim=-1, descending=True)
                ranks = torch.argsort(order, dim=-1)
                return ranks < k.unsqueeze(-1)

            # 6) Added modules online / precomputed
            @torch.inference_mode()
            def fn_added_online():
                pc, pk = fn_m1_online(f_b)
                pm = fn_m2()
                return fn_m3_n2(pc, pk, pm)

            @torch.inference_mode()
            def fn_added_precomp():
                pc, pk = fn_m1_precomp(f_b)
                pm = fn_m2()
                return fn_m3_n2(pc, pk, pm)

            # 7) REAL End-to-End (Backbone LWR + M1 + M2 + M3)
            @torch.inference_mode()
            def fn_e2e_online():
                lwr = fn_bb_extract()
                pc, pk = fn_m1_online(lwr)
                pm = fn_m2()
                return fn_m3_n2(pc, pk, pm)

            @torch.inference_mode()
            def fn_e2e_precomp():
                lwr = fn_bb_extract()
                pc, pk = fn_m1_precomp(lwr)
                pm = fn_m2()
                return fn_m3_n2(pc, pk, pm)

            t_bb   = cuda_and_wall_time(fn_bb_extract)
            t_m1o  = cuda_and_wall_time(fn_m1_online)
            t_m1p  = cuda_and_wall_time(fn_m1_precomp)
            t_m2   = cuda_and_wall_time(fn_m2)
            t_m3   = cuda_and_wall_time(fn_m3_n2)
            t_ao   = cuda_and_wall_time(fn_added_online)
            t_ap   = cuda_and_wall_time(fn_added_precomp)
            t_e2eo = cuda_and_wall_time(fn_e2e_online)
            t_e2ep = cuda_and_wall_time(fn_e2e_precomp)

            def _row(comp, td):
                return dict(
                    proto=proto, cell=cell, batch_size=bs, cond=cname, component=comp,
                    gpu_median_ms=round(td['gpu_median_ms'], 4), gpu_mean_ms=round(td['gpu_mean_ms'], 4),
                    gpu_p95_ms=round(td['gpu_p95_ms'], 4),
                    wall_median_ms=round(td['wall_median_ms'], 4), wall_p95_ms=round(td['wall_p95_ms'], 4),
                    throughput_sps=round(bs / (td['gpu_median_ms'] / 1000.0), 1),
                )

            lat_on_rows.extend([_row('M1_Online', t_m1o), _row('M2_Hist_Fwd', t_m2), _row('M3_Fuse_N2', t_m3), _row('Added_Online', t_ao)])
            lat_pre_rows.extend([_row('M1_Precomp', t_m1p), _row('M2_Hist_Fwd', t_m2), _row('M3_Fuse_N2', t_m3), _row('Added_Precomp', t_ap)])
            lat_e2e_rows.extend([_row('Backbone_LWR', t_bb), _row('EndToEnd_Online', t_e2eo), _row('EndToEnd_Precomp', t_e2ep)])

            if ci == 0:  # record memory breakdown once per (proto, bs) on TA
                for comp, td in [
                    ('Backbone_LWR', t_bb), ('M1_Online', t_m1o), ('M1_Precomp', t_m1p),
                    ('M2_Hist_Fwd', t_m2), ('M3_Fuse_N2', t_m3),
                    ('Added_Online', t_ao), ('EndToEnd_Online', t_e2eo),
                ]:
                    mem_rows.append(dict(proto=proto, cell=cell, batch_size=bs, component=comp,
                                         peak_vram_mb=round(td['peak_vram_mb'], 2), inc_vram_mb=round(td['inc_vram_mb'], 2)))

        print(f"  [Timing {proto:7s} B={bs:2d} TA] BB={t_bb['gpu_median_ms']:.2f}ms | M1_on={t_m1o['gpu_median_ms']:.2f}ms M1_pre={t_m1p['gpu_median_ms']:.2f}ms | "
              f"M2={t_m2['gpu_median_ms']:.2f}ms M3={t_m3['gpu_median_ms']:.2f}ms | E2E_on={t_e2eo['gpu_median_ms']:.2f}ms", flush=True)

    # Free GPU memory cleanly before next protocol
    del bb_model, m1_net, m2_net, bank
    torch.cuda.empty_cache()
    return replay_row, param_rows, storage_rows, lat_on_rows, lat_pre_rows, lat_e2e_rows, mem_rows


def main():
    t_start = time.time()
    verify_lock_strict()
    device = torch.device('cuda:0')

    ta_cfgs = json.loads((TA_DIR / 'valid_configs.json').read_text())['main']
    p3_cfgs = json.loads((P3_DIR / 'calibration_configs.json').read_text())

    replays, params, storages, lon, lpre, le2e, mems = [], [], [], [], [], [], []
    for proto, cell in [
        ('MOSEI_U', 'mosei768_unaligned_lddu'),
        ('MOSEI_A', 'mosei768_aligned_lddu'),
        ('M3ED',    'm3ed_lddu'),
    ]:
        rp, pr, sr, lo, lp, le, mm = run_cell_audit(proto, cell, device, ta_cfgs[cell], p3_cfgs[cell])
        replays.append(rp)
        params.extend(pr)
        storages.extend(sr)
        lon.extend(lo)
        lpre.extend(lp)
        le2e.extend(le)
        mems.extend(mm)

    write_csv(DIR / 'real_prediction_replay.csv', replays)
    write_csv(DIR / 'parameter_breakdown_corrected.csv', params)
    write_csv(DIR / 'retrieval_storage_corrected.csv', storages)
    write_csv(DIR / 'latency_online.csv', lon)
    write_csv(DIR / 'latency_precomputed.csv', lpre)
    write_csv(DIR / 'latency_end_to_end.csv', le2e)
    write_csv(DIR / 'memory_corrected.csv', mems)
    print(f'\n[DONE Stage C] Real prediction replay, storage & end-to-end GPU timing completed in {time.time() - t_start:.1f}s!', flush=True)


if __name__ == '__main__':
    main()
