import os as _os
from pathlib import Path as _Path
_WORKSPACE = _Path(_os.environ.get('S3X_WORKSPACE', _Path(__file__).resolve().parents[2])).expanduser().resolve()
"""Run S3-X + Q0 on MOSEI 768-d (Aligned/Unaligned x CARAT/LDDU/TAILOR).

Usage:
  CUDA_VISIBLE_DEVICES=0 python run_mosei768.py --cell unaligned_lddu
  CUDA_VISIBLE_DEVICES=0 python run_mosei768.py --cell unaligned_tailor
  CUDA_VISIBLE_DEVICES=0 python run_mosei768.py --cell aligned_carat
  CUDA_VISIBLE_DEVICES=0 python run_mosei768.py --cell aligned_lddu
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from core import (
    ROOT, OUT_ROOT, FIX6, MODE_MASKS, PLAN,
    build_m1_bank_and_donors, CaratS3X, LdduS3X, TailorS3X,
    train_s3x_3seed, predict_s3x, fit_q0_config, apply_q0_config,
    calc_metrics, group_bootstrap_ci, write_json, sha256,
)

MMSA_ROOT = Path(str(_WORKSPACE / 'CARAT_experiments/mmsa_bert768_u2_20261203_run1'))
TAILOR_DUAL = ROOT / 'tailor_dual'


def load_c0_probs(cell):
    """Load locked C0/U2 base predictions [1, 6, N, L] for val & test."""
    if cell in ('aligned_carat', 'unaligned_carat'):
        z = np.load(MMSA_ROOT / cell.split('_')[0] / 'probs/carat_c0_u2.npz')
        return np.stack([z[f'valid_{c}'] for c in FIX6])[None], np.stack([z[f'test_{c}'] for c in FIX6])[None]
    elif cell == 'aligned_lddu':
        z = np.load(MMSA_ROOT / 'aligned/probs/lddu_u2_rm.npz')
        return np.stack([z[f'valid_{c}'] for c in FIX6])[None], np.stack([z[f'test_{c}'] for c in FIX6])[None]
    elif cell == 'unaligned_lddu':
        z = np.load(MMSA_ROOT / 'unaligned/probs/lddu_u2_rm.npz')
        return np.stack([z[f'valid_{c}'] for c in FIX6])[None], np.stack([z[f'test_{c}'] for c in FIX6])[None]
    elif cell == 'unaligned_tailor':
        va = np.load(TAILOR_DUAL / 'mo/U2_valid.npz')['p'][:6][None]
        te = np.load(TAILOR_DUAL / 'mo/U2_test.npz')['p'][:6][None]
        return va, te
    raise ValueError(cell)


def load_m3_probs(cell):
    """Load locked M3 Clean_Causal predictions [3, 6, N, L] for val & test."""
    if cell in ('unaligned_carat', 'aligned_carat', 'aligned_lddu', 'unaligned_lddu'):
        hdir = ROOT / 'final_clean' / cell
        va = np.stack([np.load(hdir / f'Clean_Causal{s}_valid.npz')['p'][:6] for s in (1, 2, 3)])
        te = np.stack([np.load(hdir / f'Clean_Causal{s}_test.npz')['p'][:6] for s in (1, 2, 3)])
        return va, te
    elif cell == 'unaligned_tailor':
        hdir = TAILOR_DUAL / 'mo'
        va = np.stack([np.load(hdir / f'Causal{s}_valid.npz')['p'][:6] for s in (1, 2, 3)])
        te = np.stack([np.load(hdir / f'Causal{s}_test.npz')['p'][:6] for s in (1, 2, 3)])
        return va, te
    raise ValueError(cell)


def load_backend_and_cache(cell, device):
    if cell in ('aligned_carat', 'unaligned_carat'):
        sys.argv = [sys.argv[0]]
        sys.path.insert(0, str(MMSA_ROOT))
        from backbones import build_carat_768
        from models.alpha_es_neighbors import FrozenAlphaReplay
        model, _ = build_carat_768(aligned=(cell == "aligned_carat"), device=device)
        ckpt = torch.load(MMSA_ROOT / cell.split('_')[0] / 'checkpoints/carat_c0_u2.pt', map_location=device, weights_only=True)
        model.load_state_dict(ckpt, strict=False)
        model.eval().requires_grad_(False)
        backend = FrozenAlphaReplay(model)
        cache = torch.load(MMSA_ROOT / cell.split('_')[0] / 'cache/carat_lsr.pt', map_location='cpu', weights_only=True)
        make_net = lambda: CaratS3X(backend, hidden=256, labels=6)
        return make_net, backend, cache['train'], cache['valid'], cache['test']

    elif cell in ('aligned_lddu', 'unaligned_lddu'):
        sys.argv = [sys.argv[0]]
        sys.path.insert(0, str(MMSA_ROOT))
        from backbones import build_lddu_768
        split_name = 'aligned' if cell == 'aligned_lddu' else 'unaligned'
        model = build_lddu_768(aligned=(split_name == 'aligned'), device=device)
        ckpt = torch.load(MMSA_ROOT / split_name / 'checkpoints/lddu_u2_rm.pt', map_location=device, weights_only=True)
        model.load_state_dict(ckpt, strict=False)
        model.eval().requires_grad_(False)
        cache = torch.load(MMSA_ROOT / split_name / 'cache/lddu_lwr.pt', map_location='cpu', weights_only=True)
        make_net = lambda: LdduS3X(model, hidden=256, labels=6)
        return make_net, None, cache['train'], cache['valid'], cache['test']

    elif cell == 'unaligned_tailor':
        import os
        os.environ['DS'] = 'mo'
        sys.path.insert(0, str(TAILOR_DUAL))
        import native as t_nat
        model = t_nat.build_tailor(device)
        ckpt = torch.load(TAILOR_DUAL / 'mo/base.pt', map_location=device, weights_only=True)
        model.load_state_dict(ckpt, strict=False)
        model.eval().requires_grad_(False)
        tr = torch.load(TAILOR_DUAL / 'mo/train.pt', map_location='cpu', weights_only=True)
        va = torch.load(TAILOR_DUAL / 'mo/valid.pt', map_location='cpu', weights_only=True)
        te = torch.load(TAILOR_DUAL / 'mo/test.pt', map_location='cpu', weights_only=True)
        make_net = lambda: TailorS3X(model, hidden=256, labels=6)
        return make_net, None, tr, va, te

    raise ValueError(cell)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cell', required=True, choices=['unaligned_carat', 'aligned_carat', 'aligned_lddu', 'unaligned_lddu', 'unaligned_tailor'])
    args = ap.parse_args()
    cell = args.cell
    t0 = time.time()
    device = torch.device('cuda:0')
    out_dir = OUT_ROOT / f'mosei768_{cell}'
    if (out_dir / 'LOCK.json').exists():
        raise FileExistsError(f'Output already sealed: {out_dir}')
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f'=== Running MOSEI 768-d S3-X + Q0: {cell} ===', flush=True)
    make_net, backend, tr_d, va_d, te_d = load_backend_and_cache(cell, device)

    # Video groups for cross-video M1 exclusion & Bootstrap
    tr_g = np.load(ROOT / 'mo_train.npz')['g']
    te_g = np.load(ROOT / 'mo_test.npz')['g']
    assert len(tr_g) == len(tr_d['labels']) and len(te_g) == len(te_d['labels'])

    # Build M1 cross-video CCA Top-16 donors
    bank = build_m1_bank_and_donors(tr_d, va_d, te_d, device, train_gids=tr_g,
                                    gamma=PLAN['cca_gamma'], cca_dim=PLAN['cca_dim'],
                                    k=PLAN['k'], temp=PLAN['retrieval_temp'])

    # Train S3-X (3 seeds, 18 epochs)
    val_cores, param_count = train_s3x_3seed(make_net, backend, tr_d, va_d, bank, out_dir, device)

    # Load M3 & C0 probs
    val_m3, test_m3 = load_m3_probs(cell)
    c0_val, c0_test = load_c0_probs(cell)
    val_y = va_d['labels'].numpy().astype(int)
    te_y = te_d['labels'].numpy().astype(int)
    tr_y = tr_d['labels'].numpy().astype(int)

    # Validation-only Q0 calibration
    cfg = fit_q0_config(val_cores, bank['va_knn'], val_m3, val_y, tr_y, has_m3=True)
    cfg['cell'] = cell
    cfg['params'] = int(param_count)
    write_json(out_dir / 'config.json', cfg)

    # Write LOCK.json BEFORE test inference
    lock_files = {}
    for s in (1, 2, 3):
        for fn in (f's{s}.pt', f's{s}_valid.npz'):
            p = out_dir / fn
            lock_files[fn] = sha256(p)
    lock_files['config.json'] = sha256(out_dir / 'config.json')
    write_json(out_dir / 'LOCK.json', dict(cell=cell, files=lock_files, timestamp=time.strftime('%Y-%m-%d %H:%M:%S')))

    # Single-pass test inference
    test_cores = []
    for s in (1, 2, 3):
        net = make_net().to(device)
        net.load_state_dict(torch.load(out_dir / f's{s}.pt', map_location=device, weights_only=True))
        te_p = predict_s3x(net, backend, bank, te_d, bank['te_lookup'], device)
        np.savez_compressed(out_dir / f's{s}_test.npz', core=te_p.astype(np.float32), prior=bank['te_knn'].astype(np.float32))
        test_cores.append(te_p)
    test_cores = np.stack(test_cores, axis=0)

    # Evaluate & Bootstrap CIs
    dec = apply_q0_config(test_cores, bank['te_knn'], test_m3, cfg)
    c0_b = c0_test > 0.25

    res = dict(
        cell=cell,
        params=int(param_count),
        C0=calc_metrics(c0_b, te_y, c0_test),
        S3X_A=calc_metrics(dec['A'], te_y, dec['base_p']),
        S3X_Q0B=calc_metrics(dec['Q0B'], te_y, dec['fused_p']),
        S3X_Q0C=calc_metrics(dec['Q0C'], te_y, dec['fused_p']),
        CI_Q0B_vs_C0=group_bootstrap_ci(dec['Q0B'], c0_b, te_y, te_g),
        CI_Q0C_vs_C0=group_bootstrap_ci(dec['Q0C'], c0_b, te_y, te_g),
        CI_Q0C_vs_Q0B=group_bootstrap_ci(dec['Q0C'], dec['Q0B'], te_y, te_g),
        elapsed_sec=round(time.time() - t0, 1),
    )
    write_json(out_dir / 'summary.json', res)
    print(f'=== DONE {cell} ({res["elapsed_sec"]}s) ===', flush=True)
    for k in ('C0', 'S3X_A', 'S3X_Q0B', 'S3X_Q0C'):
        m = res[k]
        print(f'  {k:8s}: Micro={m["Micro"]:.3f} Macro={m["Macro"]:.3f} Multi={m["Multi"]:.3f} FP={m["FP"]:.1f} FP_pair={m["FalsePairs"]:.1f} CoRec={m["CoRec"]:.3f} NT_Co={m["NT_Co"]:.3f} mAP={m["mAP"]:.3f}', flush=True)


if __name__ == '__main__':
    main()
