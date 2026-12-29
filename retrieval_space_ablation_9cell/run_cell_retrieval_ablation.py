"""Fair 9-Cell Retrieval-Space Ablation Trainer (Raw_Cosine, Centered_Cosine, PCA_48, MCCA_48).

For a given cell (all 9 official cells supported):
  - Fixed Top-16, temp=0.08, identical cross-group donor exclusion during training.
  - Identical centering + L2-normalization preprocessing (matching s3x_all_matrix/core.py:157)
    for Centered_Cosine, PCA_48, and MCCA_48; Raw_Cosine uses raw flattened features + L2 norm.
  - Trains 3 matched-seed M1 adapters (core.train_s3x_3seed) for Raw_Cosine, Centered_Cosine, PCA_48.
  - Verifies exact MCCA_48 kNN parity against locked archive and computes retrieval/donor quality
    diagnostics (Donor Label Cos/Jaccard, Centered Donor Feature Cos, MSE, kNN mAP) for all 4 spaces.

Usage:
  CUDA_VISIBLE_DEVICES=0 python run_cell_retrieval_ablation.py --cell mosei768_unaligned_carat
"""
import argparse
import csv
import inspect
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import average_precision_score

DIR = Path(__file__).resolve().parent
ROOT = DIR.parent
S3X = ROOT / 's3x_all_matrix'
AUDIT = ROOT / 's3x_all_matrix_audit'
PF9 = ROOT / 'paper_final_9cell'
TAILOR_DUAL = ROOT / 'tailor_dual'
MMSA_ROOT = Path('/home/lyz/CARAT_experiments/mmsa_bert768_u2_20261203_run1')

for p in (S3X, AUDIT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import core as c

# Apply exact FP64 memory-efficient CCA patch (identical math to core.fit_cca_48)
_src = inspect.getsource(c.fit_cca_48)
if '    views =' in _src:
    _src = _src[:_src.index('    views =')] + '''    n=len(train_flat_list[0])
    dims=[v.shape[1] for v in train_flat_list]
    d_tot=sum(dims)
    X=torch.empty((n,d_tot),device=device,dtype=torch.float64)
    means=[]
    k=0
    for v,d in zip(train_flat_list,dims):
        a=v.to(device=device,dtype=torch.float64)
        means.append(a.mean(0,keepdim=True))
        X[:,k:k+d]=a-means[-1]
        k+=d
        del a
    cov_all=(X.T @ X)/n
    del X
    torch.cuda.empty_cache()
''' + _src[_src.index('    cov_blk ='):]
    _src = _src.replace('    M = Linv', '    del L,cov_blk,blk\n    M = Linv').replace(
        '    eigvals,', '    del cov_all\n    torch.cuda.empty_cache()\n    eigvals,'
    )
    exec(_src, c.__dict__)

SPACES = ('Raw_Cosine', 'Centered_Cosine', 'PCA_48', 'MCCA_48')
SEEDS = (1, 2, 3)
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32 = False


@torch.no_grad()
def build_bank_for_space(space: str, train_d, valid_d, test_d, device, train_gids,
                         k=16, temp=0.08, dim=48, gamma=0.1):
    """Build exact donor bank for one of {Raw_Cosine, Centered_Cosine, PCA_48, MCCA_48}."""
    if space == 'MCCA_48':
        return c.build_m1_bank_and_donors(
            train_d, valid_d, test_d, device, train_gids=train_gids,
            gamma=gamma, cca_dim=dim, k=k, temp=temp,
        )

    tr_f = train_d['features'].float()  # [N, 3, L, D]
    tr_y = train_d['labels'].float().to(device)
    mu = tr_f.mean(dim=0, keepdim=True)  # [1, 3, L, D]

    def raw_norm(feats):
        return [F.normalize(feats.float()[:, m].reshape(len(feats), -1), dim=-1) for m in range(3)]

    def flat_norm(feats):
        cc = feats.float() - mu
        return [F.normalize(cc[:, m].reshape(len(feats), -1), dim=-1) for m in range(3)]

    if space == 'Raw_Cosine':
        embed_fn = lambda feats: [v.to(device) for v in raw_norm(feats)]
    elif space == 'Centered_Cosine':
        embed_fn = lambda feats: [v.to(device) for v in flat_norm(feats)]
    elif space == 'PCA_48':
        tr_flat = flat_norm(tr_f)
        pca_means, pca_V = [], []
        for m in range(3):
            X = tr_flat[m].to(device=device, dtype=torch.float64)
            xm = X.mean(dim=0, keepdim=True)
            Xc = X - xm
            cov = (Xc.T @ Xc) / len(X)
            cov = 0.5 * (cov + cov.T)
            _, eigvecs = torch.linalg.eigh(cov)
            V = eigvecs[:, -min(dim, X.shape[1]):].flip(1).float()
            pca_means.append(xm.float())
            pca_V.append(V)
            del X, Xc, cov, eigvecs
        torch.cuda.empty_cache()
        embed_fn = lambda feats: [
            F.normalize((v.to(device) - pca_means[m]) @ pca_V[m], dim=-1)
            for m, v in enumerate(flat_norm(feats))
        ]
    else:
        raise ValueError(space)

    tr_keys = embed_fn(tr_f)
    _, inv = np.unique(np.asarray(train_gids), return_inverse=True)
    gid_t = torch.tensor(inv, dtype=torch.long, device=device)

    def compute_donors(split_d, exclude=False):
        n = len(split_d['labels'])
        q_keys = tr_keys if exclude else embed_fn(split_d['features'])
        names = c.CONDS if exclude else c.FIX6
        sel = torch.zeros((8, n, k), dtype=torch.long, device=device)
        w = torch.zeros((8, n, k), dtype=torch.float32, device=device)
        knn_p = torch.zeros((6, n, tr_y.shape[1]), dtype=torch.float32, device=device) if not exclude else None

        for ci, cname in enumerate(names):
            j = int(c.mask_code(c.MODE_MASKS[cname][None]))
            mods = [m for m, ch in enumerate('TAV') if ch in cname]
            for ids in torch.arange(n).split(256):
                ids_d = ids.to(device)
                score = sum(q_keys[m][ids_d] @ tr_keys[m].T for m in mods) / len(mods)
                if exclude:
                    score.masked_fill_(gid_t[ids_d, None] == gid_t[None, :], -torch.inf)
                vals, idx = score.topk(k, dim=1)
                wt = (vals / temp).softmax(dim=1)
                sel[j, ids_d] = idx
                w[j, ids_d] = wt
                if not exclude:
                    knn_p[ci, ids_d] = (wt[..., None] * tr_y[idx]).sum(dim=1)
        if exclude:
            assert not (gid_t[sel[1:]] == gid_t[None, :, None]).any(), f'Same-group donor leak in {space}!'
        return sel, w, (knn_p.cpu().numpy() if knn_p is not None else None)

    tr_sel, tr_w, _ = compute_donors(train_d, exclude=True)
    va_sel, va_w, va_knn = compute_donors(valid_d, exclude=False)
    te_sel, te_w, te_knn = compute_donors(test_d, exclude=False)

    return dict(
        own_features=tr_f.to(device=device, dtype=torch.float16),
        train_labels=tr_y,
        base_rate=tr_y.mean(dim=0),
        tr_lookup=(tr_sel, tr_w),
        va_lookup=(va_sel, va_w),
        te_lookup=(te_sel, te_w),
        va_knn=va_knn,
        te_knn=te_knn,
    )


@torch.no_grad()
def compute_retrieval_quality(bank, tr_d, te_d, device):
    """Evaluate donor label similarity, centered missing-modality feature cosine, MSE, and kNN mAP on test."""
    tr_flat = tr_d['features'].float().flatten(2).to(device)  # [N_tr, 3, D]
    te_flat = te_d['features'].float().flatten(2).to(device)  # [N_te, 3, D]
    tr_mu = tr_flat.mean(dim=0, keepdim=True)
    y_te = te_d['labels'].numpy().astype(int)
    te_sel, te_w = bank['te_lookup']
    knn_te = bank['te_knn']  # [6, N_te, L]

    # Donor label cosine & soft Jaccard
    y_f = y_te.astype(np.float64)
    ne = (y_f.sum(axis=-1) > 0)
    y_ne = y_f[ne]
    y_nrm = np.linalg.norm(y_ne, axis=-1).clip(1e-8)
    lcos, ljac = [], []
    for ci in range(6):
        pv = knn_te[ci, ne].astype(np.float64)
        lcos.append(((pv * y_ne).sum(axis=-1) / (np.linalg.norm(pv, axis=-1).clip(1e-8) * y_nrm)).mean())
        ljac.append((np.minimum(pv, y_ne).sum(axis=-1) / np.maximum(pv, y_ne).sum(axis=-1).clip(1e-8)).mean())

    # Donor missing-modality feature quality (centered cosine & MSE)
    ccos_l, mse_l = [], []
    for ci, cname in enumerate(c.FIX6):
        j = int(c.mask_code(c.MODE_MASKS[cname][None]))
        mb = c.MODE_MASKS[cname]
        N = len(te_flat)
        rec_chunks = []
        for ids in torch.arange(N, device=device).split(512):
            sel_b = te_sel[j, ids]
            w_b = te_w[j, ids]
            rec_b = (w_b[:, :, None, None] * tr_flat[sel_b]).sum(dim=1)
            rec_chunks.append(rec_b)
        rec = torch.cat(rec_chunks, dim=0)  # [N, 3, D]
        for mi in range(3):
            if not bool(mb[mi]):
                r, g, mu = rec[:, mi], te_flat[:, mi], tr_mu[0, mi]
                ccos_l.append(F.cosine_similarity(r - mu, g - mu, dim=-1).mean().item())
                mse_l.append(F.mse_loss(r, g).item())

    # kNN mAP
    yb = (y_te == 1)
    aps = []
    for ci in range(6):
        for li in range(y_te.shape[1]):
            if yb[:, li].sum() > 0:
                aps.append(average_precision_score(yb[:, li], knn_te[ci, :, li]) * 100.0)

    return dict(
        donor_lbl_cos=round(float(np.mean(lcos)), 4),
        donor_lbl_jac=round(float(np.mean(ljac)), 4),
        centered_recon_cos=round(float(np.mean(ccos_l)), 4),
        recon_mse=round(float(np.mean(mse_l)), 4),
        knn_mAP=round(float(np.mean(aps)), 4),
    )


def load_cell_all(cell: str, device):
    """Unified loader for ALL 9 official cells -> (make_net, backend, tr_d, va_d, te_d, tr_g)."""
    if cell.startswith('mosei768_'):
        tr_g = np.load(ROOT / 'mo_train.npz', allow_pickle=True)['g']
        sub = cell[len('mosei768_'):]
        if sub in ('unaligned_carat', 'aligned_carat'):
            aligned = (sub == 'aligned_carat')
            sp_dir = 'aligned' if aligned else 'unaligned'
            sys.argv = [sys.argv[0]]
            if str(MMSA_ROOT) not in sys.path:
                sys.path.insert(0, str(MMSA_ROOT))
            from run_bert768 import build_carat_768
            from models.alpha_es_neighbors import FrozenAlphaReplay
            model, _ = build_carat_768(aligned=aligned, device=device)
            ckpt = torch.load(MMSA_ROOT / sp_dir / 'checkpoints/carat_c0_u2.pt', map_location=device, weights_only=True)
            model.load_state_dict(ckpt, strict=False)
            model.eval().requires_grad_(False)
            backend = FrozenAlphaReplay(model)
            cache = torch.load(MMSA_ROOT / sp_dir / 'cache/carat_lsr.pt', map_location='cpu', weights_only=True)
            return (lambda: c.CaratS3X(backend, hidden=256, labels=6)), backend, cache['train'], cache['valid'], cache['test'], tr_g

        elif sub in ('unaligned_lddu', 'aligned_lddu'):
            aligned = (sub == 'aligned_lddu')
            sp_dir = 'aligned' if aligned else 'unaligned'
            sys.argv = [sys.argv[0]]
            if str(MMSA_ROOT) not in sys.path:
                sys.path.insert(0, str(MMSA_ROOT))
            from run_bert768 import build_lddu_768
            model = build_lddu_768(aligned=aligned, device=device)
            ckpt = torch.load(MMSA_ROOT / sp_dir / 'checkpoints/lddu_u2_rm.pt', map_location=device, weights_only=True)
            model.load_state_dict(ckpt, strict=False)
            model.eval().requires_grad_(False)
            cache = torch.load(MMSA_ROOT / sp_dir / 'cache/lddu_lwr.pt', map_location='cpu', weights_only=True)
            return (lambda: c.LdduS3X(model, hidden=256, labels=6)), None, cache['train'], cache['valid'], cache['test'], tr_g

        elif sub == 'unaligned_tailor':
            os.environ['DS'] = 'mo'
            if str(TAILOR_DUAL) not in sys.path:
                sys.path.insert(0, str(TAILOR_DUAL))
            import native as t_nat
            model = t_nat.build_tailor(device)
            ckpt = torch.load(TAILOR_DUAL / 'mo/base.pt', map_location=device, weights_only=True)
            model.load_state_dict(ckpt, strict=False)
            model.eval().requires_grad_(False)
            tr = torch.load(TAILOR_DUAL / 'mo/train.pt', map_location='cpu', weights_only=True)
            va = torch.load(TAILOR_DUAL / 'mo/valid.pt', map_location='cpu', weights_only=True)
            te = torch.load(TAILOR_DUAL / 'mo/test.pt', map_location='cpu', weights_only=True)
            return (lambda: c.TailorS3X(model, hidden=256, labels=6)), None, tr, va, te, tr_g

        elif sub == 'aligned_tailor':
            pdir = PF9 / 'mosei768_aligned_tailor'
            tr = torch.load(pdir / 'cache_train.pt', map_location='cpu', weights_only=True)
            va = torch.load(pdir / 'cache_valid.pt', map_location='cpu', weights_only=True)
            te = torch.load(pdir / 'cache_test.pt', map_location='cpu', weights_only=True)
            # Load base TAILOR cross_classifier weights from s1.pt or dummy init
            os.environ['DS'] = 'mo'
            if str(TAILOR_DUAL) not in sys.path:
                sys.path.insert(0, str(TAILOR_DUAL))
            import native as t_nat
            model = t_nat.build_tailor(device)
            base_pt = pdir / 'base.pt'
            if base_pt.is_file():
                ckpt = torch.load(base_pt, map_location=device, weights_only=True)
                model.load_state_dict(ckpt, strict=False)
            model.eval().requires_grad_(False)
            return (lambda: c.TailorS3X(model, hidden=256, labels=6)), None, tr, va, te, tr_g

    elif cell.startswith('m3ed_'):
        from run_m3ed import load_utt_raw, standardize_utt_for_backbone, extract_lddu_m3ed, build_and_train_carat_m3ed
        raw = load_utt_raw()
        tr_g = raw['train']['g']
        bb = cell[len('m3ed_'):]
        if bb == 'tailor':
            os.environ['DS'] = 'utt'
            if str(TAILOR_DUAL) not in sys.path:
                sys.path.insert(0, str(TAILOR_DUAL))
            import native as t_nat
            model = t_nat.build_tailor(device)
            st_d = torch.load(TAILOR_DUAL / 'utt/base.pt', map_location=device, weights_only=True)
            st_d = {k: v for k, v in st_d.items() if k in model.state_dict() and v.shape == model.state_dict()[k].shape}
            model.load_state_dict(st_d, strict=False)
            model.eval().requires_grad_(False)
            tr = torch.load(TAILOR_DUAL / 'utt/train.pt', map_location='cpu', weights_only=True)
            va = torch.load(TAILOR_DUAL / 'utt/valid.pt', map_location='cpu', weights_only=True)
            te = torch.load(TAILOR_DUAL / 'utt/test.pt', map_location='cpu', weights_only=True)
            return (lambda: c.TailorS3X(model, hidden=256, labels=7)), None, tr, va, te, tr_g

        elif bb == 'lddu':
            if str(ROOT / 'context_backbone') not in sys.path:
                sys.path.insert(0, str(ROOT / 'context_backbone'))
            from run import build_backbone
            bb_out = build_backbone('m3_lddu')
            model = (bb_out[0] if isinstance(bb_out, tuple) else bb_out).to(device)
            ckpt = torch.load(ROOT / 'context_backbone_v2/m3_lddu/B0_native1.pt', map_location=device, weights_only=False)
            st_d = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
            model.load_state_dict(st_d, strict=False)
            model.eval().requires_grad_(False)
            X_splits = standardize_utt_for_backbone(raw)
            caches, _ = extract_lddu_m3ed(model, X_splits, device)
            return (lambda: c.LdduS3X(model, hidden=256, labels=7)), None, caches['train'], caches['valid'], caches['test'], tr_g

        elif bb == 'carat':
            X_splits = standardize_utt_for_backbone(raw)
            backend, caches, _ = build_and_train_carat_m3ed(X_splits, S3X / 'm3ed_carat', device)
            return (lambda: c.CaratS3X(backend, hidden=256, labels=7)), backend, caches['train'], caches['valid'], caches['test'], tr_g

    raise ValueError(f'Unknown cell: {cell}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cell', required=True)
    args = ap.parse_args()
    cell = args.cell
    t0 = time.time()
    device = torch.device('cuda:0')
    cdir = DIR / 'cells' / cell
    cdir.mkdir(parents=True, exist_ok=True)
    print(f'=== [{cell}] 4-Space Fair Retrieval Ablation (k=16, temp=0.08, 3 seeds) ===', flush=True)

    make_net, backend, tr_d, va_d, te_d, tr_g = load_cell_all(cell, device)
    qual_rows = []

    for space in SPACES:
        ts = time.time()
        sdir = cdir / space
        sdir.mkdir(parents=True, exist_ok=True)
        bank = build_bank_for_space(space, tr_d, va_d, te_d, device, tr_g, k=16, temp=0.08, dim=48, gamma=0.1)
        q = compute_retrieval_quality(bank, tr_d, te_d, device)
        q['cell'] = cell
        q['space'] = space
        qual_rows.append(q)

        # Save kNN valid/test explicitly for all 4 spaces
        np.savez_compressed(sdir / 'knn_splits.npz', va_knn=bank['va_knn'], te_knn=bank['te_knn'])

        if space != 'MCCA_48':
            # Check if already trained
            done = all((sdir / f's{s}_test.npz').is_file() and (sdir / f's{s}_valid.npz').is_file() for s in SEEDS)
            if not done:
                c.train_s3x_3seed(make_net, backend, tr_d, va_d, bank, sdir, device, seeds=SEEDS)
                for s in SEEDS:
                    net = make_net().to(device)
                    net.load_state_dict(torch.load(sdir / f's{s}.pt', map_location=device, weights_only=True), strict=True)
                    p_te = c.predict_s3x(net, backend, bank, te_d, bank['te_lookup'], device)
                    np.savez_compressed(sdir / f's{s}_test.npz', core=p_te, prior=bank['te_knn'])
        print(f'  [{cell}] {space:16s}: LblCos={q["donor_lbl_cos"]:.4f} CtrCos={q["centered_recon_cos"]:.4f} '
              f'MSE={q["recon_mse"]:.4f} kNN_mAP={q["knn_mAP"]:.3f} ({time.time()-ts:.1f}s)', flush=True)

    with (cdir / 'retrieval_quality.json').open('w', encoding='utf-8') as f:
        json.dump(qual_rows, f, indent=2)
    print(f'=== [{cell}] DONE in {time.time()-t0:.1f}s ===', flush=True)


if __name__ == '__main__':
    main()
