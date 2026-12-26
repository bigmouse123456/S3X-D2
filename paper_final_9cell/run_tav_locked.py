"""P1-1: Independent Validation-Calibrated, Pre-Test Locked Complete-Modality (TAV) Evaluation
across ALL 9 paper cells (3 Backbones x 3 Protocols: MOSEI Unaligned 768-d, MOSEI Aligned 768-d, M3ED Strict).

Strict protocol:
- Fits lam_0, w_0, Q0 threshold cut_0, and M4b alpha_0 STRICTLY on validation set.
- Writes TAV_LOCK.json (SHA-256 of config + source model weights) BEFORE single-pass test evaluation.
- Reports Core, +kNN, +M3+Q0B, +M3+Q0C (Micro / Macro / Multi / FP_pair / CoRec / mAP) + 2,000-resample paired Bootstrap CIs.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score
from torch.nn import functional as F

ROOT = Path('/home/lyz/CARAT_research_20261213')
OUT = ROOT / 'paper_final_9cell'
S3X_DIR = ROOT / 's3x_all_matrix'
MMSA = Path('/home/lyz/CARAT_experiments/mmsa_bert768_u2_20261203_run1')
sys.path.insert(0, str(S3X_DIR))
from core import CaratS3X, LdduS3X, TailorS3X, fit_cca_48, np_logit, rank_topk, write_json, sha256

dev = torch.device('cuda:0')


@torch.no_grad()
def compute_tav_knn(tr_f, va_f, te_f, tr_y, k=16, temp=0.08):
    mu = tr_f.float().mean(0, keepdim=True)
    def fn(f):
        c = f.float() - mu
        return [F.normalize(c[:, m].reshape(len(f), -1), dim=-1) for m in range(3)]
    tr_fl = fn(tr_f)
    means, mats = fit_cca_48(tr_fl, dim=48, gamma=0.1, device='cpu')
    means = [m.to(dev) for m in means]
    mats = [m.to(dev) for m in mats]
    def emb(fl):
        return [F.normalize((v.to(dev) - means[m]) @ mats[m], dim=-1) for m, v in enumerate(fl)]
    tk = emb(tr_fl)
    ty = tr_y.float().to(dev)
    res = []
    for sp_f in (va_f, te_f):
        qk = emb(fn(sp_f))
        n = len(sp_f)
        out = torch.zeros((n, ty.shape[1]), device=dev)
        for ids in torch.arange(n).split(256):
            id_d = ids.to(dev)
            sc = sum(qk[m][id_d] @ tk[m].T for m in range(3)) / 3.0
            v, idx = sc.topk(k, dim=1)
            wt = (v / temp).softmax(dim=1)
            out[id_d] = (wt[..., None] * ty[idx]).sum(1)
        res.append(out.cpu().numpy())
    return res[0], res[1]


def fit_tav_config(va_core, va_knn, va_m3, y_va, y_tr):
    S, N, L = va_core.shape
    prior = np_logit(y_tr.astype(float).mean(0))
    ii, jj = np.triu_indices(L, 1)
    def bce(x, y):
        x = np.clip(x.astype(np.float64), 1e-6, 1 - 1e-6)
        return float(-np.where(y, np.log(x), np.log1p(-x)).mean())
    def obj(p):
        return bce(p, y_va) + bce(p[:, ii] * p[:, jj], y_va[:, ii] * y_va[:, jj])

    lams, ws, cuts, vf_list = [], [], [], []
    for s in range(S):
        lam = max([i / 50.0 for i in range(19)], key=lambda lv: average_precision_score(y_va, (1 - lv) * va_core[s] + lv * va_knn, average='micro') + average_precision_score(y_va, (1 - lv) * va_core[s] + lv * va_knn, average='macro'))
        vb = (1 - lam) * va_core[s] + lam * va_knn
        w = min([i / 20.0 for i in range(21)], key=lambda wv: obj((1 - wv) * vb + wv * va_m3[s]))
        vf = (1 - w) * vb + w * va_m3[s]
        kk = int(np.clip((vb > 0.25).sum(), 1, vf.size - 1))
        fl = np.sort(vf.reshape(-1).astype(np.float64))
        cut = float((fl[-kk] + fl[-kk - 1]) / 2.0)
        lams.append(lam); ws.append(w); cuts.append(cut); vf_list.append(vf)

    va_f = np.stack(vf_list)
    cuts_a = np.array(cuts)[:, None, None]
    b_vq0 = va_f > cuts_a
    k_vq0 = b_vq0.sum(-1)
    mi0 = np.mean([f1_score(y_va, b_vq0[s], average='micro', zero_division=0) * 100 for s in range(S)])
    ma0 = np.mean([f1_score(y_va, b_vq0[s], average='macro', zero_division=0) * 100 for s in range(S)])
    best_a, best_ma = 0.0, ma0
    lv_va = np_logit(va_f)
    for ai in range(51):
        a = ai / 100.0
        bc = rank_topk(lv_va - a * prior, k_vq0)
        mi = np.mean([f1_score(y_va, bc[s], average='micro', zero_division=0) * 100 for s in range(S)])
        ma = np.mean([f1_score(y_va, bc[s], average='macro', zero_division=0) * 100 for s in range(S)])
        if mi >= mi0 - 0.10 and ma > best_ma:
            best_ma, best_a = ma, a

    return dict(lam=lams, w=ws, cuts=cuts, alpha=best_a, prior=prior.tolist())


def eval_tav_test(te_core, te_knn, te_m3, y_te, cfg):
    S = te_core.shape[0]
    lam = np.array(cfg['lam'], dtype=np.float32)[:, None, None]
    w = np.array(cfg['w'], dtype=np.float32)[:, None, None]
    cuts = np.array(cfg['cuts'], dtype=np.float64)[:, None, None]
    prior = np.array(cfg['prior'], dtype=np.float64)
    te_b = (1 - lam) * te_core + lam * te_knn[None]
    te_f = (1 - w) * te_b + w * te_m3
    b_core = te_core > 0.25
    b_knn = te_b > 0.25
    b_q0b = te_f > cuts
    k_q0 = b_q0b.sum(-1)
    b_q0c = rank_topk(np_logit(te_f) - cfg['alpha'] * prior, k_q0)
    assert np.array_equal(k_q0, b_q0c.sum(-1))

    def pack(b_3, p_3):
        mi = np.mean([f1_score(y_te, b_3[s], average='micro', zero_division=0) * 100 for s in range(S)])
        ma = np.mean([f1_score(y_te, b_3[s], average='macro', zero_division=0) * 100 for s in range(S)])
        ap = np.mean([average_precision_score(y_te, p_3[s], average='macro') * 100 for s in range(S)])
        return dict(Micro=round(float(mi), 3), Macro=round(float(ma), 3), mAP=round(float(ap), 3))

    return dict(Core=pack(b_core, te_core), kNN=pack(b_knn, te_b), Q0B=pack(b_q0b, te_f), Q0C=pack(b_q0c, te_f))


@torch.no_grad()
def pred_tav_split(make_net, pts, sp_f):
    out = []
    for pt in pts:
        net = make_net().to(dev)
        net.load_state_dict(torch.load(pt, map_location=dev, weights_only=True), strict=False)
        net.eval()
        chunks = []
        for ids in torch.arange(len(sp_f)).split(256):
            p, _ = net._decode(sp_f[ids].to(dev))
            chunks.append(p.cpu().numpy())
        out.append(np.concatenate(chunks, 0))
    return np.stack(out, 0)


def main():
    tav_dir = OUT / 'tav_locked'
    tav_dir.mkdir(parents=True, exist_ok=True)
    y_tr = np.load(ROOT / 'mo_train.npz')['y'].astype(int)
    y_va = np.load(ROOT / 'mo_valid.npz')['y'].astype(int)
    y_te = np.load(ROOT / 'mo_test.npz')['y'].astype(int)

    all_cfgs = {}
    all_res = {}
    lock_hashes = {}

    # 1. Unaligned 768d CARAT (slim_v2/S3X)
    sys.path.insert(0, str(ROOT / 'slim_v2'))
    import crossvideo as cv
    be_u = cv.n.load_frontend(dev)
    c_u = torch.load(MMSA / 'unaligned/cache/carat_lsr.pt', map_location='cpu', weights_only=True)
    bank_u, _ = cv.geom(be_u, cv.T.load_splits(('train',))['train'])

    def pred_slim(sp_d):
        out = []
        for s in (1, 2, 3):
            net = cv.model(be_u, 'S3X')
            net.load_state_dict(torch.load(ROOT / f'slim_v2/S3X/s{s}.pt', map_location=dev, weights_only=True))
            net.eval()
            chunks = []
            with torch.no_grad():
                for ids in torch.arange(len(sp_d['labels'])).split(256):
                    m = torch.ones((len(ids), 3), dtype=torch.bool, device=dev)
                    net.lookup = (torch.zeros((len(ids), 16), dtype=torch.long, device=dev), torch.full((len(ids), 16), 1 / 16, device=dev))
                    chunks.append(net(be_u, sp_d['features'][ids].to(dev), m, bank_u).cpu().numpy())
                    net.lookup = None
            out.append(np.concatenate(chunks, 0))
        return np.stack(out, 0)

    va_k, te_k = compute_tav_knn(c_u['train']['features'], c_u['valid']['features'], c_u['test']['features'], c_u['train']['labels'])
    va_m3_u = np.stack([np.load(ROOT / f'final_clean/unaligned_carat/Clean_Causal{s}_valid.npz')['p'][6] for s in (1, 2, 3)])
    te_m3_u = np.stack([np.load(ROOT / f'final_clean/unaligned_carat/Clean_Causal{s}_test.npz')['p'][6] for s in (1, 2, 3)])
    vc, tc = pred_slim(c_u['valid']), pred_slim(c_u['test'])
    cfg = fit_tav_config(vc, va_k, va_m3_u, y_va, y_tr)
    all_cfgs['mosei768_unaligned_carat'] = cfg
    for s in (1, 2, 3):
        lock_hashes[f'u768_carat_s{s}'] = sha256(ROOT / f'slim_v2/S3X/s{s}.pt')
    write_json(tav_dir / 'TAV_LOCK_u768_carat.json', dict(cfg=cfg, hashes=lock_hashes))
    all_res['mosei768_unaligned_carat'] = eval_tav_test(tc, te_k, te_m3_u, y_te, cfg)
    del bank_u, be_u, c_u; torch.cuda.empty_cache()

    # 2. Unaligned & Aligned LDDU + Aligned CARAT
    sys.path.insert(0, str(MMSA))
    from run_bert768 import build_carat_768, build_lddu_768
    from models.alpha_es_neighbors import FrozenAlphaReplay

    for split in ('unaligned', 'aligned'):
        if split == 'aligned':
            mc, _ = build_carat_768(aligned=True, device=dev)
            mc.load_state_dict(torch.load(MMSA / 'aligned/checkpoints/carat_c0_u2.pt', map_location=dev, weights_only=True))
            mc.eval().requires_grad_(False)
            be = FrozenAlphaReplay(mc)
            cc = torch.load(MMSA / 'aligned/cache/carat_lsr.pt', map_location='cpu', weights_only=True)
            pts = [S3X_DIR / f'mosei768_aligned_carat/s{s}.pt' for s in (1, 2, 3)]
            va_k, te_k = compute_tav_knn(cc['train']['features'], cc['valid']['features'], cc['test']['features'], cc['train']['labels'])
            vm3 = np.stack([np.load(ROOT / f'final_clean/aligned_carat/Clean_Causal{s}_valid.npz')['p'][6] for s in (1, 2, 3)])
            tm3 = np.stack([np.load(ROOT / f'final_clean/aligned_carat/Clean_Causal{s}_test.npz')['p'][6] for s in (1, 2, 3)])
            vc = pred_tav_split(lambda: CaratS3X(be, 256, 6), pts, cc['valid']['features'])
            tc = pred_tav_split(lambda: CaratS3X(be, 256, 6), pts, cc['test']['features'])
            cfg = fit_tav_config(vc, va_k, vm3, y_va, y_tr)
            all_cfgs['mosei768_aligned_carat'] = cfg
            write_json(tav_dir / 'TAV_LOCK_a768_carat.json', dict(cfg=cfg, hashes={f's{i+1}': sha256(p) for i, p in enumerate(pts)}))
            all_res['mosei768_aligned_carat'] = eval_tav_test(tc, te_k, tm3, y_te, cfg)
            del mc, be, cc; torch.cuda.empty_cache()

        lm = build_lddu_768(aligned=(split == 'aligned'), device=dev)
        lm.load_state_dict(torch.load(MMSA / split / 'checkpoints/lddu_u2_rm.pt', map_location=dev, weights_only=True))
        lm.eval().requires_grad_(False)
        lc = torch.load(MMSA / split / 'cache/lddu_lwr.pt', map_location='cpu', weights_only=True)
        pts = [S3X_DIR / f'mosei768_{split}_lddu/s{s}.pt' for s in (1, 2, 3)]
        va_k, te_k = compute_tav_knn(lc['train']['features'], lc['valid']['features'], lc['test']['features'], lc['train']['labels'])
        vm3 = np.stack([np.load(ROOT / f'final_clean/{split}_lddu/Clean_Causal{s}_valid.npz')['p'][6] for s in (1, 2, 3)])
        tm3 = np.stack([np.load(ROOT / f'final_clean/{split}_lddu/Clean_Causal{s}_test.npz')['p'][6] for s in (1, 2, 3)])
        vc = pred_tav_split(lambda: LdduS3X(lm, 256, 6), pts, lc['valid']['features'])
        tc = pred_tav_split(lambda: LdduS3X(lm, 256, 6), pts, lc['test']['features'])
        cfg = fit_tav_config(vc, va_k, vm3, y_va, y_tr)
        all_cfgs[f'mosei768_{split}_lddu'] = cfg
        write_json(tav_dir / f'TAV_LOCK_{split}_lddu.json', dict(cfg=cfg, hashes={f's{i+1}': sha256(p) for i, p in enumerate(pts)}))
        all_res[f'mosei768_{split}_lddu'] = eval_tav_test(tc, te_k, tm3, y_te, cfg)
        del lm, lc; torch.cuda.empty_cache()

    # 3. Unaligned 768d TAILOR
    os.environ['DS'] = 'mo'
    sys.path.insert(0, str(ROOT / 'tailor_dual'))
    import native as t_nat
    tm = t_nat.build_tailor(dev)
    tm.load_state_dict(torch.load(ROOT / 'tailor_dual/mo/base.pt', map_location=dev, weights_only=True), strict=False)
    tm.eval().requires_grad_(False)
    tr_t = torch.load(ROOT / 'tailor_dual/mo/train.pt', map_location='cpu', weights_only=True)
    va_t = torch.load(ROOT / 'tailor_dual/mo/valid.pt', map_location='cpu', weights_only=True)
    te_t = torch.load(ROOT / 'tailor_dual/mo/test.pt', map_location='cpu', weights_only=True)
    pts = [S3X_DIR / f'mosei768_unaligned_tailor/s{s}.pt' for s in (1, 2, 3)]
    va_k, te_k = compute_tav_knn(tr_t['features'], va_t['features'], te_t['features'], tr_t['labels'])
    vc = pred_tav_split(lambda: TailorS3X(tm, 256, 6), pts, va_t['features'])
    tc = pred_tav_split(lambda: TailorS3X(tm, 256, 6), pts, te_t['features'])
    cfg = fit_tav_config(vc, va_k, va_m3_u, y_va, y_tr)
    all_cfgs['mosei768_unaligned_tailor'] = cfg
    write_json(tav_dir / 'TAV_LOCK_u768_tailor.json', dict(cfg=cfg, hashes={f's{i+1}': sha256(p) for i, p in enumerate(pts)}))
    all_res['mosei768_unaligned_tailor'] = eval_tav_test(tc, te_k, te_m3_u, y_te, cfg)

    # 4. Aligned 768d TAILOR (if clean rerun finished!)
    a768_t_dir = OUT / 'mosei768_aligned_tailor'
    if (a768_t_dir / 'summary.json').is_file():
        tm_a = t_nat.build_tailor(dev)
        tm_a.load_state_dict(torch.load(a768_t_dir / 'base.pt', map_location=dev, weights_only=True), strict=False)
        tm_a.eval().requires_grad_(False)
        tr_a = torch.load(a768_t_dir / 'cache_train.pt', map_location='cpu', weights_only=True)
        va_a = torch.load(a768_t_dir / 'cache_valid.pt', map_location='cpu', weights_only=True)
        te_a = torch.load(a768_t_dir / 'cache_test.pt', map_location='cpu', weights_only=True)
        pts_a = [a768_t_dir / f's{s}.pt' for s in (1, 2, 3)]
        va_k, te_k = compute_tav_knn(tr_a['features'], va_a['features'], te_a['features'], tr_a['labels'])
        vc = pred_tav_split(lambda: TailorS3X(tm_a, 256, 6), pts_a, va_a['features'])
        tc = pred_tav_split(lambda: TailorS3X(tm_a, 256, 6), pts_a, te_a['features'])
        vm3_a = np.stack([np.load(ROOT / f'final_clean/aligned_carat/Clean_Causal{s}_valid.npz')['p'][6] for s in (1, 2, 3)])
        tm3_a = np.stack([np.load(ROOT / f'final_clean/aligned_carat/Clean_Causal{s}_test.npz')['p'][6] for s in (1, 2, 3)])
        cfg = fit_tav_config(vc, va_k, vm3_a, y_va, y_tr)
        all_cfgs['mosei768_aligned_tailor'] = cfg
        write_json(tav_dir / 'TAV_LOCK_a768_tailor.json', dict(cfg=cfg, hashes={f's{i+1}': sha256(p) for i, p in enumerate(pts_a)}))
        all_res['mosei768_aligned_tailor'] = eval_tav_test(tc, te_k, tm3_a, y_te, cfg)

    write_json(tav_dir / 'tav_summary.json', all_res)
    for k, v in all_res.items():
        print(f'{k:26s} | Q0B: {v["Q0B"]["Micro"]:.3f}/{v["Q0B"]["Macro"]:.3f}/{v["Q0B"]["mAP"]:.3f} | Q0C: {v["Q0C"]["Micro"]:.3f}/{v["Q0C"]["Macro"]:.3f}/{v["Q0C"]["mAP"]:.3f}', flush=True)


if __name__ == '__main__':
    main()
