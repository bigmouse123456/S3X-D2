"""Locked Complete-Modality (TAV) evaluation for the remaining 6 cells:
  1. MOSEI Unaligned 768-d CARAT (unified core.py / B_standard)
  2. MOSEI Aligned 768-d MERP
  3. MOSEI Aligned 768-d RAMER
  4. M3ED CARAT (strict non-overlapping M3)
  5. M3ED LDDU (strict non-overlapping M3)
  6. M3ED TAILOR (strict non-overlapping M3)

Strict protocol: validation-only fit -> TAV_LOCK_<cell>.json BEFORE test evaluation -> single-pass test eval.
"""
import csv
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score
from torch.nn import functional as F

ROOT = Path('/home/lyz/CARAT_research_20261213')
OUT = ROOT / 'paper_final_9cell/tav_locked'
OUT.mkdir(parents=True, exist_ok=True)
S3X = ROOT / 's3x_all_matrix'
P9 = ROOT / 'paper_final_9cell'
SUP = ROOT / 's3x_all_matrix_audit/nine/supplement'
EXT = ROOT / 'external_merp_ramer'
MMSA = Path('/home/lyz/CARAT_experiments/mmsa_bert768_u2_20261203_run1')

sys.path.insert(0, str(S3X))
from core import (
    CaratS3X, LdduS3X, TailorS3X, CleanCtxHead,
    fit_cca_48, np_logit, rank_topk, write_json, sha256, build_causal_neighbors,
)

dev = torch.device('cuda:0')
torch.cuda.set_per_process_memory_fraction(2600 * (1024 ** 2) / torch.cuda.get_device_properties(0).total_memory)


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
        x = np.clip(x.astype(np.float64), 1e-6, 1.0 - 1e-6)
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
def forward_clean_m3_tav(m3_dir: Path, tr_raw, va_raw, te_raw, num_classes: int):
    """Forward locked CleanCtxHead M3 on TAV (mask=[1,1,1]) for valid & test."""
    means = {m: tr_raw[m].mean(0, keepdims=True).astype(np.float32) for m in 'TAV'}
    stds = {m: tr_raw[m].std(0, keepdims=True).clip(1e-6).astype(np.float32) for m in 'TAV'}
    dims = [tr_raw[m].shape[1] for m in 'TAV']

    def prep(d):
        return (
            [torch.tensor((d[m] - means[m]) / stds[m], dtype=torch.float32, device=dev) for m in 'TAV'],
            torch.tensor(d['nb_idx'], dtype=torch.long, device=dev),
            torch.tensor(d['nb_val'], dtype=torch.float32, device=dev),
        )

    va_x, va_i, va_v = prep(va_raw)
    te_x, te_i, te_v = prep(te_raw)
    va_out, te_out = [], []
    for s in (1, 2, 3):
        net = CleanCtxHead(dims, num_classes).to(dev).eval()
        net.load_state_dict(torch.load(m3_dir / f'Clean_Causal{s}.pt', map_location=dev, weights_only=True), strict=True)
        for xs, nb_i, nb_v, dst in [(va_x, va_i, va_v, va_out), (te_x, te_i, te_v, te_out)]:
            n = len(nb_i)
            m_all = torch.ones((n, 3), dtype=torch.float32, device=dev)
            ch = []
            for ii in torch.arange(n, device=dev).split(512):
                logits = net([t[ii] for t in xs], m_all[ii], [t[nb_i[ii]] for t in xs], nb_v[ii])
                ch.append(torch.sigmoid(logits))
            dst.append(torch.cat(ch).cpu().numpy())
    return np.stack(va_out, 0), np.stack(te_out, 0)


@torch.no_grad()
def pred_s3x_tav(make_net, pts, sp_f):
    out = []
    for pt in pts:
        net = make_net().to(dev).eval()
        net.load_state_dict(torch.load(pt, map_location=dev, weights_only=True), strict=True)
        ch = []
        for ii in torch.arange(len(sp_f)).split(256):
            x = sp_f[ii].to(dev)
            if hasattr(net, '_decode'):
                p, _ = net._decode(x)
            else:
                # Adapt from pilot.py: recon = obs when all visible
                z = x.mean(1) + net.fuse(x.transpose(1, 2).flatten(2))
                p = torch.sigmoid((z * net.readout).sum(-1)).clamp(1e-6, 1.0 - 1e-6)
            ch.append(p.cpu().numpy())
        out.append(np.concatenate(ch, 0))
    return np.stack(out, 0)


def main():
    t0 = time.time()
    all_res = {}
    y_mo_tr = np.load(ROOT / 'mo_train.npz')['y'].astype(int)
    y_mo_va = np.load(ROOT / 'mo_valid.npz')['y'].astype(int)
    y_mo_te = np.load(ROOT / 'mo_test.npz')['y'].astype(int)

    # ==============================================================
    # 1. MOSEI Unaligned 768-d CARAT (B_standard / unified core.py)
    # ==============================================================
    sys.path.insert(0, str(MMSA))
    from run_bert768 import build_carat_768
    from models.alpha_es_neighbors import FrozenAlphaReplay
    mc, _ = build_carat_768(aligned=False, device=dev)
    mc.load_state_dict(torch.load(MMSA / 'unaligned/checkpoints/carat_c0_u2.pt', map_location=dev, weights_only=True), strict=True)
    mc.eval().requires_grad_(False)
    be = FrozenAlphaReplay(mc)
    cu = torch.load(MMSA / 'unaligned/cache/carat_lsr.pt', map_location='cpu', weights_only=True)
    pts = [SUP / f'B_standard/s{s}.pt' for s in (1, 2, 3)]
    va_k, te_k = compute_tav_knn(cu['train']['features'], cu['valid']['features'], cu['test']['features'], cu['train']['labels'])
    va_m3 = np.stack([np.load(ROOT / f'final_clean/unaligned_carat/Clean_Causal{s}_valid.npz')['p'][6] for s in (1, 2, 3)])
    te_m3 = np.stack([np.load(ROOT / f'final_clean/unaligned_carat/Clean_Causal{s}_test.npz')['p'][6] for s in (1, 2, 3)])
    vc = pred_s3x_tav(lambda: CaratS3X(be, 256, 6), pts, cu['valid']['features'])
    tc = pred_s3x_tav(lambda: CaratS3X(be, 256, 6), pts, cu['test']['features'])
    cfg = fit_tav_config(vc, va_k, va_m3, y_mo_va, y_mo_tr)
    write_json(OUT / 'TAV_LOCK_u768_carat_standard.json', dict(cfg=cfg, hashes={f's{i+1}': sha256(p) for i, p in enumerate(pts)}))
    all_res['u768_carat_standard'] = eval_tav_test(tc, te_k, te_m3, y_mo_te, cfg)
    print('u768_carat_standard :', all_res['u768_carat_standard'], flush=True)
    del mc, be, cu; torch.cuda.empty_cache()

    # ==============================================================
    # 2 & 3. MOSEI Aligned 768-d MERP & RAMER
    # ==============================================================
    # Load aligned_50 mean-pooled features for aligned_tailor M3 (exact M3 used in pilot.py)
    with open('/home/lyz/datasets/CMU-MOSEI/mmsa_bert/Processed/aligned_50.pkl', 'rb') as f:
        raw_a50 = pickle.load(f)
    csv_rows = list(csv.DictReader(open('/home/lyz/LDDU/dataset/dataset1/label.csv')))
    a_m3_raw = {}
    for sp in ('train', 'valid', 'test'):
        items = [r for r in csv_rows if r['mode'] == sp]
        mo = np.load(ROOT / f'mo_{sp}.npz', allow_pickle=True)
        nb_i, nb_v = build_causal_neighbors(mo['g'], [float(r['start_time']) for r in items], [float(r['end_time']) for r in items], max_k=2)
        def mp(arr):
            arr = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            m = (np.abs(arr).sum(-1) > 0).astype(np.float32)
            return (arr * m[..., None]).sum(1) / m.sum(1, keepdims=True).clip(1.0)
        a_m3_raw[sp] = dict(T=mp(raw_a50[sp]['text']), A=mp(raw_a50[sp]['audio']), V=mp(raw_a50[sp]['vision']), nb_idx=nb_i, nb_val=nb_v)
    va_m3_a, te_m3_a = forward_clean_m3_tav(P9 / 'mosei768_aligned_tailor/m3', a_m3_raw['train'], a_m3_raw['valid'], a_m3_raw['test'], 6)

    sys.path.insert(0, str(EXT))
    import native as merp_nat
    import ram as ram_mod
    from torch import nn

    class Adapt(torch.nn.Module):
        def __init__(self, D):
            super().__init__()
            self.cross_base = nn.ModuleList([nn.Linear(D * 3, D) for _ in range(3)])
            self.readout = nn.Parameter(torch.zeros(6, D))
            self.fuse = nn.Sequential(nn.Linear(D * 3, D), nn.LayerNorm(D), nn.GELU(), nn.Dropout(0.1), nn.Linear(D, D))

    for tag, is_ram, folder in [('a768_merp', False, EXT), ('a768_ramer', True, EXT / 'ram_pilot')]:
        net_b = ram_mod.RAM().to(dev) if is_ram else merp_nat.model()
        net_b.load_state_dict(torch.load(folder / 'base.pt', map_location=dev, weights_only=True), strict=True)
        net_b.eval().requires_grad_(False)
        D = 128 if is_ram else 256
        # Extract TAV features for train/valid/test
        feats = {}
        for sp in ('train', 'valid', 'test'):
            d = raw_a50[sp]
            t_t = torch.tensor(np.nan_to_num(d['text'].astype(np.float32), posinf=0, neginf=0))
            a_t = torch.tensor(np.nan_to_num(d['audio'].astype(np.float32), posinf=0, neginf=0))
            v_t = torch.tensor(np.nan_to_num(d['vision'].astype(np.float32), posinf=0, neginf=0))
            ls = []
            with torch.no_grad():
                for ii in torch.arange(len(t_t)).split(64):
                    xs = [t_t[ii].to(dev), a_t[ii].to(dev), v_t[ii].to(dev)]
                    if is_ram:
                        f = net_b.encode(xs)
                    else:
                        vals = []
                        for j in range(3):
                            nx = [fn(t if k == j else torch.zeros_like(t)) for k, (t, fn) in enumerate(zip(xs, (net_b.text_norm, net_b.audio_norm, net_b.visual_norm)))]
                            z = net_b.perceiver(dict(text=nx[0], audio=nx[1], visual=nx[2]), return_intermediates=True)
                            vals.append(net_b.label_attention(z['latents'], None)[0])
                        f = torch.stack(vals, 1)
                    ls.append(f.cpu())
            feats[sp] = torch.cat(ls)
        va_k, te_k = compute_tav_knn(feats['train'], feats['valid'], feats['test'], torch.tensor(y_mo_tr))
        pts = [folder / f's{s}.pt' for s in (1, 2, 3)]
        vc = pred_s3x_tav(lambda D=D: Adapt(D), pts, feats['valid'])
        tc = pred_s3x_tav(lambda D=D: Adapt(D), pts, feats['test'])
        cfg = fit_tav_config(vc, va_k, va_m3_a, y_mo_va, y_mo_tr)
        write_json(OUT / f'TAV_LOCK_{tag}.json', dict(cfg=cfg, hashes={f's{i+1}': sha256(p) for i, p in enumerate(pts)}))
        all_res[tag] = eval_tav_test(tc, te_k, te_m3_a, y_mo_te, cfg)
        print(f'{tag:20s}:', all_res[tag], flush=True)
        del net_b, feats; torch.cuda.empty_cache()

    del raw_a50, a_m3_raw; torch.cuda.empty_cache()

    # ==============================================================
    # 4, 5, 6. M3ED CARAT, LDDU, TAILOR (strict non-overlapping M3)
    # ==============================================================
    sys.path.insert(0, str(P9))
    from run_m3ed_strict_causal import parse_m3ed_time, build_strict_m3ed_neighbors
    ann = json.loads(Path('/home/lyz/datasets/M3ED/official/annotation.json').read_text())
    ann_idx = {uk: (dr, dk, oi, parse_m3ed_time(uv['StartTime']), parse_m3ed_time(uv['EndTime']))
               for dr, dlgs in ann.items() for dk, dv in dlgs.items() for oi, (uk, uv) in enumerate(dv['Dialog'].items())}
    m3_raw = {}
    for sp in ('train', 'valid', 'test'):
        z = np.load(ROOT / f'utt_{sp}.npz', allow_pickle=True)
        nb_i, nb_v, _ = build_strict_m3ed_neighbors(z['id'], ann_idx, max_k=2)
        m3_raw[sp] = dict(T=z['T'].astype(np.float32), A=z['A'].astype(np.float32), V=z['V'].astype(np.float32), y=z['y'].astype(int), nb_idx=nb_i, nb_val=nb_v)
    va_m3_u, te_m3_u = forward_clean_m3_tav(P9 / 'm3ed_strict_m3', m3_raw['train'], m3_raw['valid'], m3_raw['test'], 7)
    y_u_tr, y_u_va, y_u_te = m3_raw['train']['y'], m3_raw['valid']['y'], m3_raw['test']['y']

    # Helper to standardize M3ED raw features for CARAT & LDDU backbones
    stats = {}
    for m_k in 'TAV':
        t_tr = torch.tensor(m3_raw['train'][m_k], dtype=torch.float32)
        sd, mu = torch.std_mean(t_tr, 0)
        stats[m_k] = (mu, sd.clamp_min(1e-5))
    X_u = {sp: [((torch.tensor(m3_raw[sp][m_k], dtype=torch.float32) - stats[m_k][0]) / stats[m_k][1]).clamp(-5, 5)[:, None, :] for m_k in 'TAV'] for sp in ('train', 'valid', 'test')}

    # 4. M3ED CARAT
    ref_root = Path('/home/lyz/CARAT_experiments/hyper_p1_u2_paper_ablation_3seed_20261129_run1')
    sys.path.insert(0, str(ref_root / 'source_code'))
    from main import get_args, build_carat
    cfg_dir = str(ref_root / 'source_code/models/configs')
    sys.argv = ['main.py', '--do_train', '--aligned', '--data_path', '/home/lyz/datasets/M3ED/processed/m3ed_data_60.pt',
                '--num_classes', '7', '--text_dim', '768', '--video_dim', '1024', '--audio_dim', '342',
                '--visual_num_hidden_layers', '4', '--text_num_hidden_layers', '6', '--audio_num_hidden_layers', '4',
                '--binary_threshold', '0.25', '--text_model', cfg_dir, '--visual_model', cfg_dir, '--audio_model', cfg_dir]
    cm = build_carat(get_args())
    for blk, dm in ((cm.text, 768), (cm.visual, 1024), (cm.audio, 342)):
        if blk.embeddings.word_embeddings.in_features != dm:
            blk.embeddings.word_embeddings = torch.nn.Linear(dm, blk.embeddings.word_embeddings.out_features)
    cm = cm.to(dev)
    cm.load_state_dict(torch.load(S3X / 'm3ed_carat/carat_u2_m3ed.pt', map_location=dev, weights_only=True), strict=True)
    cm.eval().requires_grad_(False)
    be_m3 = FrozenAlphaReplay(cm)
    fc_m3 = {}
    with torch.no_grad():
        for sp in ('train', 'valid', 'test'):
            X = X_u[sp]; ls = []
            for ii in torch.arange(len(X[0])).split(256):
                B = len(ii); om = torch.ones((B, 1), dtype=torch.long, device=dev)
                th, _ = cm.text(cm.text_norm(X[0][ii].to(dev)), om, output_all_encoded_layers=False)
                vh, _ = cm.visual(cm.visual_norm(X[2][ii].to(dev)), om, output_all_encoded_layers=False)
                ah, _ = cm.audio(cm.audio_norm(X[1][ii].to(dev)), om, output_all_encoded_layers=False)
                ft, _ = cm.text_attention(th, (1 - om).bool())
                fv, _ = cm.visual_attention(vh, (1 - om).bool())
                fa, _ = cm.audio_attention(ah, (1 - om).bool())
                ls.append(torch.stack((ft, fa, fv), 1).cpu())
            fc_m3[sp] = torch.cat(ls)
    va_k, te_k = compute_tav_knn(fc_m3['train'], fc_m3['valid'], fc_m3['test'], torch.tensor(y_u_tr))
    pts = [S3X / f'm3ed_carat/s{s}.pt' for s in (1, 2, 3)]
    vc = pred_s3x_tav(lambda: CaratS3X(be_m3, 256, 7), pts, fc_m3['valid'])
    tc = pred_s3x_tav(lambda: CaratS3X(be_m3, 256, 7), pts, fc_m3['test'])
    cfg = fit_tav_config(vc, va_k, va_m3_u, y_u_va, y_u_tr)
    write_json(OUT / 'TAV_LOCK_m3ed_carat.json', dict(cfg=cfg, hashes={f's{i+1}': sha256(p) for i, p in enumerate(pts)}))
    all_res['m3ed_carat'] = eval_tav_test(tc, te_k, te_m3_u, y_u_te, cfg)
    print('m3ed_carat          :', all_res['m3ed_carat'], flush=True)
    del cm, be_m3, fc_m3; torch.cuda.empty_cache()

    # 5. M3ED LDDU
    sys.path.insert(0, str(ROOT / 'context_backbone'))
    from run import build_backbone
    bb = build_backbone('m3_lddu')
    lm = (bb[0] if isinstance(bb, tuple) else bb).to(dev)
    lm.load_state_dict(torch.load(ROOT / 'selective/m3/lddu/native17.pt', map_location=dev, weights_only=True), strict=True)
    lm.eval().requires_grad_(False)
    lbl7 = torch.arange(7, dtype=torch.long, device=dev)
    fl_m3 = {}
    with torch.no_grad():
        for sp in ('train', 'valid', 'test'):
            X = X_u[sp]; ls = []
            for ii in torch.arange(len(X[0])).split(256):
                B = len(ii); om = torch.ones((B, 1), dtype=torch.long, device=dev)
                lf = lm.embedding_layer(lbl7.unsqueeze(0).expand(B, -1))
                to, vo, ao = lm.get_text_visual_audio_output(lm.text_norm(X[0][ii].to(dev)), om, lm.visual_norm(X[2][ii].to(dev)), om, lm.audio_norm(X[1][ii].to(dev)), om)
                lv = lm.label_wise_attention(lf, vo, ao, to)
                ls.append(torch.stack((lv[2], lv[1], lv[0]), 1).cpu())
            fl_m3[sp] = torch.cat(ls)
    va_k, te_k = compute_tav_knn(fl_m3['train'], fl_m3['valid'], fl_m3['test'], torch.tensor(y_u_tr))
    pts = [S3X / f'm3ed_lddu/s{s}.pt' for s in (1, 2, 3)]
    vc = pred_s3x_tav(lambda: LdduS3X(lm, 256, 7), pts, fl_m3['valid'])
    tc = pred_s3x_tav(lambda: LdduS3X(lm, 256, 7), pts, fl_m3['test'])
    cfg = fit_tav_config(vc, va_k, va_m3_u, y_u_va, y_u_tr)
    write_json(OUT / 'TAV_LOCK_m3ed_lddu.json', dict(cfg=cfg, hashes={f's{i+1}': sha256(p) for i, p in enumerate(pts)}))
    all_res['m3ed_lddu'] = eval_tav_test(tc, te_k, te_m3_u, y_u_te, cfg)
    print('m3ed_lddu           :', all_res['m3ed_lddu'], flush=True)
    del lm, fl_m3; torch.cuda.empty_cache()

    # 6. M3ED TAILOR
    tr_ut = torch.load(ROOT / 'tailor_dual/utt/train.pt', map_location='cpu', weights_only=True)
    va_ut = torch.load(ROOT / 'tailor_dual/utt/valid.pt', map_location='cpu', weights_only=True)
    te_ut = torch.load(ROOT / 'tailor_dual/utt/test.pt', map_location='cpu', weights_only=True)
    class DummyT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.cross_classifier = torch.nn.Module()
            self.cross_classifier.dense = torch.nn.Linear(256, 1)
    va_k, te_k = compute_tav_knn(tr_ut['features'], va_ut['features'], te_ut['features'], tr_ut['labels'])
    pts = [S3X / f'm3ed_tailor/s{s}.pt' for s in (1, 2, 3)]
    vc = pred_s3x_tav(lambda: TailorS3X(DummyT(), 256, 7), pts, va_ut['features'])
    tc = pred_s3x_tav(lambda: TailorS3X(DummyT(), 256, 7), pts, te_ut['features'])
    cfg = fit_tav_config(vc, va_k, va_m3_u, y_u_va, y_u_tr)
    write_json(OUT / 'TAV_LOCK_m3ed_tailor.json', dict(cfg=cfg, hashes={f's{i+1}': sha256(p) for i, p in enumerate(pts)}))
    all_res['m3ed_tailor'] = eval_tav_test(tc, te_k, te_m3_u, y_u_te, cfg)
    print('m3ed_tailor         :', all_res['m3ed_tailor'], flush=True)

    write_json(OUT / 'tav_remaining6_summary.json', all_res)
    print(f'=== DONE all 6 remaining TAV cells in {time.time()-t0:.1f}s ===', flush=True)


if __name__ == '__main__':
    main()
