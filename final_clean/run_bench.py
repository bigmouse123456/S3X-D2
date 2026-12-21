import os as _os
from pathlib import Path as _Path
_WORKSPACE = _Path(_os.environ.get('S3X_WORKSPACE', _Path(__file__).resolve().parents[2])).expanduser().resolve()
import argparse
import csv
import glob
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
VAL_DIR = Path(str(_WORKSPACE / 'CARAT_review_20261212/validation'))
HIST_UN = Path(str(_WORKSPACE / 'CARAT_experiments/mmsa_bert768_u2_20261203_run1/unaligned'))
HIST_AL = Path(str(_WORKSPACE / 'CARAT_experiments/mmsa_bert768_u2_20261203_run1/aligned'))
LABEL_CSV = Path(str(_WORKSPACE / 'LDDU/dataset/dataset1/label.csv'))
OUT = ROOT / 'final_clean'

sys.path.insert(0, str(ROOT))
from common import conds, masks, store

ARMS = ['Clean_Bidir', 'Clean_Causal']

torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32 = False


def load_bench(bench):
    if bench == 'unaligned_carat':
        cache_path = Path(glob.glob(str(_WORKSPACE / 'CARAT_experiments/mmsa_bert768_u2_20261203_run1/unaligned/cache/carat_lsr.pt'))[0])
    elif bench == 'unaligned_lddu':
        cache_path = HIST_UN / 'cache/lddu_lwr.pt'
    elif bench == 'aligned_carat':
        cache_path = HIST_AL / 'cache/carat_lsr.pt'
    elif bench == 'aligned_lddu':
        cache_path = HIST_AL / 'cache/lddu_lwr.pt'
    else:
        raise ValueError(bench)

    raw = torch.load(cache_path, weights_only=True, mmap=True, map_location='cpu')
    X = {k: raw[k]['features'].float().flatten(2).cuda() for k in ('train', 'valid', 'test')}
    sd, mu = torch.std_mean(X['train'], 0)
    X = {k: ((v - mu) / sd.clamp_min(1e-3)).clamp(-6, 6) for k, v in X.items()}
    Y = {k: raw[k]['labels'].float().cuda() for k in ('train', 'valid', 'test')}

    meta = {}
    for split in ('train', 'valid', 'test'):
        mo = np.load(ROOT / f'mo_{split}.npz', allow_pickle=True)
        np.testing.assert_array_equal(Y[split].cpu().numpy(), mo['y'])
        rows = []
        with open(LABEL_CSV, 'r', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                if r['mode'] == split:
                    rows.append(r)
        assert len(rows) == len(mo['g'])
        g_csv = np.array([r['video_id'] for r in rows])
        assert np.array_equal(mo['g'], g_csv)
        st = np.array([float(r['start_time']) for r in rows], dtype=np.float64)
        en = np.array([float(r['end_time']) for r in rows], dtype=np.float64)
        meta[split] = (g_csv, st, en)
    return X, Y, meta


def load_base_probs(bench, split, s):
    if bench == 'unaligned_carat':
        d = np.load(VAL_DIR / f'bert_{split}{s}.npz')
        p_c = d['C']
        return np.concatenate([p_c[1:], p_c[:1]], axis=0).astype(np.float32)
    elif bench == 'unaligned_lddu':
        d = np.load(HIST_UN / 'probs' / f'lddu_m1m3_s{s}.npz')
    elif bench == 'aligned_carat':
        d = np.load(HIST_AL / 'probs' / f'carat_minimal_s{s}.npz')
    elif bench == 'aligned_lddu':
        d = np.load(HIST_AL / 'probs' / f'lddu_m1m3_s{s}.npz')
    return np.stack([d[f'{split}_{c}'] for c in conds]).astype(np.float32)


def build_neighbors(seq_id, start_t, end_t, arm):
    N = len(seq_id)
    by_seq = defaultdict(list)
    for i, s in enumerate(seq_id):
        by_seq[s].append(i)
    for s in by_seq:
        by_seq[s].sort(key=lambda i: (start_t[i], end_t[i], i))

    K = 2 if arm == 'Clean_Causal' else 4
    nbr_idx = np.zeros((N, K), dtype=np.int64)
    nbr_valid = np.zeros((N, K), dtype=np.float32)

    for s, arr in by_seq.items():
        for p, i in enumerate(arr):
            prevs = [j for j in arr[:p] if end_t[j] <= start_t[i]]
            nexts = [j for j in arr[p + 1:] if start_t[j] >= end_t[i]]
            if arm == 'Clean_Causal':
                slots = [
                    prevs[-2] if len(prevs) >= 2 else -1,
                    prevs[-1] if len(prevs) >= 1 else -1,
                ]
            else:
                slots = [
                    prevs[-2] if len(prevs) >= 2 else -1,
                    prevs[-1] if len(prevs) >= 1 else -1,
                    nexts[0] if len(nexts) >= 1 else -1,
                    nexts[1] if len(nexts) >= 2 else -1,
                ]
            for k, j in enumerate(slots):
                if j >= 0:
                    nbr_idx[i, k] = j
                    nbr_valid[i, k] = 1.0

    return torch.from_numpy(nbr_idx).cuda(), torch.from_numpy(nbr_valid).cuda()


class CleanCtxHead(nn.Module):
    """Pruned minimal architecture: NO attention head, NO meta features, NO aux loss.
    Only: (1) Missing-aware encoder with mask m, (2) Uniform mean over strictly non-overlapping
    identical-mask neighbors, (3) Missing-aware context residual refinement ctx_delta + zero-init gate.
    """
    def __init__(self, y_tr):
        super().__init__()
        self.mask = masks()
        self.logit = torch.logit(y_tr.mean(0).clamp(1e-4, 1 - 1e-4))
        self.proj = nn.ModuleList([
            nn.Sequential(nn.Dropout(0.3), nn.Linear(1536, 128), nn.LayerNorm(128), nn.GELU())
            for _ in range(3)
        ])
        self.enc = nn.Sequential(nn.Dropout(0.3), nn.Linear(387, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.25))
        self.u = nn.Linear(128, 6)
        self.ctx_delta = nn.Sequential(
            nn.Dropout(0.25), nn.Linear(128 + 6 + 4, 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, 6)
        )
        self.gate = nn.Parameter(torch.zeros(6))

    def encode(self, x_b, c):
        m = self.mask[c]
        f = torch.cat([self.proj[i](x_b[:, i]) * m[:, i:i + 1] for i in range(3)] + [m], dim=1)
        return self.enc(f), m

    def forward(self, X_all, idx, c, nbr_idx, nbr_valid):
        h, m = self.encode(X_all[idx], c)
        s_local = self.u(h) + self.logit

        B, K = nbr_idx.shape
        flat_n = nbr_idx.reshape(-1)
        c_n = c[:, None].expand(B, K).reshape(-1)
        hc, _ = self.encode(X_all[flat_n], c_n)
        sc = (self.u(hc) + self.logit).view(B, K, 6)
        hc = hc.view(B, K, 128)

        cnt = nbr_valid.sum(1, keepdim=True)
        has_ctx = (cnt > 0).float()
        w = nbr_valid / cnt.clamp_min(1.0)
        h_ctx = (w.unsqueeze(-1) * hc).sum(1)
        s_ctx = (w.unsqueeze(-1) * sc).sum(1)

        delta = (s_ctx - s_local) + 0.5 * self.ctx_delta(torch.cat([h_ctx, s_ctx, m, has_ctx], dim=-1))
        s = s_local + self.gate[None, :] * has_ctx * delta
        return s.sigmoid()


@torch.no_grad()
def predict(net, X_all, nbr_idx, nbr_valid):
    net.eval()
    N = len(X_all)
    out = []
    for c in range(7):
        ps = []
        for ii in torch.arange(N, device='cuda').split(512):
            cc = torch.full_like(ii, c)
            ps.append(net(X_all, ii, cc, nbr_idx[ii], nbr_valid[ii]))
        out.append(torch.cat(ps))
    return torch.stack(out)


def val_obj(p, y):
    p6 = p[:6].clamp(1e-6, 1 - 1e-6)
    y6 = y.unsqueeze(0).expand_as(p6)
    ii, jj = torch.triu_indices(6, 6, offset=1, device=p.device)
    return float((
        F.binary_cross_entropy(p6, y6) +
        F.binary_cross_entropy((p6[:, :, ii] * p6[:, :, jj]).clamp(1e-6, 1 - 1e-6), y6[:, :, ii] * y6[:, :, jj])
    ).item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench', required=True, choices=['unaligned_carat', 'unaligned_lddu', 'aligned_carat', 'aligned_lddu'])
    args = ap.parse_args()
    bench = args.bench

    folder = OUT / bench
    folder.mkdir(parents=True, exist_ok=True)
    X, Y, meta = load_bench(bench)

    # Parameter count & zero-text-leakage unit test
    chk = CleanCtxHead(Y['train']).cuda().eval()
    tot_p = sum(p.numel() for p in chk.parameters())
    ctx_p = sum(p.numel() for p in chk.ctx_delta.parameters()) + chk.gate.numel()
    va_ni, va_nv = build_neighbors(*meta['valid'], 'Clean_Bidir')
    with torch.no_grad():
        idx = torch.arange(64, device='cuda')
        c = torch.full_like(idx, 2)
        q1 = chk(X['valid'], idx, c, va_ni[idx], va_nv[idx])
        X_nt = X['valid'].clone(); X_nt[:, 0] = 0.0
        q2 = chk(X_nt, idx, c, va_ni[idx], va_nv[idx])
        torch.testing.assert_close(q1, q2, atol=0, rtol=0)
    print(f'[{bench}] CleanCtxHead total={tot_p:,} (+{ctx_p:,} ctx params) | zero-text-leakage OK!', flush=True)

    blend_cfg = {}
    t0 = time.time()
    for s in (1, 2, 3):
        base_va = torch.from_numpy(load_base_probs(bench, 'valid', s)).cuda()
        gen = torch.Generator().manual_seed(4080 + s)
        sched = torch.stack([
            torch.stack([torch.randperm(len(Y['train']), generator=gen), torch.randint(7, (len(Y['train']),), generator=gen)])
            for _ in range(20)
        ]).cuda()

        for arm in ARMS:
            pt = folder / f'{arm}{s}.pt'
            fn_va = folder / f'{arm}{s}_valid.npz'
            tr_ni, tr_nv = build_neighbors(*meta['train'], arm)
            va_ni, va_nv = build_neighbors(*meta['valid'], arm)

            if not (pt.exists() and fn_va.exists()):
                torch.manual_seed(500 + s)
                net = CleanCtxHead(Y['train']).cuda()
                opt = torch.optim.AdamW(net.parameters(), lr=7e-4)
                best, chosen = 1e10, 0
                for ep, m in enumerate(sched):
                    net.train()
                    for ii, c in m.split(256, dim=1):
                        q = net(X['train'], ii, c, tr_ni[ii], tr_nv[ii])
                        loss = F.binary_cross_entropy(q.clamp(1e-6, 1 - 1e-6), Y['train'][ii])
                        opt.zero_grad(); loss.backward(); opt.step()
                    pv = predict(net, X['valid'], va_ni, va_nv)
                    sc = val_obj(pv, Y['valid'])
                    if sc < best:
                        best, chosen = sc, ep + 1
                        torch.save(dict(state=net.state_dict(), epoch=chosen, val=sc, arm=arm), pt)
                        store(fn_va, p=pv)

            pv_h = torch.from_numpy(np.load(fn_va)['p']).cuda()
            best_w, best_sc = 0.0, val_obj(base_va, Y['valid'])
            for wi in range(1, 21):
                w = wi * 0.05
                sc = val_obj((1.0 - w) * base_va + w * pv_h, Y['valid'])
                if sc < best_sc:
                    best_sc, best_w = sc, w
            blend_cfg[f'{arm}{s}'] = {'w': round(best_w, 3), 'val_obj': round(best_sc, 6)}
            print(f'[{bench} {arm} s={s}] w*={best_w:.2f} val_obj={best_sc:.5f} ({time.time()-t0:.1f}s)', flush=True)

    (folder / 'blend_valid.json').write_text(json.dumps(blend_cfg, indent=2))

    lock = {}
    for p in sorted(folder.glob('*.pt')) + sorted(folder.glob('*_valid.npz')) + [folder / 'blend_valid.json']:
        lock[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    (folder / 'LOCK.json').write_text(json.dumps(lock, indent=2))
    print(f'[{bench} LOCKED] {len(lock)} files written', flush=True)

    for s in (1, 2, 3):
        for arm in ARMS:
            fn_te = folder / f'{arm}{s}_test.npz'
            if not fn_te.exists():
                te_ni, te_nv = build_neighbors(*meta['test'], arm)
                net = CleanCtxHead(Y['train']).cuda()
                net.load_state_dict(torch.load(folder / f'{arm}{s}.pt', weights_only=True)['state'])
                store(fn_te, p=predict(net, X['test'], te_ni, te_nv))
    print(f'[{bench} DONE] ({time.time()-t0:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
