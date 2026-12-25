"""Task 1 (GPU 0): Matched-Training M1 Mechanism Ablation for MOSEI Unaligned CARAT (B_standard).
Trains strictly matched R1 (mean donor, excluding same video group) and R2 (random legal donor,
excluding same video group) using the EXACT CaratS3X architecture, unaligned/cache/carat_lsr.pt,
unaligned/checkpoints/carat_c0_u2.pt, and core.train_s3x_3seed (18 epochs, seeds 1..3, same loss).
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

DIR = Path(__file__).resolve().parent
ROOT = DIR.parent
S3X = ROOT / 's3x_all_matrix'
MMSA = ROOT.parent / 'CARAT_experiments/mmsa_bert768_u2_20261203_run1'

sys.path.insert(0, str(S3X))
import core as c


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for ch in iter(lambda: f.read(1 << 20), b''):
            h.update(ch)
    return h.hexdigest()


def build_donor_bank(tr_d, g_tr, sp_d, g_sp, arm: str, seed: int, sp_name: str, dev: str):
    """Exact matched donor bank from s3x_all_matrix_audit/nine/supplement/donor.py."""
    a = tr_d['features'].half()
    n = len(a)
    v = len(g_sp)
    assert set(g_tr).isdisjoint(g_sp), f'Group overlap between train and {sp_name}!'
    _, inv = np.unique(g_tr, return_inverse=True)
    ni = int(inv.max()) + 1

    def look(idx):
        ix = torch.tensor(idx, device=dev, dtype=torch.long)[None].expand(8, -1, -1)
        return ix, torch.full((1, 1, idx.shape[1]), 1.0 / idx.shape[1], device=dev).expand_as(ix)

    if arm == 'mean':
        vals = a.float().flatten(1)
        ix = torch.from_numpy(inv)
        agg = torch.zeros(ni, vals.shape[1]).index_add_(0, ix, vals)
        totals = vals.sum(0, keepdim=True)
        vals = torch.cat([(totals - agg) / (n - torch.bincount(ix))[:, None], totals / n]).reshape(-1, *a.shape[1:])
        ti = inv[:, None]
        vi = np.full((v, 1), ni)
    elif arm == 'random':
        def draw(groups, s_tag):
            rng = np.random.default_rng(77771 + seed * 117 + ['train', 'valid', 'test'].index(s_tag))
            arr = np.empty((len(groups), 16), dtype=np.int64)
            for i, h in enumerate(groups):
                while True:
                    q = rng.integers(n, size=16)
                    if len(set(q)) == 16 and not np.any(g_tr[q] == h):
                        break
                arr[i] = q
            assert not (g_tr[arr] == groups[:, None]).any(), 'Same-group donor leak!'
            return arr
        ti = draw(g_tr, 'train')
        vi = draw(g_sp, sp_name)
        vals = a
    else:
        raise ValueError(arm)

    return dict(
        own_features=vals.to(dev),
        base_rate=tr_d['labels'].float().mean(0).to(dev),
        tr_lookup=look(ti),
        va_lookup=look(vi),
        va_knn=np.zeros((6, v, sp_d['labels'].shape[-1]), dtype=np.float32),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True, choices=['mean', 'random'])
    args = ap.parse_args()
    t0 = time.time()
    dev = 'cuda:0'
    out_dir = DIR / f'ucarat_{args.arm}'
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'=== Task 1: MOSEI-U CARAT Matched-Training M1 ({args.arm}) ===', flush=True)

    sys.argv = [sys.argv[0]]
    sys.path.insert(0, str(MMSA))
    from run_bert768 import build_carat_768
    from models.alpha_es_neighbors import FrozenAlphaReplay

    model, _ = build_carat_768(aligned=False, device=dev)
    ckpt = torch.load(MMSA / 'unaligned/checkpoints/carat_c0_u2.pt', map_location=dev, weights_only=True)
    model.load_state_dict(ckpt, strict=True)
    model.eval().requires_grad_(False)
    backend = FrozenAlphaReplay(model)

    cache = torch.load(MMSA / 'unaligned/cache/carat_lsr.pt', map_location='cpu', weights_only=True)
    tr_d, va_d, te_d = cache['train'], cache['valid'], cache['test']
    g_tr = np.load(ROOT / 'mo_train.npz', allow_pickle=True)['g']
    g_va = np.load(ROOT / 'mo_valid.npz', allow_pickle=True)['g']
    g_te = np.load(ROOT / 'mo_test.npz', allow_pickle=True)['g']
    for d, sp in [(tr_d, 'train'), (va_d, 'valid'), (te_d, 'test')]:
        assert np.array_equal(d['labels'].numpy(), np.load(ROOT / f'mo_{sp}.npz', allow_pickle=True)['y'])

    make_net = lambda: c.CaratS3X(backend, hidden=256, labels=6)

    # Stage 1: Train 3 seeds strictly on train/valid
    for seed in (1, 2, 3):
        if (out_dir / f's{seed}.pt').is_file() and (out_dir / f's{seed}_valid.npz').is_file():
            continue
        bank_va = build_donor_bank(tr_d, g_tr, va_d, g_va, args.arm, seed, 'valid', dev)
        c.train_s3x_3seed(make_net, backend, tr_d, va_d, bank_va, out_dir, dev, seeds=[seed])
        del bank_va
        torch.cuda.empty_cache()

    # Write pre-test weight lock for this arm
    lock_d = {fn: sha256_file(out_dir / fn) for seed in (1, 2, 3) for fn in (f's{seed}.pt', f's{seed}_valid.npz')}
    (out_dir / 'WEIGHT_LOCK.json').write_text(json.dumps(dict(arm=args.arm, files=lock_d, timestamp=time.strftime('%Y-%m-%d %H:%M:%S')), indent=2))

    # Stage 2: Single-pass test inference using exact locked weights
    for seed in (1, 2, 3):
        te_npz = out_dir / f's{seed}_test.npz'
        if te_npz.is_file():
            continue
        net = make_net().to(dev).eval()
        net.load_state_dict(torch.load(out_dir / f's{seed}.pt', map_location=dev, weights_only=True))
        bank_te = build_donor_bank(tr_d, g_tr, te_d, g_te, args.arm, seed, 'test', dev)
        te_p = c.predict_s3x(net, backend, bank_te, te_d, bank_te['va_lookup'], dev)
        np.savez_compressed(te_npz, core=te_p.astype(np.float32), prior=bank_te['va_knn'].astype(np.float32))
        del bank_te, net
        torch.cuda.empty_cache()

    print(f'=== DONE MOSEI-U CARAT {args.arm} ({time.time()-t0:.1f}s) ===', flush=True)


if __name__ == '__main__':
    main()
