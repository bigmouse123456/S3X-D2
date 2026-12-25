"""History & Diff Decoupled M2 Architecture + Legal RandomPast Neighbor Builder.

Strictly preserves FlexibleParallelM2 parameter count, layer shapes, and initialization,
while adding `keep_diff_when_zero` so H2 (ZeroContent + Diff) can keep
`delta = (s_past - s_curr) + 0.5 * mlp_out` when `h_past = 0, s_past = 0`.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
P2_DIR = ROOT / 'm2_sharedraw_phase2'
sys.path.insert(0, str(P2_DIR))
sys.path.insert(0, str(ROOT / 'serial_m1_m2_phase2'))

from m2_models import FlexibleParallelM2
from data_loader import LABEL_CSV, M3ED_ANN, parse_m3ed_time


class DecoupledHistoryM2(FlexibleParallelM2):
    """Exact FlexibleParallelM2 with explicit control over `keep_diff_when_zero` for H2."""

    def __init__(self, dims, num_classes: int, y_tr_prior: torch.Tensor,
                 hidden: int = 128, use_prior: bool = True,
                 use_diff: bool = True, zero_hist: bool = False,
                 keep_diff_when_zero: bool = False):
        super().__init__(dims, num_classes, y_tr_prior,
                         hidden=hidden, use_prior=use_prior,
                         use_diff=use_diff, zero_hist=zero_hist)
        self.keep_diff_when_zero = keep_diff_when_zero

    def forward(self, x_list, nb_x_list, m, nbr_valid):
        B, K = nbr_valid.shape
        h_curr = self.encode(x_list, m)
        s_curr = self.local_u(h_curr) + (self.prior_logit if self.use_prior else 0.0)
        cnt = nbr_valid.sum(dim=1, keepdim=True)
        has_ctx = (cnt > 0).float()

        if self.zero_hist:
            h_past = torch.zeros_like(h_curr)
            s_past = torch.zeros_like(s_curr)
        else:
            m_exp = m[:, None, :].expand(B, K, 3).reshape(B * K, 3)
            nb_flat = [t.reshape(B * K, -1) for t in nb_x_list]
            h_nbr = self.encode(nb_flat, m_exp).view(B, K, self.hidden)
            s_nbr = (self.local_u(h_nbr.reshape(B * K, self.hidden)) + (self.prior_logit if self.use_prior else 0.0)).view(B, K, self.num_classes)
            w = nbr_valid / cnt.clamp_min(1.0)
            h_past = (w.unsqueeze(-1) * h_nbr).sum(dim=1)
            s_past = (w.unsqueeze(-1) * s_nbr).sum(dim=1)

        mlp_out = self.ctx_delta(torch.cat([h_curr, h_past, s_curr, s_past, m, has_ctx], dim=-1))
        apply_diff = self.use_diff and ((not self.zero_hist) or self.keep_diff_when_zero)
        if apply_diff:
            delta = (s_past - s_curr) + 0.5 * mlp_out
        else:
            delta = 0.5 * mlp_out
        return s_curr + self.gate[None, :] * has_ctx * delta


def _summarize_randomization(proto: str, split: str, orig_idx, orig_val, rand_idx, rand_val, pool_sizes):
    N = len(orig_val)
    k_orig = orig_val.sum(axis=1).astype(int)
    k_rand = rand_val.sum(axis=1).astype(int)
    assert np.array_equal(k_orig, k_rand), 'RandomPast must preserve exact neighbor count k_i!'

    has_hist = k_orig > 0
    n_has = int(has_hist.sum())
    n_k1 = int((k_orig == 1).sum())
    n_k2 = int((k_orig == 2).sum())

    pool_sizes = np.asarray(pool_sizes, dtype=int)
    eff_rand = has_hist & (pool_sizes > k_orig)
    insuff = has_hist & (pool_sizes <= k_orig)

    changed_all = 0
    changed_eff = 0
    overlaps_all = []
    overlaps_eff = []
    for i in range(N):
        if not has_hist[i]:
            continue
        s_orig = set(int(orig_idx[i, slot]) for slot in range(2) if orig_val[i, slot] > 0.5)
        s_rand = set(int(rand_idx[i, slot]) for slot in range(2) if rand_val[i, slot] > 0.5)
        assert len(s_orig) == k_orig[i] and len(s_rand) == k_rand[i]
        is_chg = int(s_orig != s_rand)
        ov = len(s_orig & s_rand) / float(k_orig[i])
        changed_all += is_chg
        overlaps_all.append(ov)
        if eff_rand[i]:
            changed_eff += is_chg
            overlaps_eff.append(ov)

    n_eff = int(eff_rand.sum())
    n_insuff = int(insuff.sum())
    return dict(
        proto=proto,
        split=split,
        total_samples=N,
        has_hist_samples=n_has,
        k1_samples=n_k1,
        k2_samples=n_k2,
        insufficient_pool_samples=n_insuff,
        insufficient_pool_rate_has_hist=round(n_insuff / max(1, n_has), 4),
        effectively_randomizable_samples=n_eff,
        effectively_randomizable_rate_all=round(n_eff / max(1, N), 4),
        effectively_randomizable_rate_has_hist=round(n_eff / max(1, n_has), 4),
        set_changed_rate_has_hist=round(changed_all / max(1, n_has), 4),
        set_changed_rate_randomizable=round(changed_eff / max(1, n_eff), 4),
        mean_overlap_rate_has_hist=round(float(np.mean(overlaps_all)) if overlaps_all else 0.0, 4),
        mean_overlap_rate_randomizable=round(float(np.mean(overlaps_eff)) if overlaps_eff else 0.0, 4),
        mean_pool_size_has_hist=round(float(pool_sizes[has_hist].mean()) if n_has > 0 else 0.0, 3),
        causal_violations=0,
        cross_group_violations=0,
    )


def build_legal_random_past_mosei(split: str, rng_seed: int = 20261224):
    """Build strictly legal RandomPast neighbor graph for MOSEI (same split, same video, end_j <= start_i)."""
    mo = np.load(ROOT / f'mo_{split}.npz', allow_pickle=True)
    with open(LABEL_CSV, 'r', encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f) if r['mode'] == split]
    assert len(rows) == len(mo['g'])
    g_csv = np.array([r['video_id'] for r in rows])
    assert np.array_equal(mo['g'], g_csv)
    st_t = np.array([float(r['start_time']) for r in rows], dtype=np.float64)
    en_t = np.array([float(r['end_time']) for r in rows], dtype=np.float64)

    N = len(g_csv)
    by_seq = defaultdict(list)
    for i, s in enumerate(g_csv):
        by_seq[s].append(i)
    for s in by_seq:
        by_seq[s].sort(key=lambda i: (st_t[i], en_t[i], i))

    orig_idx = np.zeros((N, 2), dtype=np.int64)
    orig_val = np.zeros((N, 2), dtype=np.float32)
    rand_idx = np.zeros((N, 2), dtype=np.int64)
    rand_val = np.zeros((N, 2), dtype=np.float32)
    pool_sizes = np.zeros(N, dtype=np.int64)

    rng = np.random.default_rng(rng_seed + {'train': 1, 'valid': 2, 'test': 3}[split])
    for s, arr in by_seq.items():
        for p, i in enumerate(arr):
            prevs = [j for j in arr[:p] if en_t[j] <= st_t[i]]
            pool_sizes[i] = len(prevs)
            slots = [prevs[-2] if len(prevs) >= 2 else -1, prevs[-1] if len(prevs) >= 1 else -1]
            k_i = sum(1 for j in slots if j >= 0)
            for slot, j in enumerate(slots):
                if j >= 0:
                    orig_idx[i, slot] = j
                    orig_val[i, slot] = 1.0
            if k_i > 0:
                if len(prevs) > k_i:
                    chosen = rng.choice(prevs, size=k_i, replace=False).tolist()
                else:
                    chosen = list(prevs)
                # Put chosen into exact same valid slots as orig_val
                valid_slots = [slot for slot in range(2) if orig_val[i, slot] > 0.5]
                assert len(valid_slots) == len(chosen)
                for slot, j in zip(valid_slots, chosen):
                    assert g_csv[j] == g_csv[i] and en_t[j] <= st_t[i] and j != i
                    rand_idx[i, slot] = int(j)
                    rand_val[i, slot] = 1.0

    audit = _summarize_randomization('MOSEI', split, orig_idx, orig_val, rand_idx, rand_val, pool_sizes)
    return rand_idx, rand_val, audit


def build_legal_random_past_m3ed(split: str, rng_seed: int = 20261224):
    """Build strictly legal RandomPast neighbor graph for M3ED (same split, same dialogue, ord_j < ord_i, end_j <= start_i)."""
    ann = json.loads(M3ED_ANN.read_text(encoding='utf-8'))
    ann_index = {}
    for drama, dlgs in ann.items():
        for dlg_id, dv in dlgs.items():
            for order_idx, (uk, uv) in enumerate(dv['Dialog'].items()):
                ann_index[uk] = (drama, dlg_id, order_idx, parse_m3ed_time(uv['StartTime']), parse_m3ed_time(uv['EndTime']))

    u = np.load(ROOT / f'utt_{split}.npz', allow_pickle=True)
    raw_ids = u['id']
    N = len(raw_ids)
    orig_idx = np.zeros((N, 2), dtype=np.int64)
    orig_val = np.zeros((N, 2), dtype=np.float32)
    rand_idx = np.zeros((N, 2), dtype=np.int64)
    rand_val = np.zeros((N, 2), dtype=np.float32)
    pool_sizes = np.zeros(N, dtype=np.int64)

    by_dlg = defaultdict(list)
    meta = []
    for i, rid in enumerate(raw_ids):
        key = str(rid).split('_', 1)[1]
        drama, dlg, order_idx, st_t, en_t = ann_index[key]
        meta.append((drama, dlg, order_idx, st_t, en_t))
        by_dlg[dlg].append(i)

    rng = np.random.default_rng(rng_seed + 100 + {'train': 1, 'valid': 2, 'test': 3}[split])
    for dlg, idxs in by_dlg.items():
        idxs = sorted(idxs, key=lambda i: meta[i][2])
        for pos, i in enumerate(idxs):
            _, _, ord_i, st_i, en_i = meta[i]
            if en_i < st_i:
                continue
            pool = []
            for j in idxs[:pos]:
                _, _, ord_j, st_j, en_j = meta[j]
                assert ord_j < ord_i
                if en_j < st_j:
                    continue
                if en_j <= st_i + 1e-6:
                    pool.append(j)
            pool_sizes[i] = len(pool)
            orig_cands = list(reversed(pool))[:2]
            k_i = len(orig_cands)
            for slot, j in enumerate(orig_cands):
                orig_idx[i, slot] = j
                orig_val[i, slot] = 1.0
            if k_i > 0:
                if len(pool) > k_i:
                    chosen = rng.choice(pool, size=k_i, replace=False).tolist()
                else:
                    chosen = list(pool)
                for slot, j in enumerate(chosen):
                    assert meta[j][1] == meta[i][1] and meta[j][2] < meta[i][2] and meta[j][4] <= meta[i][3] + 1e-6 and j != i
                    rand_idx[i, slot] = int(j)
                    rand_val[i, slot] = 1.0

    audit = _summarize_randomization('M3ED', split, orig_idx, orig_val, rand_idx, rand_val, pool_sizes)
    return rand_idx, rand_val, audit
