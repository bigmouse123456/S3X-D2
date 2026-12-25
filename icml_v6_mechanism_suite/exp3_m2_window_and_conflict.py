"""Exp 3 (P0): M2 History Window Sensitivity (K in {0, 1, 2, 4, 8, All_Past}) & History Conflict Stratification.

Runs on GPU 3 (cuda:3).
Part 3.1: Matched-training B10 M2 models for K in {1, 4, 8, All_Past} (3 protocols x 3 seeds),
          reusing locked K=0 (H1) and K=2 (H0), fitting fusion w and N2 alpha strictly on validation,
          evaluating ALL 9 cells on locked test split with 2,000-resample synchronized grouped Bootstrap.
Part 3.2: Trains History w/o Gate (gate fixed to 1.0, K=2, use_diff=True, B10 loss, 3 protocols x 3 seeds),
          reuses Local (H1), History w/o Diff (H3), and Full M2 (H0),
          evaluates post-hoc History Conflict Stratification (Consistent / Partially_Consistent /
          Conflicting / No_History / Empty_Label) across ALL 9 cells (both standalone M2 and Full DSER).
"""
import csv
import importlib.util
import json
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

DIR = Path(__file__).resolve().parent
ROOT = DIR.parent
S3X = ROOT / 's3x_all_matrix'
AUDIT = ROOT / 's3x_all_matrix_audit'
P2_DIR = ROOT / 'm2_sharedraw_phase2'
P3_DIR = ROOT / 'm2_sharedraw_phase3'
AUD_DIR = ROOT / 'm2_phase3_statistical_audit'
AB_DIR = ROOT / 'b10_n2_final_ablation'
LABEL_CSV = Path('/home/lyz/LDDU/dataset/dataset1/label.csv')
M3ED_ANN = Path('/home/lyz/datasets/M3ED/official/annotation.json')
MMSA_PROC = Path('/home/lyz/datasets/CMU-MOSEI/mmsa_bert/Processed')

for p in (S3X, AUDIT, P2_DIR, P3_DIR, AB_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import core as c
import stats as st
from m2_models import FlexibleParallelM2, count_params, val_bce_pair_obj
from phase3_losses import compute_phase3_loss
from raw_data_audit import mean_pool_nonzero
from stage1_train_valid_screen import ALL_CELLS, PROTO_FOR_CELL, load_p0_m1_m2_valid
from stageA_train_valid_lock import apply_native_alpha, boot_extended_14, summarize_boot_vec

_spec_p2 = importlib.util.spec_from_file_location('p2_eval_e3', P2_DIR / 'stage2_eval_locked_test.py')
_p2_mod = importlib.util.module_from_spec(_spec_p2)
_spec_p2.loader.exec_module(_p2_mod)
load_p0_m1_m2_test = _p2_mod.load_p0_m1_m2_test

_spec_aud = importlib.util.spec_from_file_location('aud_e3', AUD_DIR / 'run_statistical_audit.py')
_aud_mod = importlib.util.module_from_spec(_spec_aud)
_spec_aud.loader.exec_module(_aud_mod)
load_archived_m2_split = _aud_mod.load_archived_m2_split

DEV = torch.device('cuda:3')
SEEDS = (1, 2, 3)
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32 = False


def write_csv(path: Path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def parse_m3ed_time(ts: str) -> float:
    parts = ts.strip().replace('.', ':').split(':')
    h, m, s, sub = [int(x) for x in parts]
    return h * 3600.0 + m * 60.0 + s + sub / 100.0


def build_mosei_history_k(split: str, max_k: int):
    """Build strictly non-overlapping past-only history for MOSEI with window max_k (<=0 means All Past)."""
    mo = np.load(ROOT / f'mo_{split}.npz', allow_pickle=True)
    with open(LABEL_CSV, 'r', encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f) if r['mode'] == split]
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

    prev_lists = [[] for _ in range(N)]
    max_len = 1
    for s, arr in by_seq.items():
        for p, i in enumerate(arr):
            prevs = [j for j in arr[:p] if en_t[j] <= st_t[i]]
            if max_k > 0:
                prevs = prevs[-max_k:]
            prev_lists[i] = prevs
            if len(prevs) > max_len:
                max_len = len(prevs)

    W = max_k if max_k > 0 else max_len
    nb_idx = np.zeros((N, W), dtype=np.int64)
    nb_val = np.zeros((N, W), dtype=np.float32)
    for i, prevs in enumerate(prev_lists):
        for k, j in enumerate(prevs):
            nb_idx[i, k] = j
            nb_val[i, k] = 1.0
    return nb_idx, nb_val, mo['g'], mo['y'].astype(int)


def build_m3ed_history_k(split: str, max_k: int):
    """Build strictly non-overlapping past-only history for M3ED with window max_k (<=0 means All Past)."""
    ann = json.loads(M3ED_ANN.read_text(encoding='utf-8'))
    ann_index = {}
    for drama, dlgs in ann.items():
        for dlg_id, dv in dlgs.items():
            for order_idx, (uk, uv) in enumerate(dv['Dialog'].items()):
                ann_index[uk] = (drama, dlg_id, order_idx, parse_m3ed_time(uv['StartTime']), parse_m3ed_time(uv['EndTime']))

    u = np.load(ROOT / f'utt_{split}.npz', allow_pickle=True)
    raw_ids = u['id']
    N = len(raw_ids)
    by_dlg = defaultdict(list)
    meta = []
    for i, rid in enumerate(raw_ids):
        key = str(rid).split('_', 1)[1]
        drama, dlg, order_idx, st_t, en_t = ann_index[key]
        meta.append((drama, dlg, order_idx, st_t, en_t))
        by_dlg[dlg].append(i)

    prev_lists = [[] for _ in range(N)]
    max_len = 1
    for dlg, idxs in by_dlg.items():
        idxs = sorted(idxs, key=lambda i: meta[i][2])
        for pos, i in enumerate(idxs):
            _, _, ord_i, st_i, en_i = meta[i]
            if en_i < st_i:
                continue
            cands = []
            for j in reversed(idxs[:pos]):
                _, _, ord_j, st_j, en_j = meta[j]
                if en_j < st_j:
                    continue
                if en_j <= st_i + 1e-6:
                    cands.append(j)
                    if max_k > 0 and len(cands) >= max_k:
                        break
            prev_lists[i] = cands
            if len(cands) > max_len:
                max_len = len(cands)

    W = max_k if max_k > 0 else max_len
    nb_idx = np.zeros((N, W), dtype=np.int64)
    nb_val = np.zeros((N, W), dtype=np.float32)
    for i, prevs in enumerate(prev_lists):
        for k, j in enumerate(prevs):
            nb_idx[i, k] = j
            nb_val[i, k] = 1.0
    return nb_idx, nb_val, u['g'], u['y'].astype(int)


class FastGeneralM2(FlexibleParallelM2):
    """Exact FlexibleParallelM2 supporting arbitrary window K (including All Past) & optional fixed gate=1.0."""

    def __init__(self, dims, num_classes: int, y_tr_prior: torch.Tensor,
                 hidden: int = 128, use_prior: bool = True,
                 use_diff: bool = True, zero_hist: bool = False, fixed_gate_one: bool = False):
        super().__init__(dims, num_classes, y_tr_prior, hidden=hidden, use_prior=use_prior,
                         use_diff=use_diff, zero_hist=zero_hist)
        self.fixed_gate_one = fixed_gate_one
        if fixed_gate_one:
            self.gate.requires_grad_(False)
            with torch.no_grad():
                self.gate.fill_(1.0)

    def forward_with_pool(self, x_list, m, nb_idx_b, nb_val_b, x_all_list):
        """Memory-efficient forward for arbitrary K: encodes only unique neighbor indices if K > 8."""
        B, K = nb_val_b.shape
        h_curr = self.encode(x_list, m)
        s_curr = self.local_u(h_curr) + (self.prior_logit if self.use_prior else 0.0)
        cnt = nb_val_b.sum(dim=1, keepdim=True)
        has_ctx = (cnt > 0).float()

        if self.zero_hist:
            h_past = torch.zeros_like(h_curr)
            s_past = torch.zeros_like(s_curr)
        else:
            if K <= 8:
                m_exp = m[:, None, :].expand(B, K, 3).reshape(B * K, 3)
                nb_flat = [t[nb_idx_b].reshape(B * K, -1) for t in x_all_list]
                h_nbr = self.encode(nb_flat, m_exp).view(B, K, self.hidden)
                s_nbr = (self.local_u(h_nbr.reshape(B * K, self.hidden)) + (self.prior_logit if self.use_prior else 0.0)).view(B, K, self.num_classes)
                w = nb_val_b / cnt.clamp_min(1.0)
                h_past = (w.unsqueeze(-1) * h_nbr).sum(dim=1)
                s_past = (w.unsqueeze(-1) * s_nbr).sum(dim=1)
            else:
                # Encode only valid (sample, neighbor) pairs -> super fast & low VRAM even for All Past!
                valid_mask = nb_val_b > 0.5
                h_past = torch.zeros_like(h_curr)
                s_past = torch.zeros_like(s_curr)
                if bool(valid_mask.any()):
                    b_ids, k_ids = valid_mask.nonzero(as_tuple=True)
                    n_ids = nb_idx_b[b_ids, k_ids]
                    m_sel = m[b_ids]
                    nb_x = [t[n_ids] for t in x_all_list]
                    h_sel = self.encode(nb_x, m_sel)
                    s_sel = self.local_u(h_sel) + (self.prior_logit if self.use_prior else 0.0)
                    h_past.index_add_(0, b_ids, h_sel)
                    s_past.index_add_(0, b_ids, s_sel)
                    h_past = h_past / cnt.clamp_min(1.0)
                    s_past = s_past / cnt.clamp_min(1.0)

        mlp_out = self.ctx_delta(torch.cat([h_curr, h_past, s_curr, s_past, m, has_ctx], dim=-1))
        if self.use_diff and (not self.zero_hist):
            delta = (s_past - s_curr) + 0.5 * mlp_out
        else:
            delta = 0.5 * mlp_out
        g = torch.ones_like(self.gate) if self.fixed_gate_one else self.gate
        return s_curr + g[None, :] * has_ctx * delta


def load_proto_all_splits(proto: str, device):
    """Load standardized T/A/V features for train, valid, test using locked Phase 2 train norm stats."""
    tr_z = np.load(P2_DIR / 'cache_tv' / f'{proto}_train.npz', allow_pickle=True)
    va_z = np.load(P2_DIR / 'cache_tv' / f'{proto}_valid.npz', allow_pickle=True)
    norm = torch.load(P2_DIR / 'models' / f'{proto}_raw_norm.pt', map_location='cpu', weights_only=False)
    means, stds = norm['means'], norm['stds']

    X_tr = [torch.tensor((tr_z[m] - means[m]) / stds[m], dtype=torch.float32, device=device) for m in 'TAV']
    X_va = [torch.tensor((va_z[m] - means[m]) / stds[m], dtype=torch.float32, device=device) for m in 'TAV']
    Y_tr = torch.tensor(tr_z['y'], dtype=torch.float32, device=device)
    Y_va = torch.tensor(va_z['y'], dtype=torch.float32, device=device)

    if proto in ('MOSEI_U', 'MOSEI_A'):
        pkl_name = 'unaligned_50.pkl' if proto == 'MOSEI_U' else 'aligned_50.pkl'
        with (MMSA_PROC / pkl_name).open('rb') as f:
            raw_te = pickle.load(f)['test']
        T = mean_pool_nonzero(raw_te['text'])
        A = mean_pool_nonzero(raw_te['audio'])
        V = mean_pool_nonzero(raw_te['vision'])
        X_te = [torch.tensor((arr - means[m]) / stds[m], dtype=torch.float32, device=device) for m, arr in zip('TAV', (T, A, V))]
        mo_te = np.load(ROOT / 'mo_test.npz', allow_pickle=True)
        y_te, g_te = mo_te['y'].astype(int), mo_te['g']
    else:
        u_te = np.load(ROOT / 'utt_test.npz', allow_pickle=True)
        X_te = [torch.tensor((u_te[m] - means[m]) / stds[m], dtype=torch.float32, device=device) for m in 'TAV']
        y_te, g_te = u_te['y'].astype(int), u_te['g']

    return dict(
        proto=proto, dims=[int(t.shape[1]) for t in X_tr], L=int(Y_tr.shape[1]),
        X_tr=X_tr, X_va=X_va, X_te=X_te,
        Y_tr=Y_tr, Y_va=Y_va, y_va_np=va_z['y'].astype(int), y_te_np=y_te, g_te=g_te,
        y_tr_prior=Y_tr.mean(dim=0),
    )


def train_and_eval_variant(proto_d, name: str, nb_tr, nb_va, nb_te, out_dir: Path, fixed_gate_one: bool = False):
    """Train 3-seed B10 FastGeneralM2 strictly on train/valid, then predict valid & test."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_va = out_dir / f'{proto_d["proto"]}_{name}_valid.npy'
    cache_te = out_dir / f'{proto_d["proto"]}_{name}_test.npy'
    if cache_va.is_file() and cache_te.is_file():
        return np.load(cache_va), np.load(cache_te)

    fix6_f = torch.stack([c.MODE_MASKS[cn] for cn in c.FIX6]).float().to(DEV)
    n_tr, n_va, n_te = len(proto_d['Y_tr']), len(proto_d['Y_va']), len(proto_d['y_te_np'])
    nb_ti, nb_tv = torch.tensor(nb_tr[0], dtype=torch.long, device=DEV), torch.tensor(nb_tr[1], dtype=torch.float32, device=DEV)
    nb_vi, nb_vv = torch.tensor(nb_va[0], dtype=torch.long, device=DEV), torch.tensor(nb_va[1], dtype=torch.float32, device=DEV)
    nb_ei, nb_ev = torch.tensor(nb_te[0], dtype=torch.long, device=DEV), torch.tensor(nb_te[1], dtype=torch.float32, device=DEV)

    va_preds, te_preds = [], []
    for seed in SEEDS:
        c.set_seed(500 + seed)
        net = FastGeneralM2(proto_d['dims'], proto_d['L'], proto_d['y_tr_prior'], fixed_gate_one=fixed_gate_one).to(DEV)
        opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4)
        gen = torch.Generator().manual_seed(4080 + seed)

        @torch.no_grad()
        def eval_sp(X_sp, nb_i, nb_v, n_sp):
            net.eval()
            out = []
            for ci in range(6):
                m_f = fix6_f[ci][None].expand(n_sp, 3)
                chunks = []
                for ids in torch.arange(n_sp, device=DEV).split(512):
                    xb = [t[ids] for t in X_sp]
                    chunks.append(torch.sigmoid(net.forward_with_pool(xb, m_f[ids], nb_i[ids], nb_v[ids], X_sp)))
                out.append(torch.cat(chunks, dim=0))
            return torch.stack(out, dim=0)

        best_val, best_state = float('inf'), None
        for ep in range(1, 21):
            net.train()
            perm = torch.randperm(n_tr, generator=gen).to(DEV)
            cond_perm = torch.randint(0, 6, (n_tr,), generator=gen).to(DEV)
            for st_i in range(0, n_tr, 256):
                ii = perm[st_i:st_i + 256]
                m_b = fix6_f[cond_perm[st_i:st_i + 256]]
                xb = [t[ii] for t in proto_d['X_tr']]
                logits = net.forward_with_pool(xb, m_b, nb_ti[ii], nb_tv[ii], proto_d['X_tr'])
                loss, _ = compute_phase3_loss('B10', logits, proto_d['Y_tr'][ii], m_b)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

            pv = eval_sp(proto_d['X_va'], nb_vi, nb_vv, n_va)
            vo = val_bce_pair_obj(pv, proto_d['Y_va'])
            if vo < best_val:
                best_val = vo
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        net.load_state_dict({k: v.to(DEV) for k, v in best_state.items()})
        pv_np = eval_sp(proto_d['X_va'], nb_vi, nb_vv, n_va).cpu().numpy().astype(np.float32)
        pe_np = eval_sp(proto_d['X_te'], nb_ei, nb_ev, n_te).cpu().numpy().astype(np.float32)
        va_preds.append(pv_np)
        te_preds.append(pe_np)

    va_arr = np.stack(va_preds)
    te_arr = np.stack(te_preds)
    np.save(cache_va, va_arr)
    np.save(cache_te, te_arr)
    return va_arr, te_arr


def fit_w_and_n2_on_valid(p_m1_va, p_m2_va, y_va, prior):
    """Exact same validation fitting rule as b10_n2_final_ablation: per-seed w via BCE+PairBCE, then N2 alpha."""
    y_t = torch.tensor(y_va, dtype=torch.float32)
    ws = []
    p_fus_list = []
    for si in range(3):
        best_w, best_o = 0.5, float('inf')
        for w in np.linspace(0.0, 1.0, 21):
            pf = (1.0 - w) * p_m1_va[si] + w * p_m2_va[si]
            o = val_bce_pair_obj(torch.tensor(pf, dtype=torch.float32), y_t)
            if o < best_o:
                best_o, best_w = o, float(w)
        ws.append(best_w)
        p_fus_list.append((1.0 - best_w) * p_m1_va[si] + best_w * p_m2_va[si])
    p_fus = np.stack(p_fus_list).astype(np.float32)

    # N2 alpha search in [0.00, 0.50] step 0.01: Micro >= N0 - 0.10 maximizing Macro (tie -> smaller alpha)
    def mi_ma(b):
        yb = (y_va == 1)[None, None, :, :]
        tp = (b & yb).sum(axis=2)
        pr = b.sum(axis=2)
        yt = np.broadcast_to((y_va == 1).sum(axis=0)[None, None, :], tp.shape)
        den = pr + yt
        ma = np.where(den > 0, 2.0 * tp / np.maximum(1, den), 0.0).mean(axis=-1).mean() * 100.0
        tp_s, pr_s, yt_s = tp.sum(axis=-1), pr.sum(axis=-1), yt.sum(axis=-1)
        mi = np.where(pr_s + yt_s > 0, 2.0 * tp_s / np.maximum(1, pr_s + yt_s), 0.0).mean() * 100.0
        return float(mi), float(ma)

    mi0, ma0 = mi_ma(p_fus > 0.25)
    best_a, best_ma = 0.0, -1.0
    for a in np.round(np.linspace(0.0, 0.50, 51), 2):
        b = apply_native_alpha(p_fus, prior, float(a))
        mi, ma = mi_ma(b)
        if mi >= mi0 - 0.10 and ma > best_ma + 1e-12:
            best_ma, best_a = ma, float(a)
    return ws, best_a


def compute_subset_metrics(b, p, y, mask_idx):
    """Compute Micro, Macro, mAP, Multi, TruePairs, FalsePairs on a subset of samples."""
    idx = np.flatnonzero(mask_idx)
    if len(idx) == 0:
        return dict(N=0, Micro=np.nan, Macro=np.nan, mAP=np.nan, Multi=np.nan, TruePairs=np.nan, FalsePairs=np.nan)
    bs, ps, ys = b[:, :, idx, :], p[:, :, idx, :], y[idx, :]
    yb = (ys == 1)
    tp = (bs & yb[None, None, :, :]).sum(axis=2)
    pr = bs.sum(axis=2)
    yt = np.broadcast_to(yb.sum(axis=0)[None, None, :], tp.shape)
    den = pr + yt
    # Macro over classes present in this subset
    present = yb.sum(axis=0) > 0
    if present.any():
        ma = np.where(den[..., present] > 0, 2.0 * tp[..., present] / np.maximum(1, den[..., present]), 0.0).mean(axis=-1).mean() * 100.0
    else:
        ma = np.nan
    tp_s, pr_s, yt_s = tp.sum(axis=-1), pr.sum(axis=-1), yt.sum(axis=-1)
    mi = np.where(pr_s + yt_s > 0, 2.0 * tp_s / np.maximum(1, pr_s + yt_s), 0.0).mean() * 100.0

    kp = bs.sum(axis=-1).astype(np.float64)
    kt = (bs & yb[None, None, :, :]).sum(axis=-1).astype(np.float64)
    tpp = (kt * (kt - 1.0) / 2.0).sum(axis=-1).mean()
    fpp = (kp * (kp - 1.0) / 2.0 - kt * (kt - 1.0) / 2.0).sum(axis=-1).mean()

    mm = (ys.sum(axis=-1) >= 2)
    if mm.any():
        yk = ys[mm].sum(axis=-1)[None, None, :]
        kpm, ktm = kp[:, :, mm], kt[:, :, mm]
        mu = np.where((kpm + yk) > 0, 2.0 * ktm / np.maximum(1.0, kpm + yk), 0.0).mean() * 100.0
    else:
        mu = np.nan

    from sklearn.metrics import average_precision_score
    aps = []
    for li in range(ys.shape[1]):
        if yb[:, li].sum() > 0:
            for si in range(ps.shape[0]):
                for ci in range(ps.shape[1]):
                    aps.append(average_precision_score(yb[:, li], ps[si, ci, :, li]) * 100.0)
    map_v = float(np.mean(aps)) if aps else np.nan
    return dict(N=int(len(idx)), Micro=round(float(mi), 4), Macro=round(float(ma), 4),
                mAP=round(float(map_v), 4), Multi=round(float(mu), 4),
                TruePairs=round(float(tpp), 2), FalsePairs=round(float(fpp), 2))


def main():
    t0 = time.time()
    print('=== Exp 3: M2 Window Sensitivity (K in {0,1,2,4,8,All}) & Conflict Stratification (GPU 3) ===', flush=True)
    model_dir = DIR / 'exp3_models'
    p3_cfgs = json.loads((P3_DIR / 'calibration_configs.json').read_text())

    # 1. Load all 3 protocols' features
    protos = {p: load_proto_all_splits(p, DEV) for p in ('MOSEI_U', 'MOSEI_A', 'M3ED')}

    # 2. Build history graphs for K in {1, 2, 4, 8, All(0)}
    h_graphs = {}
    for proto in ('MOSEI_U', 'MOSEI_A', 'M3ED'):
        fn = build_mosei_history_k if proto != 'M3ED' else build_m3ed_history_k
        for k_name, k_val in (('K1', 1), ('K2', 2), ('K4', 4), ('K8', 8), ('KAll', 0)):
            h_graphs[(proto, k_name)] = (fn('train', k_val), fn('valid', k_val), fn('test', k_val))
            if proto in ('MOSEI_U', 'M3ED') and k_name == 'KAll':
                print(f'  [{proto}] All-Past max buffer width: tr={h_graphs[(proto,k_name)][0][0].shape[1]}, '
                      f'va={h_graphs[(proto,k_name)][1][0].shape[1]}, te={h_graphs[(proto,k_name)][2][0].shape[1]}', flush=True)

    # 3. Train new matched variants: K1, K4, K8, KAll, NoGate (K2)
    m2_va, m2_te = {}, {}
    for proto in ('MOSEI_U', 'MOSEI_A', 'M3ED'):
        # Reuse locked K0 (H1), K2 (H0), NoDiff (H3)
        m2_va[(proto, 'K2')] = load_archived_m2_split(proto, 'B10', 'valid', None)
        m2_te[(proto, 'K2')] = load_archived_m2_split(proto, 'B10', 'test', None)

        # Load H1 (K0) and H3 (NoDiff) from b10_n2_final_ablation/models
        for tag, h_arm in (('K0', 'H1'), ('NoDiff', 'H3')):
            va_s, te_s = [], []
            for seed in SEEDS:
                # Re-run exact inference from locked H1/H3 weights
                from h_models import DecoupledHistoryM2
                spec = dict(zero_hist=(h_arm == 'H1'), use_diff=False)
                net = DecoupledHistoryM2(protos[proto]['dims'], protos[proto]['L'], protos[proto]['y_tr_prior'],
                                         zero_hist=spec['zero_hist'], use_diff=spec['use_diff']).to(DEV)
                sd = torch.load(AB_DIR / 'models' / proto / f'{h_arm}_s{seed}.pt', map_location=DEV, weights_only=True)
                net.load_state_dict(sd)
                net.eval()
                fix6_f = torch.stack([c.MODE_MASKS[cn] for cn in c.FIX6]).float().to(DEV)
                for sp_name, X_sp, nb_pair, dst in (
                    ('valid', protos[proto]['X_va'], h_graphs[(proto, 'K2')][1], va_s),
                    ('test',  protos[proto]['X_te'], h_graphs[(proto, 'K2')][2], te_s),
                ):
                    n_sp = X_sp[0].shape[0]
                    nb_i = torch.tensor(nb_pair[0], dtype=torch.long, device=DEV)
                    nb_v = torch.tensor(nb_pair[1], dtype=torch.float32, device=DEV)
                    out = []
                    with torch.no_grad():
                        for ci in range(6):
                            m_f = fix6_f[ci][None].expand(n_sp, 3)
                            chunks = []
                            for ids in torch.arange(n_sp, device=DEV).split(512):
                                xb = [t[ids] for t in X_sp]
                                nbx = [t[nb_i[ids]] for t in X_sp]
                                chunks.append(torch.sigmoid(net(xb, nbx, m_f[ids], nb_v[ids])))
                            out.append(torch.cat(chunks, dim=0))
                    dst.append(torch.stack(out, dim=0).cpu().numpy().astype(np.float32))
            m2_va[(proto, tag)] = np.stack(va_s)
            m2_te[(proto, tag)] = np.stack(te_s)

        # Train K1, K4, K8, KAll, NoGate
        for k_name in ('K1', 'K4', 'K8', 'KAll'):
            t1 = time.time()
            nb_tr, nb_va, nb_te = h_graphs[(proto, k_name)]
            m2_va[(proto, k_name)], m2_te[(proto, k_name)] = train_and_eval_variant(
                protos[proto], k_name, nb_tr, nb_va, nb_te, model_dir, fixed_gate_one=False)
            print(f'  [{proto}] trained {k_name} ({time.time()-t1:.1f}s)', flush=True)

        t1 = time.time()
        nb_tr, nb_va, nb_te = h_graphs[(proto, 'K2')]
        m2_va[(proto, 'NoGate')], m2_te[(proto, 'NoGate')] = train_and_eval_variant(
            protos[proto], 'NoGate', nb_tr, nb_va, nb_te, model_dir, fixed_gate_one=True)
        print(f'  [{proto}] trained NoGate ({time.time()-t1:.1f}s)', flush=True)

    # 4. Evaluate ALL 9 cells for Window Sensitivity (K0, K1, K2, K4, K8, KAll) + NoDiff + NoGate
    ALL_VARS = ('K0', 'K1', 'K2', 'K4', 'K8', 'KAll', 'NoDiff', 'NoGate')
    draw_mo = st.draw(protos['MOSEI_U']['g_te'], 126)
    draw_m3 = st.draw(protos['M3ED']['g_te'], 126)

    boot_res = {v: {} for v in ALL_VARS}
    fused_preds = {v: {} for v in ('K0', 'NoDiff', 'NoGate', 'K2')}
    cell_rows = []

    for cell in ALL_CELLS:
        proto = PROTO_FOR_CELL[cell]
        y_va, y_te = protos[proto]['y_va_np'], protos[proto]['y_te_np']
        prior = protos[proto]['y_tr_prior'].cpu().numpy().astype(np.float64)
        draw = draw_m3 if proto == 'M3ED' else draw_mo

        p_m1_va = load_p0_m1_m2_valid(cell)['p_base']
        core_te, knn_te, p_p0_te = load_p0_m1_m2_test(cell)
        p_m1_te, _ = st.fuse((core_te, knn_te, p_p0_te), p3_cfgs[cell]['A0_P0']['lam'], p3_cfgs[cell]['A0_P0']['w'])

        for v in ALL_VARS:
            ws, alpha = fit_w_and_n2_on_valid(p_m1_va, m2_va[(proto, v)], y_va, prior)
            w_arr = np.asarray(ws, dtype=np.float64)[:, None, None, None]
            p_f = ((1.0 - w_arr) * p_m1_te + w_arr * m2_te[(proto, v)]).astype(np.float32)
            b_f = apply_native_alpha(p_f, prior, alpha)
            bd = boot_extended_14(b_f, y_te, p_f, draw)
            boot_res[v][cell] = bd
            if v in fused_preds:
                fused_preds[v][cell] = (b_f, p_f)
            cell_rows.append(dict(
                scope=cell, variant=v, w_mean=round(float(np.mean(ws)), 3), alpha=round(alpha, 3),
                Micro=round(float(bd['Micro'][0]), 4), Macro=round(float(bd['Macro'][0]), 4),
                mAP=round(float(bd['mAP'][0]), 4), Multi=round(float(bd['Multi'][0]), 4),
                TruePairs=round(float(bd['TruePairs'][0]), 2), FalsePairs=round(float(bd['FalsePairs'][0]), 2),
            ))

    # Aggregate window sensitivity across ALL-9, MOSEI-U, MOSEI-A, M3ED
    scopes = [
        ('MOSEI-U', [c_ for c_ in ALL_CELLS if PROTO_FOR_CELL[c_] == 'MOSEI_U']),
        ('MOSEI-A', [c_ for c_ in ALL_CELLS if PROTO_FOR_CELL[c_] == 'MOSEI_A']),
        ('M3ED', [c_ for c_ in ALL_CELLS if PROTO_FOR_CELL[c_] == 'M3ED']),
        ('ALL-9', list(ALL_CELLS)),
    ]
    win_rows = []
    for sc_name, cells in scopes:
        for v in ALL_VARS:
            r = dict(scope=sc_name, variant=v)
            for m in ('Micro', 'Macro', 'mAP', 'Multi', 'TruePairs', 'FalsePairs'):
                vec = np.mean([boot_res[v][c_][m] for c_ in cells], axis=0)
                r[m] = round(float(vec[0]), 4)
                # Also paired diff vs K2 (Full M2)
                if v != 'K2':
                    ref = np.mean([boot_res['K2'][c_][m] for c_ in cells], axis=0)
                    sd = summarize_boot_vec(vec - ref)
                    r[f'd_vs_K2_{m}'] = round(sd['delta'], 4)
                    r[f'sig_vs_K2_{m}'] = bool(sd['sig'])
                else:
                    r[f'd_vs_K2_{m}'] = 0.0
                    r[f'sig_vs_K2_{m}'] = False
            win_rows.append(r)

    write_csv(DIR / 'exp3_window_sensitivity_cells.csv', cell_rows)
    write_csv(DIR / 'exp3_window_sensitivity_summary.csv', win_rows)

    # 5. Part 3.2: Post-hoc History Conflict Stratification (Consistent / Partially / Conflicting / No_Hist / Empty)
    strata_masks = {}
    for proto in ('MOSEI_U', 'MOSEI_A', 'M3ED'):
        nb_i, nb_v, _, y_te = h_graphs[(proto, 'K2')][2]
        N = len(y_te)
        has_h = nb_v.sum(axis=1) > 0.5
        y_past = np.zeros_like(y_te)
        for i in range(N):
            if has_h[i]:
                valid_j = nb_i[i, nb_v[i] > 0.5]
                y_past[i] = (y_te[valid_j].sum(axis=0) > 0).astype(int)
        cur_nonempty = y_te.sum(axis=1) > 0
        past_nonempty = y_past.sum(axis=1) > 0
        both_ne = has_h & cur_nonempty & past_nonempty
        overlap = (y_te & y_past).sum(axis=1)
        exact_eq = (y_te == y_past).all(axis=1)

        strata_masks[proto] = {
            'Consistent': both_ne & exact_eq,
            'Partially_Consistent': both_ne & (overlap > 0) & (~exact_eq),
            'Conflicting': both_ne & (overlap == 0),
            'No_History': ~has_h,
            'Empty_Label': has_h & (~(cur_nonempty & past_nonempty)),
        }

    conflict_rows = []
    LABEL_MAP = {'K0': 'Local (ZeroHist)', 'NoDiff': 'Hist w/o Diff', 'NoGate': 'Hist w/o Gate', 'K2': 'Full M2'}
    for mode in ('Standalone_M2', 'Full_DSER'):
        for sc_name, cells in scopes:
            for st_name in ('Consistent', 'Partially_Consistent', 'Conflicting', 'No_History', 'Empty_Label'):
                for v in ('K0', 'NoDiff', 'NoGate', 'K2'):
                    vals = []
                    tot_n = 0
                    for c_ in cells:
                        proto = PROTO_FOR_CELL[c_]
                        mask = strata_masks[proto][st_name]
                        if mode == 'Standalone_M2':
                            p_ = m2_te[(proto, v)]
                            b_ = (p_ > 0.25)
                        else:
                            b_, p_ = fused_preds[v][c_]
                        res = compute_subset_metrics(b_, p_, protos[proto]['y_te_np'], mask)
                        vals.append(res)
                        tot_n += res['N']
                    row = dict(mode=mode, scope=sc_name, stratum=st_name, variant=LABEL_MAP[v],
                               avg_N=round(tot_n / len(cells), 1))
                    for m in ('Micro', 'Macro', 'mAP', 'Multi', 'TruePairs', 'FalsePairs'):
                        arr = [x[m] for x in vals if not np.isnan(x[m])]
                        row[m] = round(float(np.mean(arr)), 4) if arr else np.nan
                    conflict_rows.append(row)

    write_csv(DIR / 'exp3_history_conflict_stratification.csv', conflict_rows)

    print('\n=== Exp 3.1: ALL-9 History Window Sensitivity ===')
    for r in win_rows:
        if r['scope'] == 'ALL-9':
            print(f"  {r['variant']:7s}: Mi={r['Micro']:.3f} Ma={r['Macro']:.3f} mAP={r['mAP']:.3f} "
                  f"Mu={r['Multi']:.3f} TP={r['TruePairs']:.1f} FP={r['FalsePairs']:.1f}")
    print('\n=== Exp 3.2: ALL-9 History Conflict Stratification (Full_DSER & Standalone_M2) ===')
    for r in conflict_rows:
        if r['scope'] == 'ALL-9' and r['stratum'] in ('Consistent', 'Partially_Consistent', 'Conflicting'):
            print(f"  [{r['mode']:13s}] {r['stratum']:20s} {r['variant']:17s} (N={r['avg_N']:5.0f}): "
                  f"Mi={r['Micro']:.3f} Ma={r['Macro']:.3f} mAP={r['mAP']:.3f} FP={r['FalsePairs']:.1f}")
    print(f'\nExp 3 finished in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
