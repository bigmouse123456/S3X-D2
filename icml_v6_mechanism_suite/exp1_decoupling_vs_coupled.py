"""Exp 1 (P0): Dual-Source Decoupling vs Coupled Fusion Baselines.

3 Representative Settings (3 seeds each, Fix6 conditions):
  - mosei768_unaligned_carat
  - mosei768_aligned_tailor
  - m3ed_tailor

Compares 7 methods with controlled inputs, retrieval bank, parameter budget, B10 loss,
epochs=20, AdamW(lr=1e-3, wd=1e-4), val_bce_pair_obj selection, and Native-K N2 calibration:
  1. Backbone + RM   (A0: C0 @ 0.25, locked archive)
  2. Retrieval Only  (A5: OrigM1 + N2, locked archive)
  3. Context Only    (A6: C0 + SharedRaw B10 M2 + N2, locked archive)
  4. Early Fusion    (NEW: coupled feature concatenation of raw visible + M1 recon + raw past + M1 logits)
  5. Serial Recovery (NEW: M1 reconstructed features + M1 current/past logits -> B10 context residual)
  6. Joint Attention (NEW: coupled 4-head Multi-Head Self-Attention over raw visible + M1 recon + past tokens)
  7. DSER (Ours)     (A7: OrigM1 + SharedRaw B10 M2 + Native-K N2, locked archive)

Runs on GPU 2 (cuda:2).
"""
import csv
import importlib.util
import json
import pickle
import sys
import time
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
BC_DIR = ROOT / 'b10_decoder_compatibility'
AB_DIR = ROOT / 'b10_n2_final_ablation'
SER_DIR = ROOT / 'serial_m1_m2_phase2'
MMSA_PROC = Path('/home/lyz/datasets/CMU-MOSEI/mmsa_bert/Processed')

for p in (S3X, AUDIT, P2_DIR, P3_DIR, AB_DIR, SER_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import core as c
import stats as st
from data_loader import CELL_META, get_archived_lam_and_prior, load_cell_test
from m2_models import count_params, val_bce_pair_obj
from phase3_losses import compute_phase3_loss
from raw_data_audit import mean_pool_nonzero
from stage1_train_valid_screen import PROTO_FOR_CELL
from stageA_train_valid_lock import apply_native_alpha, boot_extended_14, summarize_boot_vec

_spec_p2 = importlib.util.spec_from_file_location('p2_eval_e1', P2_DIR / 'stage2_eval_locked_test.py')
_p2_mod = importlib.util.module_from_spec(_spec_p2)
_spec_p2.loader.exec_module(_p2_mod)
load_p0_m1_m2_test = _p2_mod.load_p0_m1_m2_test

_spec_bc = importlib.util.spec_from_file_location('bc_e1', BC_DIR / 'stageA_valid_and_lock.py')
_bc_mod = importlib.util.module_from_spec(_spec_bc)
_spec_bc.loader.exec_module(_bc_mod)
load_c0_split = _bc_mod.load_c0_split

_spec_aud = importlib.util.spec_from_file_location('aud_e1', AUD_DIR / 'run_statistical_audit.py')
_aud_mod = importlib.util.module_from_spec(_spec_aud)
_spec_aud.loader.exec_module(_aud_mod)
load_archived_m2_split = _aud_mod.load_archived_m2_split

CELLS_3 = ('mosei768_unaligned_carat', 'mosei768_aligned_tailor', 'm3ed_tailor')
SEEDS = (1, 2, 3)
DEV = torch.device('cuda:0')
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32 = False


def write_csv(path: Path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def fit_n2_alpha_valid(p_va: np.ndarray, y_va: np.ndarray, prior: np.ndarray) -> float:
    """Standard N2 alpha search in [0.00, 0.50] step 0.01: Micro >= N0 - 0.10 maximizing Macro."""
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

    mi0, _ = mi_ma(p_va > 0.25)
    best_a, best_ma = 0.0, -1.0
    for a in np.round(np.linspace(0.0, 0.50, 51), 2):
        b = apply_native_alpha(p_va, prior, float(a))
        mi, ma = mi_ma(b)
        if mi >= mi0 - 0.10 and ma > best_ma + 1e-12:
            best_ma, best_a = ma, float(a)
    return best_a


class EarlyFusionCoupled(nn.Module):
    """Coupled Early Fusion: concatenates visible raw current + M1 recon + visible raw past + M1 logits -> unified MLP."""
    def __init__(self, raw_dims, recon_dim, num_classes, y_tr_prior, hidden=96):
        super().__init__()
        self.raw_proj = nn.ModuleList([
            nn.Sequential(nn.Dropout(0.3), nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.GELU())
            for d in raw_dims
        ])
        self.rec_proj = nn.Sequential(nn.Dropout(0.3), nn.Linear(recon_dim * 3, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.fuse = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(hidden * 7 + num_classes * 2 + 4, hidden * 2),
            nn.LayerNorm(hidden * 2),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(hidden * 2, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.head = nn.Linear(hidden, num_classes)
        self.register_buffer('prior_logit', torch.logit(y_tr_prior.float().clamp(1e-4, 1.0 - 1e-4)))

    def forward(self, x_raw, nb_raw, rec_curr, z_m1_curr, z_m1_past, m, nb_val):
        B, K = nb_val.shape
        cnt = nb_val.sum(dim=1, keepdim=True)
        has_ctx = (cnt > 0).float()
        w = nb_val / cnt.clamp_min(1.0)
        curr_p = [self.raw_proj[i](x_raw[i]) * m[:, i:i + 1] for i in range(3)]
        past_p = []
        for i in range(3):
            p_nb = self.raw_proj[i](nb_raw[i].reshape(B * K, -1)).view(B, K, -1) * m[:, None, i:i + 1]
            past_p.append((w.unsqueeze(-1) * p_nb).sum(dim=1))
        r_p = self.rec_proj(rec_curr.reshape(B, -1))
        cat = torch.cat(curr_p + past_p + [r_p, z_m1_curr, z_m1_past, m, has_ctx], dim=-1)
        return self.head(self.fuse(cat)) + self.prior_logit


class SerialRecoveryCoupled(nn.Module):
    """Coupled Serial Recovery (M1 -> M2): uses M1 reconstructed full features + M1 current/past logits -> context residual."""
    def __init__(self, recon_dim, num_classes, y_tr_prior, hidden=128):
        super().__init__()
        self.proj = nn.ModuleList([
            nn.Sequential(nn.Dropout(0.3), nn.Linear(recon_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
            for _ in range(3)
        ])
        self.enc = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(hidden * 3 + 3, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.25)
        )
        ctx_h = max(32, hidden // 2)
        self.ctx_delta = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(hidden * 2 + num_classes * 2 + 4, ctx_h),
            nn.LayerNorm(ctx_h),
            nn.GELU(),
            nn.Linear(ctx_h, num_classes),
        )
        self.gate = nn.Parameter(torch.zeros(num_classes))

    def encode(self, rec_3, m):
        f = torch.cat([self.proj[i](rec_3[:, i]) for i in range(3)] + [m], dim=-1)
        return self.enc(f)

    def forward(self, x_raw, nb_raw, rec_curr, rec_nb, z_m1_curr, z_m1_past, m, nb_val):
        B, K = nb_val.shape
        cnt = nb_val.sum(dim=1, keepdim=True)
        has_ctx = (cnt > 0).float()
        w = nb_val / cnt.clamp_min(1.0)
        h_curr = self.encode(rec_curr, m)
        m_exp = m[:, None, :].expand(B, K, 3).reshape(B * K, 3)
        h_nb = self.encode(rec_nb.reshape(B * K, 3, -1), m_exp).view(B, K, -1)
        h_past = (w.unsqueeze(-1) * h_nb).sum(dim=1)
        mlp_out = self.ctx_delta(torch.cat([h_curr, h_past, z_m1_curr, z_m1_past, m, has_ctx], dim=-1))
        delta = (z_m1_past - z_m1_curr) + 0.5 * mlp_out
        return z_m1_curr + self.gate[None, :] * has_ctx * delta


class JointAttentionCoupled(nn.Module):
    """Coupled Joint Multi-Head Self-Attention over [curr_T/A/V, M1_recon_T/A/V, past_1, past_2, M1_logits] tokens."""
    def __init__(self, raw_dims, recon_dim, num_classes, y_tr_prior, d_model=96, nhead=4):
        super().__init__()
        self.d_model = d_model
        self.raw_proj = nn.ModuleList([
            nn.Sequential(nn.Dropout(0.3), nn.Linear(d, d_model), nn.LayerNorm(d_model), nn.GELU())
            for d in raw_dims
        ])
        self.rec_proj = nn.ModuleList([
            nn.Sequential(nn.Dropout(0.3), nn.Linear(recon_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
            for _ in range(3)
        ])
        self.past_enc = nn.Sequential(nn.Dropout(0.3), nn.Linear(d_model * 3 + 3, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.z_proj = nn.Sequential(nn.Linear(num_classes * 2 + 4, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.tok_type = nn.Parameter(torch.randn(1, 9, d_model) * 0.02)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=0.2, batch_first=True)
        self.ln1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(0.2), nn.Linear(d_model * 2, d_model))
        self.ln2 = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)
        self.register_buffer('prior_logit', torch.logit(y_tr_prior.float().clamp(1e-4, 1.0 - 1e-4)))

    def forward(self, x_raw, nb_raw, rec_curr, z_m1_curr, z_m1_past, m, nb_val):
        B, K = nb_val.shape
        cnt = nb_val.sum(dim=1, keepdim=True)
        has_ctx = (cnt > 0).float()
        # 3 current raw tokens (masked)
        t_curr = torch.stack([self.raw_proj[i](x_raw[i]) * m[:, i:i + 1] for i in range(3)], dim=1)  # [B, 3, D]
        # 3 M1 reconstructed tokens
        t_rec = torch.stack([self.rec_proj[i](rec_curr[:, i]) for i in range(3)], dim=1)  # [B, 3, D]
        # 2 past utterance tokens (masked with current mask m)
        m_exp = m[:, None, :].expand(B, K, 3).reshape(B * K, 3)
        p_parts = [self.raw_proj[i](nb_raw[i].reshape(B * K, -1)) * m_exp[:, i:i + 1] for i in range(3)]
        t_past = self.past_enc(torch.cat(p_parts + [m_exp], dim=-1)).view(B, K, self.d_model) * nb_val.unsqueeze(-1)
        # 1 M1 logit + mask summary token
        t_z = self.z_proj(torch.cat([z_m1_curr, z_m1_past, m, has_ctx], dim=-1)).unsqueeze(1)
        tokens = torch.cat([t_curr, t_rec, t_past, t_z], dim=1) + self.tok_type  # [B, 9, D]

        # Key padding mask: True means ignore (missing raw modalities & invalid past slots)
        pad_curr = (m < 0.5)
        pad_rec = torch.zeros((B, 3), dtype=torch.bool, device=m.device)
        pad_past = (nb_val < 0.5)
        pad_z = torch.zeros((B, 1), dtype=torch.bool, device=m.device)
        kpm = torch.cat([pad_curr, pad_rec, pad_past, pad_z], dim=1)  # [B, 9]

        attn_out, _ = self.attn(tokens, tokens, tokens, key_padding_mask=kpm, need_weights=False)
        x = self.ln1(tokens + attn_out)
        x = self.ln2(x + self.ffn(x))
        # Valid-token mean pooling
        valid_f = (~kpm).float().unsqueeze(-1)
        pooled = (x * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp_min(1.0)
        return self.head(pooled) + self.prior_logit


@torch.no_grad()
def precompute_m1_recon_and_logits(cell_d, seed: int, lam6: np.ndarray, device):
    """Run frozen OrigM1 seed checkpoint to obtain legitimate M1 reconstructed features & fused logits
    for all 6 Fix6 conditions across train/valid/test (ZERO ground-truth missing feature leakage)."""
    meta = cell_d['meta']
    m1_net = cell_d['make_net']().to(device)
    sd = torch.load(meta['m1_dir'] / f's{seed}.pt', map_location=device, weights_only=True)
    m1_net.load_state_dict(sd, strict=True)
    m1_net.eval()

    bank = cell_d['bank']
    fix6_masks = torch.stack([c.MODE_MASKS[cn] for cn in c.FIX6]).to(device)
    fix6_codes = [int(c.mask_code(c.MODE_MASKS[cn][None])) for cn in c.FIX6]

    # Compute train-split feature mean/std for standardizing M1 reconstructed features (3, D_rec)
    tr_feats_flat = cell_d['tr_d']['features'].float().flatten(2)  # [N_tr, 3, D_rec]
    mu_rec = tr_feats_flat.mean(dim=0, keepdim=True).to(device)    # [1, 3, D_rec]
    sd_rec = tr_feats_flat.std(dim=0, keepdim=True).clamp_min(1e-3).to(device)
    D_rec = int(tr_feats_flat.shape[-1])

    out = {}
    for sp_name, sp_d, lk_key, knn_key in (
        ('train', cell_d['tr_d'], 'tr_lookup', 'tr_knn'),
        ('valid', cell_d['va_d'], 'va_lookup', 'va_knn'),
        ('test',  cell_d['te_d'], 'te_lookup', 'te_knn'),
    ):
        feats = sp_d['features'].float().to(device)
        zeros = sp_d['zero'].float().to(device)
        sel_l, w_l = bank[lk_key]
        knn_t = torch.tensor(bank[knn_key], dtype=torch.float32, device=device)
        N = len(feats)
        L = meta['num_classes']
        recs = torch.empty((6, N, 3, D_rec), dtype=torch.float16, device='cpu')
        z_m1 = torch.empty((6, N, L), dtype=torch.float32, device='cpu')
        for ci in range(6):
            m_bool = fix6_masks[ci]
            j = fix6_codes[ci]
            lv = float(lam6[ci])
            for st_i in range(0, N, 512):
                en_i = min(N, st_i + 512)
                idx_v = torch.arange(st_i, en_i, device=device)
                mb = m_bool[None].expand(len(idx_v), -1)
                x_in = torch.where(mb[..., None, None], feats[idx_v], zeros[idx_v])
                m1_net.lookup = (sel_l[j, idx_v], w_l[j, idx_v])
                det = m1_net(x_in, mb, bank, return_details=True)
                m1_net.lookup = None
                pb = ((1.0 - lv) * det['final'] + lv * knn_t[ci, idx_v]).clamp(1e-6, 1.0 - 1e-6)
                zb = torch.log(pb / (1.0 - pb))
                rc = ((det['recon'].flatten(2) - mu_rec) / sd_rec).clamp(-6.0, 6.0)
                recs[ci, st_i:en_i] = rc.half().cpu()
                z_m1[ci, st_i:en_i] = zb.cpu()
        out[sp_name] = (recs, z_m1)
    return out, D_rec


def load_raw_proto_splits(proto: str, device):
    tr_z = np.load(P2_DIR / 'cache_tv' / f'{proto}_train.npz', allow_pickle=True)
    va_z = np.load(P2_DIR / 'cache_tv' / f'{proto}_valid.npz', allow_pickle=True)
    norm = torch.load(P2_DIR / 'models' / f'{proto}_raw_norm.pt', map_location='cpu', weights_only=False)
    means, stds = norm['means'], norm['stds']
    X_tr = [torch.tensor((tr_z[m] - means[m]) / stds[m], dtype=torch.float32, device=device) for m in 'TAV']
    X_va = [torch.tensor((va_z[m] - means[m]) / stds[m], dtype=torch.float32, device=device) for m in 'TAV']
    if proto in ('MOSEI_U', 'MOSEI_A'):
        pkl_name = 'unaligned_50.pkl' if proto == 'MOSEI_U' else 'aligned_50.pkl'
        with (MMSA_PROC / pkl_name).open('rb') as f:
            raw_te = pickle.load(f)['test']
        T, A, V = mean_pool_nonzero(raw_te['text']), mean_pool_nonzero(raw_te['audio']), mean_pool_nonzero(raw_te['vision'])
        X_te = [torch.tensor((arr - means[m]) / stds[m], dtype=torch.float32, device=device) for m, arr in zip('TAV', (T, A, V))]
    else:
        u_te = np.load(ROOT / 'utt_test.npz', allow_pickle=True)
        X_te = [torch.tensor((u_te[m] - means[m]) / stds[m], dtype=torch.float32, device=device) for m in 'TAV']
    return dict(train=X_tr, valid=X_va, test=X_te, dims=[int(t.shape[1]) for t in X_tr])


def main():
    t0 = time.time()
    print('=== Exp 1: Dual-Source Decoupling vs Coupled Baselines (3 Cells x 3 Seeds, GPU 2) ===', flush=True)
    ab_cfg = json.loads((AB_DIR / 'valid_all_configs.json').read_text())
    p3_cfgs = json.loads((P3_DIR / 'calibration_configs.json').read_text())
    fix6_f = torch.stack([c.MODE_MASKS[cn] for cn in c.FIX6]).float().to(DEV)
    out_cache = DIR / 'exp1_models'
    out_cache.mkdir(parents=True, exist_ok=True)

    raw_by_proto = {p: load_raw_proto_splits(p, DEV) for p in ('MOSEI_U', 'MOSEI_A', 'M3ED')}
    b10_te_by_proto = {p: load_archived_m2_split(p, 'B10', 'test', None) for p in ('MOSEI_U', 'MOSEI_A', 'M3ED')}

    METHODS = ('Backbone_RM', 'Retrieval_Only', 'Context_Only', 'Early_Fusion', 'Serial_Recovery', 'Joint_Attention', 'DSER_Ours')
    boot_by_cell = {cell: {} for cell in CELLS_3}
    param_counts = {}
    summary_rows = []
    paired_rows = []

    for cell in CELLS_3:
        tc = time.time()
        proto = PROTO_FOR_CELL[cell]
        print(f'\n--- Cell: {cell} ({proto}) ---', flush=True)
        cell_d = load_cell_test(cell, DEV)
        lam_raw, prior, _ = get_archived_lam_and_prior(cell)
        lam_arr = np.asarray(lam_raw, dtype=np.float32)
        lam3x6 = np.repeat(lam_arr, 6 // lam_arr.shape[1], axis=1)
        nb_tr_i, nb_tr_v, _, y_tr = cell_d['hist']['train'][:4]
        nb_va_i, nb_va_v, _, y_va = cell_d['hist']['valid'][:4]
        nb_te_i, nb_te_v, g_te, y_te = cell_d['hist']['test'][:4]
        y_tr_t = torch.tensor(y_tr, dtype=torch.float32, device=DEV)
        y_va_t = torch.tensor(y_va, dtype=torch.float32, device=DEV)
        prior_t = y_tr_t.mean(dim=0)
        L = int(y_tr.shape[1])

        nb_ti_t, nb_tv_t = torch.tensor(nb_tr_i, dtype=torch.long, device=DEV), torch.tensor(nb_tr_v, dtype=torch.float32, device=DEV)
        nb_vi_t, nb_vv_t = torch.tensor(nb_va_i, dtype=torch.long, device=DEV), torch.tensor(nb_va_v, dtype=torch.float32, device=DEV)
        nb_ei_t, nb_ev_t = torch.tensor(nb_te_i, dtype=torch.long, device=DEV), torch.tensor(nb_te_v, dtype=torch.float32, device=DEV)
        raw_d = raw_by_proto[proto]

        # 1. Train & evaluate the 3 coupled baselines across 3 seeds (with disk caching)
        coupled_va = {m: [] for m in ('Early_Fusion', 'Serial_Recovery', 'Joint_Attention')}
        coupled_te = {m: [] for m in ('Early_Fusion', 'Serial_Recovery', 'Joint_Attention')}

        for seed in SEEDS:
            need_any = any(not (out_cache / f'{cell}_{m}_s{seed}_te.npy').is_file() for m in ('Early_Fusion', 'Serial_Recovery', 'Joint_Attention'))
            if need_any:
                m1_cache, D_rec = precompute_m1_recon_and_logits(cell_d, seed, lam3x6[seed - 1], DEV)
                rec_tr, z_tr = m1_cache['train']
                rec_va, z_va = m1_cache['valid']
                rec_te, z_te = m1_cache['test']
            else:
                D_rec = int(cell_d['tr_d']['features'].flatten(2).shape[-1])

            for m_name in ('Early_Fusion', 'Serial_Recovery', 'Joint_Attention'):
                f_va = out_cache / f'{cell}_{m_name}_s{seed}_va.npy'
                f_te = out_cache / f'{cell}_{m_name}_s{seed}_te.npy'
                c.set_seed(500 + seed)
                if m_name == 'Early_Fusion':
                    net = EarlyFusionCoupled(raw_d['dims'], D_rec, L, prior_t, hidden=96).to(DEV)
                elif m_name == 'Serial_Recovery':
                    net = SerialRecoveryCoupled(D_rec, L, prior_t, hidden=128).to(DEV)
                else:
                    net = JointAttentionCoupled(raw_d['dims'], D_rec, L, prior_t, d_model=96, nhead=4).to(DEV)
                param_counts[(cell, m_name)] = count_params(net)
                if f_va.is_file() and f_te.is_file():
                    coupled_va[m_name].append(np.load(f_va))
                    coupled_te[m_name].append(np.load(f_te))
                    continue

                opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
                gen = torch.Generator().manual_seed(4080 + seed)
                n_tr, n_va, n_te = len(y_tr), len(y_va), len(y_te)

                def get_past_z(z_cpu, ci_vec, nb_i_t, nb_v_t):
                    # z_cpu: [6, N, L]
                    nb_i_np = nb_i_t.cpu().numpy()
                    ci_np = ci_vec.cpu().numpy()
                    z_nb = torch.tensor(z_cpu.numpy()[ci_np[:, None], nb_i_np], dtype=torch.float32, device=DEV)
                    w = nb_v_t / nb_v_t.sum(dim=1, keepdim=True).clamp_min(1.0)
                    return (w.unsqueeze(-1) * z_nb).sum(dim=1)

                @torch.no_grad()
                def eval_sp(X_sp, rec_cpu, z_cpu, nb_i_t, nb_v_t, n_sp):
                    net.eval()
                    out = []
                    for ci in range(6):
                        m_f = fix6_f[ci][None].expand(n_sp, 3)
                        rc_ci = rec_cpu[ci].to(DEV, dtype=torch.float32)
                        z_ci = z_cpu[ci].to(DEV, dtype=torch.float32)
                        chunks = []
                        for ids in torch.arange(n_sp, device=DEV).split(512):
                            xb = [t[ids] for t in X_sp]
                            nb_raw = [t[nb_i_t[ids]] for t in X_sp]
                            w = nb_v_t[ids] / nb_v_t[ids].sum(dim=1, keepdim=True).clamp_min(1.0)
                            zp = (w.unsqueeze(-1) * z_ci[nb_i_t[ids]]).sum(dim=1)
                            if m_name == 'Serial_Recovery':
                                logits = net(xb, nb_raw, rc_ci[ids], rc_ci[nb_i_t[ids]], z_ci[ids], zp, m_f[ids], nb_v_t[ids])
                            else:
                                logits = net(xb, nb_raw, rc_ci[ids], z_ci[ids], zp, m_f[ids], nb_v_t[ids])
                            chunks.append(torch.sigmoid(logits))
                        out.append(torch.cat(chunks, dim=0))
                    return torch.stack(out, dim=0)

                best_val, best_state = float('inf'), None
                for ep in range(1, 21):
                    net.train()
                    perm = torch.randperm(n_tr, generator=gen)
                    cond_perm = torch.randint(0, 6, (n_tr,), generator=gen)
                    for st_i in range(0, n_tr, 256):
                        ii_cpu = perm[st_i:st_i + 256]
                        ci_cpu = cond_perm[st_i:st_i + 256]
                        ii = ii_cpu.to(DEV)
                        m_b = fix6_f[ci_cpu.to(DEV)]
                        xb = [t[ii] for t in raw_d['train']]
                        nb_i_b = nb_ti_t[ii]
                        nb_v_b = nb_tv_t[ii]
                        nb_raw = [t[nb_i_b] for t in raw_d['train']]
                        rc_b = rec_tr[ci_cpu, ii_cpu].to(DEV, dtype=torch.float32)
                        zc_b = z_tr[ci_cpu, ii_cpu].to(DEV, dtype=torch.float32)
                        nb_i_cpu = nb_i_b.cpu()
                        z_nb_b = z_tr[ci_cpu[:, None], nb_i_cpu].to(DEV, dtype=torch.float32)
                        w = nb_v_b / nb_v_b.sum(dim=1, keepdim=True).clamp_min(1.0)
                        zp_b = (w.unsqueeze(-1) * z_nb_b).sum(dim=1)
                        if m_name == 'Serial_Recovery':
                            rc_nb_b = rec_tr[ci_cpu[:, None], nb_i_cpu].to(DEV, dtype=torch.float32)
                            logits = net(xb, nb_raw, rc_b, rc_nb_b, zc_b, zp_b, m_b, nb_v_b)
                        else:
                            logits = net(xb, nb_raw, rc_b, zc_b, zp_b, m_b, nb_v_b)
                        loss, _ = compute_phase3_loss('B10', logits, y_tr_t[ii], m_b)
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()

                    pv = eval_sp(raw_d['valid'], rec_va, z_va, nb_vi_t, nb_vv_t, n_va)
                    vo = val_bce_pair_obj(pv, y_va_t)
                    if vo < best_val:
                        best_val = vo
                        best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

                net.load_state_dict({k: v.to(DEV) for k, v in best_state.items()})
                pv_np = eval_sp(raw_d['valid'], rec_va, z_va, nb_vi_t, nb_vv_t, n_va).cpu().numpy().astype(np.float32)
                pe_np = eval_sp(raw_d['test'],  rec_te, z_te, nb_ei_t, nb_ev_t, n_te).cpu().numpy().astype(np.float32)
                np.save(f_va, pv_np)
                np.save(f_te, pe_np)
                coupled_va[m_name].append(pv_np)
                coupled_te[m_name].append(pe_np)
            print(f'  [{cell}] seed {seed} coupled models done ({time.time()-tc:.1f}s)', flush=True)

        # 2. Load locked archive arms A0, A5, A6, A7
        vc = ab_cfg[cell]
        core_te, knn_te, p_p0_m2 = load_p0_m1_m2_test(cell)
        p_m1_te, _ = st.fuse((core_te, knn_te, p_p0_m2), p3_cfgs[cell]['A0_P0']['lam'], p3_cfgs[cell]['A0_P0']['w'])
        p_c0_te = load_c0_split(cell, 'test', y_te)
        p_b10_te = b10_te_by_proto[proto]
        w_a7 = np.asarray(vc['w_b10'], dtype=np.float64)[:, None, None, None]
        w_a6 = np.asarray(vc['w_a6'], dtype=np.float64)[:, None, None, None]
        p_a7 = ((1.0 - w_a7) * p_m1_te + w_a7 * p_b10_te).astype(np.float32)
        p_a6 = ((1.0 - w_a6) * p_c0_te + w_a6 * p_b10_te).astype(np.float32)

        arm_preds = {
            'Backbone_RM':    (p_c0_te > 0.25, p_c0_te, 0.0, 0),
            'Retrieval_Only': (apply_native_alpha(p_m1_te, prior, vc['a5_alpha']), p_m1_te, vc['a5_alpha'], 0),
            'Context_Only':   (apply_native_alpha(p_a6, prior, vc['a6_alpha']), p_a6, vc['a6_alpha'], 182098 if proto != 'M3ED' else 343317),
            'DSER_Ours':      (apply_native_alpha(p_a7, prior, vc['a7_alpha']), p_a7, vc['a7_alpha'], 182098 if proto != 'M3ED' else 343317),
        }
        for m_name in ('Early_Fusion', 'Serial_Recovery', 'Joint_Attention'):
            p_va_s = np.stack(coupled_va[m_name])
            p_te_s = np.stack(coupled_te[m_name])
            al = fit_n2_alpha_valid(p_va_s, y_va, prior)
            arm_preds[m_name] = (apply_native_alpha(p_te_s, prior, al), p_te_s, al, param_counts[(cell, m_name)])

        # 3. Grouped paired bootstrap (2,000 draws, seed=126)
        draw = st.draw(g_te, 126)
        for m_name in METHODS:
            b_m, p_m, al, npar = arm_preds[m_name]
            bd = boot_extended_14(b_m, y_te, p_m, draw)
            boot_by_cell[cell][m_name] = bd
            summary_rows.append(dict(
                scope=cell, method=m_name, m2_params=npar, n2_alpha=round(al, 3),
                Micro=round(float(bd['Micro'][0]), 4), Macro=round(float(bd['Macro'][0]), 4),
                mAP=round(float(bd['mAP'][0]), 4), Multi=round(float(bd['Multi'][0]), 4),
                TruePairs=round(float(bd['TruePairs'][0]), 2), FalsePairs=round(float(bd['FalsePairs'][0]), 2),
            ))

    # Mean across 3 representative cells + paired Bootstrap (DSER_Ours - Baseline)
    for m_name in METHODS:
        row = dict(scope='MEAN_3CELL', method=m_name, m2_params='', n2_alpha='')
        for mk in ('Micro', 'Macro', 'mAP', 'Multi', 'TruePairs', 'FalsePairs'):
            vec = np.mean([boot_by_cell[c_][m_name][mk] for c_ in CELLS_3], axis=0)
            row[mk] = round(float(vec[0]), 4)
        summary_rows.append(row)

    for sc_name, cells in [(c_, [c_]) for c_ in CELLS_3] + [('MEAN_3CELL', list(CELLS_3))]:
        for base in ('Early_Fusion', 'Serial_Recovery', 'Joint_Attention', 'Retrieval_Only', 'Context_Only'):
            for mk in ('Micro', 'Macro', 'mAP', 'Multi', 'TruePairs', 'FalsePairs'):
                v_new = np.mean([boot_by_cell[c_]['DSER_Ours'][mk] for c_ in cells], axis=0)
                v_ref = np.mean([boot_by_cell[c_][base][mk] for c_ in cells], axis=0)
                sd = summarize_boot_vec(v_new - v_ref)
                paired_rows.append(dict(
                    scope=sc_name, contrast=f'DSER_Ours - {base}', metric=mk,
                    delta=round(sd['delta'], 4), lo=round(sd['lo'], 4), hi=round(sd['hi'], 4),
                    p_raw=round(sd['p_raw'], 6), sig_005=bool(sd['sig']),
                ))

    write_csv(DIR / 'exp1_decoupling_summary.csv', summary_rows)
    write_csv(DIR / 'exp1_decoupling_paired.csv', paired_rows)

    print('\n=== Exp 1 Summary (MEAN_3CELL) ===')
    for r in summary_rows:
        if r['scope'] == 'MEAN_3CELL':
            print(f"  {r['method']:16s}: Mi={r['Micro']:.3f} Ma={r['Macro']:.3f} mAP={r['mAP']:.3f} "
                  f"Mu={r['Multi']:.3f} TP={r['TruePairs']:.1f} FP={r['FalsePairs']:.1f}")
    print('\n=== Exp 1 Paired (DSER_Ours - Coupled Baselines, MEAN_3CELL) ===')
    for r in paired_rows:
        if r['scope'] == 'MEAN_3CELL' and any(b in r['contrast'] for b in ('Early_Fusion', 'Serial_Recovery', 'Joint_Attention')):
            print(f"  {r['contrast']:30s} {r['metric']:10s}: {r['delta']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}] p={r['p_raw']:.4f}{'*' if r['sig_005'] else ''}")
    print(f'\nExp 1 finished in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
