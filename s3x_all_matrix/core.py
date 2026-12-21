"""Unified zero-attention S3-X + Q0 engine for CARAT, LDDU, and TAILOR across all datasets.

Training and evaluation conventions:
- M1: Train-mean centered + 48-d CCA (gamma=0.1) cross-group Top-16 retrieval (0 trainable params).
      Excludes same-group (video/dialogue) samples in train when group IDs exist, else self.
- M2: Single Ridge-initialized linear cross_base (3*D -> D per modality) + backbone downstream head
      + EMA complete-TAV Logit KD (zero HMG, zero ret_proj, zero MI-CL, zero 4th-stream, zero attention).
- M3: CleanCtxHead (shared missing-aware encoder + uniform past mean + 2-layer MLP_ctx + static gate),
      strictly non-overlapping past-only K<=2 with identical missing mask (0 text leakage).
- M4: Validation-only Q0 calibration (lam_1/lam_2 -> w -> Q0 per-condition count-matching tau_m -> M4b alpha).
- Individual drivers specify their validation and test lock boundaries.
- 2,000-resample group-paired Bootstrap (seed=126) for 95% CIs.
"""
from copy import deepcopy
import csv
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / 's3x_all_matrix'
CONDS = ('TAV', 'TA', 'TV', 'AV', 'T', 'A', 'V')
FIX6 = CONDS[1:]
MODE_MASKS = {
    'TAV': torch.tensor([True, True, True]),
    'TA': torch.tensor([True, True, False]),
    'TV': torch.tensor([True, False, True]),
    'AV': torch.tensor([False, True, True]),
    'T': torch.tensor([True, False, False]),
    'A': torch.tensor([False, True, False]),
    'V': torch.tensor([False, False, True]),
}
U2_CFG = {
    'rm_probability': 0.5,
    'double_missing_conditional_probability': 0.3,
    'conditional_single_drop_TAV': [1 / 3, 1 / 3, 1 / 3],
}
PLAN = dict(
    epochs=18,
    warmup_epochs=2,
    batch_size=64,
    warmup_alpha_lr=1.5e-3,
    joint_alpha_lr=6e-4,
    min_alpha_lr=6e-5,
    beta_lr=1e-4,
    min_beta_lr=1e-5,
    cross_base_lr_scale=0.35,
    weight_decay=1e-4,
    beta_weight_decay=1e-4,
    grad_clip=1.0,
    ema_decay=0.99,
    kd_weight=0.22,
    recon_weight=0.15,
    anchor_weight=0.20,
    retrieval_temp=0.08,
    cca_dim=48,
    cca_gamma=0.1,
    k=16,
    threshold=0.25,
)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def mask_code(mask: torch.Tensor) -> torch.Tensor:
    return mask[:, 0].long() * 4 + mask[:, 1].long() * 2 + mask[:, 2].long()


def sample_u2_masks(n: int, rng: np.random.Generator, device='cpu') -> torch.Tensor:
    masks = np.ones((n, 3), dtype=bool)
    drop = rng.random(n) < U2_CFG['rm_probability']
    n_drop = int(drop.sum())
    if n_drop > 0:
        idx = np.where(drop)[0]
        is_double = rng.random(n_drop) < U2_CFG['double_missing_conditional_probability']
        for i, dbl in zip(idx, is_double):
            if dbl:
                keep = int(rng.integers(0, 3))
                masks[i, :] = False
                masks[i, keep] = True
            else:
                d = int(rng.integers(0, 3))
                masks[i, d] = False
    return torch.tensor(masks, dtype=torch.bool, device=device)


# =====================================================================
# M1: Train-mean centered + 48-d CCA cross-group Top-16 retrieval (0 params)
# =====================================================================
@torch.no_grad()
def fit_cca_48(train_flat_list, dim=48, gamma=0.1, device='cuda:0'):
    """Fit 3-view regularized CCA (max-correlation generalized eigenproblem)."""
    views = [v.to(device=device, dtype=torch.float64) for v in train_flat_list]
    n = views[0].shape[0]
    means = [v.mean(dim=0, keepdim=True) for v in views]
    centered = [v - m for v, m in zip(views, means)]
    # Concatenate all 3 views for GCCA / MCCA: solve (C_all) u = lam (C_blk) u
    dims = [c.shape[1] for c in centered]
    d_tot = sum(dims)
    X = torch.cat(centered, dim=1)  # [N, d_tot]
    cov_all = (X.T @ X) / n
    cov_blk = torch.zeros_like(cov_all)
    off = 0
    for d in dims:
        blk = cov_all[off:off + d, off:off + d]
        reg = gamma * (blk.diag().mean().clamp_min(1e-6))
        cov_blk[off:off + d, off:off + d] = blk + reg * torch.eye(d, device=device, dtype=torch.float64)
        off += d
    # Whiten via Cholesky of block-diagonal cov_blk
    L = torch.linalg.cholesky(cov_blk)
    Linv = torch.linalg.solve_triangular(L, torch.eye(d_tot, device=device, dtype=torch.float64), upper=False)
    M = Linv @ cov_all @ Linv.T
    M = 0.5 * (M + M.T)
    eigvals, eigvecs = torch.linalg.eigh(M)
    k = min(dim, d_tot)
    top = eigvecs[:, -k:].flip(1)  # [d_tot, k]
    W = Linv.T @ top  # [d_tot, k]
    mats = []
    off = 0
    for d in dims:
        mats.append(W[off:off + d].float())
        off += d
    return [m.float() for m in means], mats


@torch.no_grad()
def build_m1_bank_and_donors(train_d, valid_d, test_d, device, train_gids=None,
                             gamma=0.1, cca_dim=48, k=16, temp=0.08):
    """Build train-mean centered + CCA shared key bank and precompute Top-16 donors & weights."""
    tr_f = train_d['features'].float()  # [N, 3, L, D]
    tr_y = train_d['labels'].float().to(device)
    mu = tr_f.mean(dim=0, keepdim=True)  # [1, 3, L, D]

    def flat_norm(feats):
        c = feats.float() - mu
        return [F.normalize(c[:, m].reshape(len(feats), -1), dim=-1) for m in range(3)]

    tr_flat = flat_norm(tr_f)
    means, mats = fit_cca_48(tr_flat, dim=cca_dim, gamma=gamma, device=device)

    def embed_views(flat_list):
        return [F.normalize((v.to(device) - means[m]) @ mats[m], dim=-1) for m, v in enumerate(flat_list)]

    tr_keys = embed_views(tr_flat)  # list of 3 [N_tr, 48]

    gid_t = None
    if train_gids is not None:
        _, inv = np.unique(np.asarray(train_gids), return_inverse=True)
        gid_t = torch.tensor(inv, dtype=torch.long, device=device)

    def compute_donors(split_d, exclude=False):
        n = len(split_d['labels'])
        q_keys = tr_keys if exclude else embed_views(flat_norm(split_d['features']))
        names = CONDS if exclude else FIX6
        sel = torch.zeros((8, n, k), dtype=torch.long, device=device)
        w = torch.zeros((8, n, k), dtype=torch.float32, device=device)
        knn_p = torch.zeros((6, n, tr_y.shape[1]), dtype=torch.float32, device=device) if not exclude else None

        for ci, cname in enumerate(names):
            j = int(mask_code(MODE_MASKS[cname][None]))
            mods = [m for m, ch in enumerate('TAV') if ch in cname]
            for ids in torch.arange(n).split(256):
                ids_d = ids.to(device)
                score = sum(q_keys[m][ids_d] @ tr_keys[m].T for m in mods) / len(mods)
                if exclude:
                    if gid_t is not None:
                        score.masked_fill_(gid_t[ids_d, None] == gid_t[None, :], -torch.inf)
                    else:
                        score[torch.arange(len(ids), device=device), ids_d] = -torch.inf
                vals, idx = score.topk(k, dim=1)
                wt = (vals / temp).softmax(dim=1)
                sel[j, ids_d] = idx
                w[j, ids_d] = wt
                if not exclude:
                    knn_p[ci, ids_d] = (wt[..., None] * tr_y[idx]).sum(dim=1)
        if exclude:
            if gid_t is not None:
                assert not (gid_t[sel[1:]] == gid_t[None, :, None]).any(), 'Same-group donor leak!'
            else:
                assert not (sel[1:] == torch.arange(n, device=device)[None, :, None]).any(), 'Self donor leak!'
        return sel, w, (knn_p.cpu().numpy() if knn_p is not None else None)

    tr_sel, tr_w, _ = compute_donors(train_d, exclude=True)
    va_sel, va_w, va_knn = compute_donors(valid_d, exclude=False)
    te_sel, te_w, te_knn = compute_donors(test_d, exclude=False)

    bank = dict(
        own_features=tr_f.to(device=device, dtype=torch.float16),
        train_labels=tr_y,
        base_rate=tr_y.mean(dim=0),
        tr_lookup=(tr_sel, tr_w),
        va_lookup=(va_sel, va_w),
        te_lookup=(te_sel, te_w),
        va_knn=va_knn,
        te_knn=te_knn,
    )
    return bank


# =====================================================================
# M2: Zero-Attention S3-X Adapters for CARAT, LDDU, TAILOR
# =====================================================================
class BaseS3XAdapter(nn.Module):
    """Shared M1 lookup + Missing Switch + 1-Layer Ridge Linear cross_base (zero attention)."""

    def __init__(self, hidden: int, labels: int):
        super().__init__()
        self.hidden = hidden
        self.labels = labels
        self.cross_base = nn.ModuleList([nn.Linear(hidden * 3, hidden) for _ in range(3)])
        self.lookup = None

    @torch.no_grad()
    def align_cross_base_from_train(self, train_features: torch.Tensor, ridge: float = 1e-2):
        dev = self.cross_base[0].weight.device
        f = train_features.float().cpu()  # [N, 3, L, D]
        rows = f.shape[0] * self.labels
        x_tva = torch.cat((f[:, 0], f[:, 2], f[:, 1]), dim=-1).reshape(rows, self.hidden * 3)
        ones = torch.ones((rows, 1), dtype=f.dtype)
        xb = torch.cat((x_tva, ones), dim=-1)
        reg = ridge * torch.eye(self.hidden * 3 + 1, dtype=f.dtype)
        reg[-1, -1] = 0.0
        xtx = xb.T @ xb / rows + reg
        for m in range(3):
            y = f[:, m].reshape(rows, self.hidden)
            sol = torch.linalg.solve(xtx, xb.T @ y / rows)
            self.cross_base[m].weight.copy_(sol[:-1].T.to(dev))
            self.cross_base[m].bias.copy_(sol[-1].to(dev))

    def _reconstruct(self, obs_lwr, available, bank, exclude_ids=None):
        obs = obs_lwr.detach().masked_fill(~available[..., None, None], 0.0)
        if exclude_ids is None:
            idx, w = self.lookup
        else:
            j = mask_code(available)
            ids = exclude_ids.to(obs.device)
            idx, w = bank['tr_lookup'][0][j, ids], bank['tr_lookup'][1][j, ids]
        values = bank['own_features'][idx].float()  # [B, K, 3, L, D]
        donor_mean = torch.einsum('bk,bkmld->bmld', w, values)
        bases = [torch.where(available[:, m, None, None], obs[:, m], donor_mean[:, m]) for m in range(3)]
        base_tva = torch.cat((bases[0], bases[2], bases[1]), dim=-1)
        recon = torch.stack([
            torch.where(available[:, m, None, None], obs[:, m], self.cross_base[m](base_tva))
            for m in range(3)
        ], dim=1)
        return recon


class CaratS3X(BaseS3XAdapter):
    """CARAT S3-X (exact slim_v2/S3X): cross_base + cloned CARAT beta (va2t/ta2v/tv2a), clf_weights, agg."""

    def __init__(self, backend, hidden=256, labels=6):
        super().__init__(hidden, labels)
        m = backend.model
        self.beta = nn.ModuleList([deepcopy(m.va2t), deepcopy(m.ta2v), deepcopy(m.tv2a)])
        self.clf_weights = nn.ParameterList([
            nn.Parameter(m.text_clf_weight.detach().clone()),
            nn.Parameter(m.visual_clf_weight.detach().clone()),
            nn.Parameter(m.audio_clf_weight.detach().clone()),
        ])
        self.agg = deepcopy(m.agg)

    def downstream_prefixes(self):
        return ('beta.', 'clf_weights.', 'agg.')

    def set_stage_trainable(self, stage2: bool):
        for name, p in self.named_parameters():
            if name.startswith(self.downstream_prefixes()):
                p.requires_grad_(stage2)
            else:
                p.requires_grad_(True)

    def _decode(self, recon_tav):
        t, a, v = recon_tav[:, 0], recon_tav[:, 1], recon_tav[:, 2]
        merged = torch.cat((t, v, a), dim=-1)
        bt, bv, ba = self.beta[0](merged), self.beta[1](merged), self.beta[2](merged)
        logits_m = torch.stack([
            torch.einsum('bld,ld->bl', bt, self.clf_weights[0]),
            torch.einsum('bld,ld->bl', bv, self.clf_weights[1]),
            torch.einsum('bld,ld->bl', ba, self.clf_weights[2]),
        ], dim=-1)
        main = torch.sigmoid(logits_m.max(dim=-1).values)
        stacked = torch.stack((bt, bv, ba), dim=1)
        aggregated = torch.sigmoid(self.agg(stacked.flatten(2))).mean(dim=1)
        prob = ((main + aggregated) / 2.0).clamp(1e-6, 1.0 - 1e-6)
        logits = torch.logit(prob)
        return prob, logits

    def forward(self, lwr, available, bank, backend=None, exclude_ids=None, return_details=False):
        recon = self._reconstruct(lwr, available, bank, exclude_ids=exclude_ids)
        prob, logits = self._decode(recon)
        if not return_details:
            return prob
        return dict(final=prob, logits=logits, recon=recon)


class LdduS3X(BaseS3XAdapter):
    """LDDU S3-X: cross_base + cloned LDDU downstream head (encoder, common_classfier, final_classifier, var_classifier1)."""

    def __init__(self, lddu_model, hidden=256, labels=6):
        super().__init__(hidden, labels)
        self.encoder = deepcopy(lddu_model.encoder)
        self.common_classfier = deepcopy(lddu_model.common_classfier)
        self.final_classifier = deepcopy(lddu_model.final_classifier)
        self.var_classifier1 = deepcopy(lddu_model.var_classifier1)

    def downstream_prefixes(self):
        return ('encoder.', 'common_classfier.', 'final_classifier.', 'var_classifier1.')

    def set_stage_trainable(self, stage2: bool):
        for name, p in self.named_parameters():
            if name.startswith(self.downstream_prefixes()):
                p.requires_grad_(stage2)
            else:
                p.requires_grad_(True)

    def _decode(self, recon_tav):
        l_vat = [recon_tav[:, 2], recon_tav[:, 1], recon_tav[:, 0]]
        mus, stds = [], []
        for idx in range(3):
            mu, log_var = self.encoder[idx].encode(l_vat[idx])
            mus.append(mu)
            stds.append(torch.exp(0.5 * log_var.clamp(-10.0, 10.0)))
        common_feat = torch.cat(l_vat, dim=-1)
        common_prob = self.common_classfier(common_feat).squeeze(-1)
        mus_feat = torch.cat(mus, dim=-1)
        stds_feat = torch.cat(stds, dim=-1)
        mu_probs = torch.cat([self.final_classifier[i](mus_feat[:, i:i + 1, :]).squeeze(-1) for i in range(self.labels)], dim=-1)
        std_probs = torch.cat([self.var_classifier1[i](stds_feat[:, i:i + 1, :]).squeeze(-1) for i in range(self.labels)], dim=-1)
        prob = (mu_probs * common_prob + std_probs * (1.0 - common_prob)).clamp(1e-6, 1.0 - 1e-6)
        logits = torch.logit(prob)
        return prob, logits

    def forward(self, lwr, available, bank, backend=None, exclude_ids=None, return_details=False):
        recon = self._reconstruct(lwr, available, bank, exclude_ids=exclude_ids)
        prob, logits = self._decode(recon)
        if not return_details:
            return prob
        return dict(final=prob, logits=logits, recon=recon)


class TailorS3X(BaseS3XAdapter):
    """TAILOR S3-X (Zero Attention!): cross_base + residual 2-layer MLP tailor_fusion + cloned cross_classifier."""

    def __init__(self, tailor_model, hidden=256, labels=6, dropout=0.1):
        super().__init__(hidden, labels)
        self.tailor_fusion = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        nn.init.zeros_(self.tailor_fusion[-1].weight)
        nn.init.zeros_(self.tailor_fusion[-1].bias)
        self.cross_classifier = deepcopy(tailor_model.cross_classifier)

    def downstream_prefixes(self):
        return ('cross_classifier.',)

    def set_stage_trainable(self, stage2: bool):
        for name, p in self.named_parameters():
            if name.startswith(self.downstream_prefixes()):
                p.requires_grad_(stage2)
            else:
                p.requires_grad_(True)

    def _decode(self, recon_tav):
        B, _, L, _ = recon_tav.shape
        cat_tav = torch.cat((recon_tav[:, 0], recon_tav[:, 1], recon_tav[:, 2]), dim=-1)
        fused = recon_tav.mean(dim=1) + self.tailor_fusion(cat_tav)
        logits = self.cross_classifier.dense(fused).view(B, L)
        prob = torch.sigmoid(logits).clamp(1e-6, 1.0 - 1e-6)
        return prob, logits

    def forward(self, lwr, available, bank, backend=None, exclude_ids=None, return_details=False):
        recon = self._reconstruct(lwr, available, bank, exclude_ids=exclude_ids)
        prob, logits = self._decode(recon)
        if not return_details:
            return prob
        return dict(final=prob, logits=logits, recon=recon)


# =====================================================================
# S3-X Loss (Zero MI-CL: BCE + Missing MSE/Cos + TAV Anchor + EMA KD)
# =====================================================================
def compute_s3x_loss(net, ema_net, backend, x_miss, x_full, mask, y, ids, bank,
                     plan=PLAN, stage2=False):
    det = net(x_miss, mask, bank, backend=backend, exclude_ids=ids, return_details=True)
    loss_cls = F.binary_cross_entropy(det['final'], y)

    # Missing-modality feature reconstruction loss (MSE + 1 - Cosine)
    miss = ~mask  # [B, 3]
    if bool(miss.any()):
        pred_m = det['recon'][miss]
        tgt_m = x_full[miss]
        loss_mse = F.mse_loss(pred_m, tgt_m)
        loss_cos = (1.0 - F.cosine_similarity(pred_m, tgt_m, dim=-1)).mean()
        loss_recon = loss_mse + loss_cos
    else:
        loss_recon = x_miss.new_tensor(0.0)

    # Complete-TAV anchor loss
    all_vis = torch.ones_like(mask)
    det_full = net(x_full, all_vis, bank, backend=backend, exclude_ids=ids, return_details=True)
    loss_anchor = F.binary_cross_entropy(det_full['final'], y)

    # EMA Complete-TAV frequency-aware Smooth-L1 Logit KD (Stage 2)
    if stage2 and ema_net is not None:
        with torch.no_grad():
            t_det = ema_net(x_full, all_vis, bank, backend=backend, exclude_ids=ids, return_details=True)
            t_logits = t_det['logits']
        # Inverse-sqrt frequency weight normalized to mean 1
        br = bank['base_rate'].clamp(1e-3, 1.0 - 1e-3)
        fw = (1.0 / torch.sqrt(br * (1.0 - br)))
        fw = fw / fw.mean()
        kd = (F.smooth_l1_loss(det['logits'], t_logits, reduction='none') * fw[None, :]).mean()
    else:
        kd = x_miss.new_tensor(0.0)

    return loss_cls + plan['recon_weight'] * loss_recon + plan['anchor_weight'] * loss_anchor + plan['kd_weight'] * kd


@torch.no_grad()
def predict_s3x(net, backend, bank, split_d, lookup, device):
    net.eval()
    n = len(split_d['labels'])
    cores = []
    for c in FIX6:
        flag = MODE_MASKS[c][None].to(device)
        j = int(mask_code(flag))
        chunks = []
        for ids in torch.arange(n).split(256):
            ids_d = ids.to(device)
            m = flag.expand(len(ids), -1)
            x = torch.where(m[..., None, None], split_d['features'][ids].to(device), split_d['zero'][ids].to(device))
            net.lookup = (lookup[0][j, ids_d], lookup[1][j, ids_d])
            chunks.append(net(x, m, bank, backend=backend))
            net.lookup = None
        cores.append(torch.cat(chunks, dim=0))
    return torch.stack(cores, dim=0).cpu().numpy()  # [6, N, L]


def train_s3x_3seed(make_net_fn, backend, train_d, valid_d, bank, out_dir: Path, device,
                    seeds=(1, 2, 3), plan=PLAN):
    out_dir.mkdir(parents=True, exist_ok=True)
    y_val = valid_d['labels'].numpy().astype(int)
    val_mask = sample_u2_masks(len(y_val), np.random.default_rng(4119), 'cpu')
    sel_cond = np.array([(val_mask == MODE_MASKS[c]).all(1).numpy() for c in FIX6])
    mm_any = sel_cond.any(0)

    n_tr = len(train_d['labels'])
    tr_f_dev = train_d['features'].to(device)
    tr_z_dev = train_d['zero'].to(device)
    tr_y_dev = train_d['labels'].float().to(device)

    val_cores = []
    param_count = None
    for seed in seeds:
        pt_path = out_dir / f's{seed}.pt'
        va_npz = out_dir / f's{seed}_valid.npz'
        if pt_path.is_file() and va_npz.is_file():
            z = np.load(va_npz)
            val_cores.append(z['core'])
            if param_count is None:
                net_tmp = make_net_fn()
                param_count = sum(p.numel() for p in net_tmp.parameters())
            continue

        t0 = time.time()
        set_seed(seed)
        net = make_net_fn().to(device)
        net.align_cross_base_from_train(train_d['features'])
        param_count = sum(p.numel() for p in net.parameters())

        dst_pref = net.downstream_prefixes()
        cb_d, cb_nd, ot_d, ot_nd, dst_d, dst_nd = [], [], [], [], [], []
        for name, p in net.named_parameters():
            no_wd = (p.ndim < 2) or ('norm' in name) or name.endswith('.bias')
            if name.startswith(dst_pref):
                (dst_nd if no_wd else dst_d).append(p)
            elif name.startswith('cross_base.'):
                (cb_nd if no_wd else cb_d).append(p)
            else:
                (ot_nd if no_wd else ot_d).append(p)

        opt = torch.optim.AdamW([
            {'params': ot_d, 'lr': plan['warmup_alpha_lr'], 'weight_decay': plan['weight_decay'], 'tag': 'ot'},
            {'params': ot_nd, 'lr': plan['warmup_alpha_lr'], 'weight_decay': 0.0, 'tag': 'ot'},
            {'params': cb_d, 'lr': plan['warmup_alpha_lr'] * plan['cross_base_lr_scale'], 'weight_decay': plan['weight_decay'], 'tag': 'cb'},
            {'params': cb_nd, 'lr': plan['warmup_alpha_lr'] * plan['cross_base_lr_scale'], 'weight_decay': 0.0, 'tag': 'cb'},
            {'params': dst_d, 'lr': 0.0, 'weight_decay': plan['beta_weight_decay'], 'tag': 'dst'},
            {'params': dst_nd, 'lr': 0.0, 'weight_decay': 0.0, 'tag': 'dst'},
        ])

        rng = np.random.default_rng(seed * 1009 + 17)
        gen = torch.Generator().manual_seed(seed)
        ema_net = None
        best_ep, best_score, best_state, best_va = -1, -1.0, None, None
        total, warm = plan['epochs'], plan['warmup_epochs']

        for epoch in range(1, total + 1):
            warmup = epoch <= warm
            if epoch == warm + 1 and ema_net is None:
                ema_net = deepcopy(net).eval().requires_grad_(False)
            net.set_stage_trainable(not warmup)
            if warmup:
                a_lr, b_lr = plan['warmup_alpha_lr'], 0.0
            else:
                prog = (epoch - warm - 1) / max(1, total - warm - 1)
                cos = 0.5 * (1.0 + math.cos(math.pi * prog))
                a_lr = plan['min_alpha_lr'] + (plan['joint_alpha_lr'] - plan['min_alpha_lr']) * cos
                b_lr = plan['min_beta_lr'] + (plan['beta_lr'] - plan['min_beta_lr']) * cos
            for g in opt.param_groups:
                g['lr'] = a_lr if g['tag'] == 'ot' else (a_lr * plan['cross_base_lr_scale'] if g['tag'] == 'cb' else b_lr)

            net.train()
            perm = torch.randperm(n_tr, generator=gen)
            for ids in perm.split(plan['batch_size']):
                ids_d = ids.to(device)
                mask = sample_u2_masks(len(ids), rng, device=device)
                x_full = tr_f_dev[ids_d]
                x_miss = torch.where(mask[..., None, None], x_full, tr_z_dev[ids_d])
                y_b = tr_y_dev[ids_d]
                opt.zero_grad(set_to_none=True)
                loss = compute_s3x_loss(net, ema_net, backend, x_miss, x_full, mask, y_b, ids_d, bank,
                                        plan=plan, stage2=(not warmup))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), plan['grad_clip'])
                opt.step()
                if ema_net is not None:
                    with torch.no_grad():
                        d = plan['ema_decay']
                        for pe, pn in zip(ema_net.parameters(), net.parameters()):
                            pe.mul_(d).add_(pn, alpha=1.0 - d)

            # Validation selection (exact 0.50*mixed_missing_micro + 0.40*fix6_micro + 0.10*fix6_macro)
            va_p = predict_s3x(net, backend, bank, valid_d, bank['va_lookup'], device)
            f6_mi = np.mean([f1_score(y_val, va_p[c] > plan['threshold'], average='micro', zero_division=0) * 100 for c in range(6)])
            f6_ma = np.mean([f1_score(y_val, va_p[c] > plan['threshold'], average='macro', zero_division=0) * 100 for c in range(6)])
            mm_p = np.zeros_like(va_p[0])
            for c in range(6):
                mm_p[sel_cond[c]] = va_p[c][sel_cond[c]]
            mm_mi = f1_score(y_val[mm_any], mm_p[mm_any] > plan['threshold'], average='micro', zero_division=0) * 100
            score = 0.50 * mm_mi + 0.40 * f6_mi + 0.10 * f6_ma
            if score > best_score:
                best_score, best_ep = score, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                best_va = va_p

        torch.save(best_state, pt_path)
        np.savez_compressed(va_npz, core=best_va.astype(np.float32), prior=bank['va_knn'].astype(np.float32))
        val_cores.append(best_va)
        print(f'  [{out_dir.name}] seed={seed} params={param_count:,} best_ep={best_ep} val_sel={best_score:.3f} ({time.time()-t0:.1f}s)', flush=True)

    return np.stack(val_cores, axis=0), param_count


# =====================================================================
# M3: CleanCtxHead (64-dimensional variant, zero added attention)
# =====================================================================
class CleanCtxHead(nn.Module):
    def __init__(self, dims, num_classes, hidden=64, drop=0.2):
        super().__init__()
        self.num_classes = num_classes
        self.proj = nn.ModuleList([nn.Sequential(nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.GELU()) for d in dims])
        self.enc = nn.Sequential(
            nn.Linear(hidden * 3 + 3, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
        )
        self.local_head = nn.Linear(hidden, num_classes)
        self.ctx_mlp = nn.Sequential(
            nn.Linear(hidden * 2 + num_classes + 4, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop),
            nn.Linear(hidden, num_classes),
        )
        self.gate = nn.Parameter(torch.zeros(num_classes))

    def encode(self, x_list, mask):
        parts = [self.proj[m](x_list[m]) * mask[:, m:m + 1] for m in range(3)]
        h = self.enc(torch.cat(parts + [mask], dim=-1))
        return h, self.local_head(h)

    def forward(self, x_list, mask, nb_x_lists, nb_valid):
        # x_list: 3 tensors [B, d_m]; mask: [B, 3] float; nb_x_lists: 3 tensors [B, K, d_m]; nb_valid: [B, K] float
        h, s_loc = self.encode(x_list, mask)
        B, K = nb_valid.shape
        m_exp = mask[:, None, :].expand(B, K, 3).reshape(B * K, 3)
        nb_flat = [t.reshape(B * K, -1) for t in nb_x_lists]
        h_nb, s_nb = self.encode(nb_flat, m_exp)
        h_nb = h_nb.view(B, K, -1)
        s_nb = s_nb.view(B, K, self.num_classes)
        denom = nb_valid.sum(dim=1, keepdim=True).clamp_min(1.0)
        has_nb = (nb_valid.sum(dim=1, keepdim=True) > 0).float()
        w = (nb_valid / denom)[..., None]
        h_bar = (h_nb * w).sum(dim=1)
        s_bar = (s_nb * w).sum(dim=1)
        ctx_in = torch.cat([h, h_bar, s_bar, mask, has_nb], dim=-1)
        delta = self.ctx_mlp(ctx_in) * has_nb
        return s_loc + self.gate[None, :] * delta


def build_causal_neighbors(groups, starts=None, ends=None, max_k=2):
    """Build strictly non-overlapping past-only neighbor indices [N, max_k] and valid mask [N, max_k]."""
    n = len(groups)
    nb_idx = np.zeros((n, max_k), dtype=np.int64)
    nb_val = np.zeros((n, max_k), dtype=np.float32)
    by_g = {}
    for i, g in enumerate(groups):
        by_g.setdefault(g, []).append(i)
    for g, idxs in by_g.items():
        if starts is not None and ends is not None:
            idxs = sorted(idxs, key=lambda i: (float(starts[i]), float(ends[i]), i))
        for pos, i in enumerate(idxs):
            cands = []
            for j in reversed(idxs[:pos]):
                if starts is not None and ends is not None:
                    if float(ends[j]) <= float(starts[i]) + 1e-6:
                        cands.append(j)
                else:
                    cands.append(j)
                if len(cands) >= max_k:
                    break
            for slot, j in enumerate(cands):
                nb_idx[i, slot] = j
                nb_val[i, slot] = 1.0
    return nb_idx, nb_val


def train_clean_m3_3seed(tr_raw, va_raw, te_raw, out_dir: Path, device, seeds=(1, 2, 3), epochs=20):
    """Train CleanCtxHead (3 seeds, pure BCE, zero-text-leakage verified).
    tr_raw/va_raw/te_raw: dicts with T, A, V [N, d_m], y [N, L], nb_idx [N, K], nb_val [N, K].
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    # Standardize T, A, V using train stats
    means = {m: tr_raw[m].mean(axis=0, keepdims=True).astype(np.float32) for m in 'TAV'}
    stds = {m: tr_raw[m].std(axis=0, keepdims=True).clip(1e-6).astype(np.float32) for m in 'TAV'}

    def prep(d):
        return dict(
            X=[torch.tensor((d[m] - means[m]) / stds[m], dtype=torch.float32, device=device) for m in 'TAV'],
            y=torch.tensor(d['y'], dtype=torch.float32, device=device),
            nb_idx=torch.tensor(d['nb_idx'], dtype=torch.long, device=device),
            nb_val=torch.tensor(d['nb_val'], dtype=torch.float32, device=device),
        )

    tr = prep(tr_raw)
    va = prep(va_raw)
    te = prep(te_raw)
    dims = [t.shape[1] for t in tr['X']]
    L = tr['y'].shape[1]

    @torch.no_grad()
    def eval_split(net, sp):
        net.eval()
        n = len(sp['y'])
        out = []
        for c in FIX6:
            m = MODE_MASKS[c].float().to(device)[None].expand(n, 3)
            chunks = []
            for ids in torch.arange(n, device=device).split(512):
                x_b = [t[ids] for t in sp['X']]
                nb_i = sp['nb_idx'][ids]
                nb_x = [t[nb_i] for t in sp['X']]
                logits = net(x_b, m[ids], nb_x, sp['nb_val'][ids])
                chunks.append(torch.sigmoid(logits))
            out.append(torch.cat(chunks, dim=0))
        return torch.stack(out, dim=0).cpu().numpy()  # [6, N, L]

    va_all, te_all = [], []
    for seed in seeds:
        pt = out_dir / f'Clean_Causal{seed}.pt'
        va_f = out_dir / f'Clean_Causal{seed}_valid.npz'
        te_f = out_dir / f'Clean_Causal{seed}_test.npz'
        if pt.is_file() and va_f.is_file() and te_f.is_file():
            va_all.append(np.load(va_f)['p'][:6])
            te_all.append(np.load(te_f)['p'][:6])
            continue

        set_seed(seed)
        net = CleanCtxHead(dims, L).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        rng = np.random.default_rng(seed * 997 + 13)
        gen = torch.Generator().manual_seed(seed)
        best_loss, best_state = float('inf'), None
        n_tr = len(tr['y'])

        for ep in range(1, epochs + 1):
            net.train()
            perm = torch.randperm(n_tr, generator=gen).to(device)
            for ids in perm.split(128):
                m = sample_u2_masks(len(ids), rng, device=device).float()
                x_b = [t[ids] for t in tr['X']]
                nb_i = tr['nb_idx'][ids]
                nb_x = [t[nb_i] for t in tr['X']]
                opt.zero_grad(set_to_none=True)
                logits = net(x_b, m, nb_x, tr['nb_val'][ids])
                loss = F.binary_cross_entropy_with_logits(logits, tr['y'][ids])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()

            # Val BCE across 6 missing conditions
            va_p = eval_split(net, va)
            va_p_c = np.clip(va_p, 1e-6, 1.0 - 1e-6)
            yy = va_raw['y'][None, :, :]
            vloss = float(-np.mean(yy * np.log(va_p_c) + (1.0 - yy) * np.log(1.0 - va_p_c)))
            if vloss < best_loss:
                best_loss = vloss
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        net.load_state_dict(best_state)
        # Zero-text-leakage assertion on AV, A, V
        with torch.no_grad():
            net.eval()
            va_zero_t = dict(va, X=[torch.randn_like(va['X'][0]) * 50.0, va['X'][1], va['X'][2]])
            p1 = eval_split(net, va)
            p2 = eval_split(net, va_zero_t)
            for ci in (2, 4, 5):  # AV, A, V
                diff = float(np.max(np.abs(p1[ci] - p2[ci])))
                assert diff == 0.0, f'Text leakage detected in M3! cond={FIX6[ci]} diff={diff}'
        torch.save(best_state, pt)
        np.savez_compressed(va_f, p=p1.astype(np.float32))
        p_te = eval_split(net, te)
        np.savez_compressed(te_f, p=p_te.astype(np.float32))
        va_all.append(p1)
        te_all.append(p_te)

    return np.stack(va_all, axis=0), np.stack(te_all, axis=0)


# =====================================================================
# M4: Validation-only Q0 Calibration, LOCK.json, Single-Pass Test & Bootstrap
# =====================================================================
def np_logit(x):
    x = np.asarray(x, dtype=np.float64).clip(1e-7, 1.0 - 1e-7)
    return np.log(x / (1.0 - x))


def rank_topk(score, k):
    return (-score).argsort(axis=-1, kind='stable').argsort(axis=-1) < k[..., None]


def calc_metrics(b, y, p_for_map=None):
    """b: [S, 6, N, L] bool; y: [N, L] int/float."""
    b = np.asarray(b, dtype=bool)
    y = np.asarray(y, dtype=np.int64)
    tp = (b & (y == 1)).sum(axis=-2)  # [S, 6, L]
    den = b.sum(axis=-2) + y.sum(axis=0)  # [S, 6, L]
    k = b.sum(axis=-1)  # [S, 6, N]
    t = (b & (y == 1)).sum(axis=-1)  # [S, 6, N]
    n = y.sum(axis=-1)  # [N]
    pp = t * (t - 1) / 2.0
    total_true_pairs = max(1.0, float((n * (n - 1) / 2.0).sum()))
    multi_mask = n >= 2
    res = dict(
        Micro=float((200.0 * tp.sum(axis=-1) / np.clip(den.sum(axis=-1), 1, None)).mean()),
        Macro=float((200.0 * tp / np.clip(den, 1, None)).mean()),
        Multi=float((200.0 * t[..., multi_mask] / np.clip((k + n)[..., multi_mask], 1, None)).mean()) if multi_mask.any() else 0.0,
        FP=float((k - t).sum(axis=-1).mean()),
        FalsePairs=float((k * (k - 1) / 2.0 - pp).sum(axis=-1).mean()),
        TruePairs=float(pp.sum(axis=-1).mean()),
        CoRec=float(100.0 * pp.sum(axis=-1).mean() / total_true_pairs),
        NT_Co=float(100.0 * pp[:, [2, 4, 5]].sum(axis=-1).mean() / total_true_pairs),
    )
    if p_for_map is not None:
        aps = []
        for s in range(p_for_map.shape[0]):
            for c in range(6):
                aps.append(average_precision_score(y, p_for_map[s, c], average='macro') * 100.0)
        res['mAP'] = float(np.mean(aps))
    return res


def fit_q0_config(val_core, val_knn, val_m3, val_y, train_y, has_m3=True):
    """Validation-only calibration (exact slim_v2/calibrate.py recipe)."""
    S, C, N, L = val_core.shape
    assert C == 6
    prior = np_logit(np.asarray(train_y, dtype=np.float64).mean(axis=0))

    # 1. Fit per-seed (lam_1, lam_2) for missing-1 (TA,TV,AV) and missing-2 (T,A,V)
    lam = []
    for s in range(S):
        row = []
        for start in (0, 3):
            a = val_core[s, start:start + 3].reshape(-1, L)
            b = val_knn[start:start + 3].reshape(-1, L)
            yy = np.tile(val_y, (3, 1))
            best_l, best_ap = 0.0, -1.0
            for i in range(19):  # 0.00 to 0.36 step 0.02
                lv = i / 50.0
                q = (1.0 - lv) * a + lv * b
                ap = average_precision_score(yy, q, average='micro') + average_precision_score(yy, q, average='macro')
                if ap > best_ap:
                    best_ap, best_l = ap, lv
            row.append(best_l)
        lam.append(row)

    lam_arr = np.repeat(np.array(lam, dtype=np.float32), 3, axis=1)[:, :, None, None]  # [S, 6, 1, 1]
    base_p = val_core * (1.0 - lam_arr) + val_knn[None] * lam_arr  # [S, 6, N, L]

    # 2. Fit per-seed scalar fusion w on single + pairwise co-occurrence BCE
    if has_m3 and val_m3 is not None:
        ii, jj = np.triu_indices(L, 1)
        def bce(x, y):
            x = np.clip(x.astype(np.float64), 1e-6, 1.0 - 1e-6)
            return float(-np.where(y, np.log(x), np.log1p(-x)).mean())
        def obj(p):
            return bce(p, val_y) + bce(p[..., ii] * p[..., jj], val_y[:, ii] * val_y[:, jj])
        w_list = [min([i / 20.0 for i in range(21)], key=lambda w: obj((1.0 - w) * base_p[s] + w * val_m3[s])) for s in range(S)]
    else:
        w_list = [0.0] * S

    w_arr = np.array(w_list, dtype=np.float32)[:, None, None, None]
    fused_p = base_p * (1.0 - w_arr) + (val_m3 * w_arr if (has_m3 and val_m3 is not None) else 0.0)

    # 3. Fit Q0 per-condition thresholds matching base_p > 0.25 count on valid
    flat = np.sort(fused_p.reshape(S, 6, -1).astype(np.float64), axis=-1)
    kk = (base_p > 0.25).sum(axis=(-1, -2))  # [S, 6]
    kk = np.clip(kk, 1, flat.shape[-1] - 1)
    ii_s, jj_c = np.indices((S, 6))
    cuts = (flat[ii_s, jj_c, -kk] + flat[ii_s, jj_c, -kk - 1]) / 2.0  # [S, 6]
    b_q0 = fused_p > cuts[:, :, None, None]
    k_q0 = b_q0.sum(axis=-1)
    val_q0 = calc_metrics(b_q0, val_y)

    # 4. Fit M4b alpha in [0, 0.50] step 0.01 maximizing val Macro subject to val Micro drop <= 0.10
    logits_v = np_logit(fused_p)
    best_alpha, best_macro = 0.0, val_q0['Macro']
    for ai in range(51):
        a = ai / 100.0
        bc = rank_topk(logits_v - a * prior, k_q0)
        m = calc_metrics(bc, val_y)
        if m['Micro'] >= val_q0['Micro'] - 0.10 and m['Macro'] > best_macro:
            best_macro, best_alpha = m['Macro'], a

    return dict(
        lam=lam,
        w=w_list,
        cuts=cuts.tolist(),
        alpha=best_alpha,
        prior=prior.tolist(),
        has_m3=bool(has_m3 and val_m3 is not None),
        val_q0=val_q0,
    )


def apply_q0_config(core, knn, m3, cfg):
    lam_arr = np.repeat(np.array(cfg['lam'], dtype=np.float32), 3, axis=1)[:, :, None, None]
    base_p = core * (1.0 - lam_arr) + knn[None] * lam_arr
    w_arr = np.array(cfg['w'], dtype=np.float32)[:, None, None, None]
    fused_p = base_p * (1.0 - w_arr) + (m3 * w_arr if (cfg['has_m3'] and m3 is not None) else 0.0)
    cuts = np.array(cfg['cuts'], dtype=np.float64)[:, :, None, None]
    prior = np.array(cfg['prior'], dtype=np.float64)
    b_a = base_p > 0.25
    b_q0b = fused_p > cuts
    k_q0 = b_q0b.sum(axis=-1)
    adj = np_logit(fused_p) - cfg['alpha'] * prior
    b_q0c = rank_topk(adj, k_q0)
    assert np.array_equal(k_q0, b_q0c.sum(axis=-1)), 'M4b count preservation violated!'
    return dict(A=b_a, Q0B=b_q0b, Q0C=b_q0c, base_p=base_p, fused_p=fused_p)


def group_bootstrap_ci(b_new, b_ref, y, groups, n_boot=2000, seed=126):
    """2,000-resample group-paired Bootstrap 95% CI for delta (b_new - b_ref)."""
    y = np.asarray(y, dtype=np.int64)
    if groups is None:
        groups = np.arange(len(y))
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    n_g = int(inv.max()) + 1

    # Broadcast ref if single-seed [1, 6, N, L] vs [S, 6, N, L]
    if b_ref.shape[0] == 1 and b_new.shape[0] > 1:
        b_ref = np.broadcast_to(b_ref, b_new.shape)

    # Pre-aggregate sufficient statistics per group for ultra-fast vectorized bootstrap!
    S, C, N, L = b_new.shape
    def group_stats(b):
        # tp_g: [n_g, S, 6, L], pred_g: [n_g, S, 6, L], fp_pair_g: [n_g, S, 6], tp_pair_g: [n_g, S, 6]
        tp = (b & (y == 1)).astype(np.float64)
        pred = b.astype(np.float64)
        k = b.sum(axis=-1).astype(np.float64)
        t = (b & (y == 1)).sum(axis=-1).astype(np.float64)
        pp = t * (t - 1.0) / 2.0
        fpp = k * (k - 1.0) / 2.0 - pp
        G = np.zeros((n_g, N), dtype=np.float64)
        G[inv, np.arange(N)] = 1.0
        tp_g = np.einsum('gn,scln->gscl', G, tp.transpose(0, 1, 3, 2))
        pred_g = np.einsum('gn,scln->gscl', G, pred.transpose(0, 1, 3, 2))
        pp_g = np.einsum('gn,scn->gsc', G, pp)
        fpp_g = np.einsum('gn,scn->gsc', G, fpp)
        return tp_g, pred_g, pp_g, fpp_g

    G = np.zeros((n_g, N), dtype=np.float64)
    G[inv, np.arange(N)] = 1.0
    y_g = G @ y.astype(np.float64)  # [n_g, L]
    n_true = y.sum(axis=-1)
    true_pairs_g = G @ (n_true * (n_true - 1.0) / 2.0)  # [n_g]

    s_new = group_stats(b_new)
    s_ref = group_stats(b_ref)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_g, size=(n_boot, n_g))  # [B, n_g]
    w_g = np.zeros((n_boot, n_g), dtype=np.float64)
    for bi in range(n_boot):
        np.add.at(w_g[bi], idx[bi], 1.0)

    def boot_metrics(stats):
        tp_g, pred_g, pp_g, fpp_g = stats
        tp = np.einsum('bg,gscl->bscl', w_g, tp_g)
        pred = np.einsum('bg,gscl->bscl', w_g, pred_g)
        yg = (w_g @ y_g)[:, None, None, :]  # [B, 1, 1, L]
        den = pred + yg
        micro = (200.0 * tp.sum(axis=-1) / np.clip(den.sum(axis=-1), 1.0, None)).mean(axis=(1, 2))
        macro = (200.0 * tp / np.clip(den, 1.0, None)).mean(axis=(1, 2, 3))
        fpp = np.einsum('bg,gsc->bsc', w_g, fpp_g).mean(axis=(1, 2))
        tp_pair = np.einsum('bg,gsc->bsc', w_g, pp_g).mean(axis=(1, 2))
        tot_p = np.clip(w_g @ true_pairs_g, 1.0, None)
        corec = 100.0 * tp_pair / tot_p
        return dict(Micro=micro, Macro=macro, FalsePairs=fpp, CoRec=corec)

    m_new = boot_metrics(s_new)
    m_ref = boot_metrics(s_ref)
    out = {}
    for k_name in ('Micro', 'Macro', 'FalsePairs', 'CoRec'):
        diff = m_new[k_name] - m_ref[k_name]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        pt = float(calc_metrics(b_new, y)[k_name] - calc_metrics(b_ref, y)[k_name])
        out[k_name] = dict(delta=pt, lo=float(lo), hi=float(hi), sig=bool((lo > 0) or (hi < 0)))
    return out
