"""Unified Parallel M2 Architectures & Multi-Emotion Auxiliary Losses for Phase 2.

Covers:
  - FlexibleParallelM2: generalizes UnifiedCtxHeadMultiDim with single-factor ablation toggles:
      hidden (128 vs 64), use_prior (True/False), use_diff (True/False), zero_hist (False/True).
  - Exact Part C loss functions (B1..B6), all training-only (zero extra inference params/thresholds).
"""
import torch
from torch import nn
from torch.nn import functional as F


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class FlexibleParallelM2(nn.Module):
    """Exact UnifiedCtxHeadMultiDim when hidden=128, use_prior=True, use_diff=True, zero_hist=False."""

    def __init__(self, dims, num_classes: int, y_tr_prior: torch.Tensor,
                 hidden: int = 128, use_prior: bool = True,
                 use_diff: bool = True, zero_hist: bool = False):
        super().__init__()
        self.dims = tuple(dims)
        self.num_classes = num_classes
        self.hidden = hidden
        self.use_prior = use_prior
        self.use_diff = use_diff
        self.zero_hist = zero_hist

        self.proj = nn.ModuleList([
            nn.Sequential(nn.Dropout(0.3), nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.GELU())
            for d in self.dims
        ])
        self.enc = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(hidden * 3 + 3, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.25)
        )
        self.local_u = nn.Linear(hidden, num_classes)
        self.register_buffer('prior_logit', torch.logit(y_tr_prior.float().clamp(1e-4, 1.0 - 1e-4)))
        ctx_h = max(32, hidden // 2)
        self.ctx_delta = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(hidden * 2 + num_classes * 2 + 4, ctx_h),
            nn.LayerNorm(ctx_h),
            nn.GELU(),
            nn.Linear(ctx_h, num_classes),
        )
        self.gate = nn.Parameter(torch.zeros(num_classes))

    def encode(self, x_list, m: torch.Tensor) -> torch.Tensor:
        f = torch.cat([self.proj[i](x_list[i]) * m[:, i:i + 1] for i in range(3)] + [m], dim=1)
        return self.enc(f)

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
        if self.use_diff and (not self.zero_hist):
            delta = (s_past - s_curr) + 0.5 * mlp_out
        else:
            delta = 0.5 * mlp_out
        return s_curr + self.gate[None, :] * has_ctx * delta


def compute_multi_positive_ranking_loss(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """B4/B5: Only on samples with K_true >= 2 AND at least one negative label.
    Per-sample normalized: mean_{p in P_i, n in N_i} softplus(z_n - z_p), then averaged over valid samples.
    Empty batch -> 0.0 * logits.sum().
    """
    B, L = logits.shape
    z = logits.clamp(-15.0, 15.0)
    k_pos = y.sum(dim=-1)
    valid = (k_pos >= 2.0) & (k_pos < float(L))
    if not bool(valid.any()):
        return 0.0 * logits.sum()

    z_v = z[valid]  # [Bv, L]
    y_v = y[valid]  # [Bv, L]
    pos_m = (y_v > 0.5)  # [Bv, L]
    neg_m = ~pos_m
    pair_m = pos_m[:, :, None] & neg_m[:, None, :]  # [Bv, L, L]
    # softplus(z_neg - z_pos)
    diff = z_v[:, None, :] - z_v[:, :, None]  # [Bv, L_pos, L_neg]
    sp = F.softplus(diff) * pair_m.float()
    denom = pair_m.float().sum(dim=(1, 2)).clamp_min(1.0)
    per_sample = sp.sum(dim=(1, 2)) / denom
    return per_sample.mean()


def compute_pair_aux_bce(logits: torch.Tensor, y: torch.Tensor):
    """B3: Pair Auxiliary BCE over all L*(L-1)/2 pairs.
    Returns (loss, pos_pair_rate).
    """
    L = logits.shape[-1]
    p = torch.sigmoid(logits).clamp(1e-6, 1.0 - 1e-6)
    ii, jj = torch.triu_indices(L, L, offset=1, device=logits.device)
    p_pair = (p[:, ii] * p[:, jj]).clamp(1e-6, 1.0 - 1e-6)
    y_pair = y[:, ii] * y[:, jj]
    loss = F.binary_cross_entropy(p_pair, y_pair)
    return loss, float(y_pair.mean().item())


def compute_partC_loss(arm: str, logits: torch.Tensor, y: torch.Tensor):
    """Unified loss dispatcher for B1..B6."""
    if arm in ('B1', 'B6'):
        return F.binary_cross_entropy_with_logits(logits, y), {}
    if arm == 'B2':
        bce_i = F.binary_cross_entropy_with_logits(logits, y, reduction='none').mean(dim=-1)
        w_i = 1.0 + 0.5 * (y.sum(dim=-1) >= 2.0).float()
        return (w_i * bce_i).sum() / w_i.sum(), {}
    if arm == 'B3':
        l_bce = F.binary_cross_entropy_with_logits(logits, y)
        l_pair, pos_r = compute_pair_aux_bce(logits, y)
        return l_bce + 0.1 * l_pair, dict(pos_pair_rate=pos_r, l_bce=float(l_bce.item()), l_pair=float(l_pair.item()))
    if arm == 'B4':
        l_bce = F.binary_cross_entropy_with_logits(logits, y)
        l_rk = compute_multi_positive_ranking_loss(logits, y)
        return l_bce + 0.1 * l_rk, dict(l_bce=float(l_bce.item()), l_rk=float(l_rk.item()))
    if arm == 'B5':
        bce_i = F.binary_cross_entropy_with_logits(logits, y, reduction='none').mean(dim=-1)
        w_i = 1.0 + 0.5 * (y.sum(dim=-1) >= 2.0).float()
        l_wbce = (w_i * bce_i).sum() / w_i.sum()
        l_rk = compute_multi_positive_ranking_loss(logits, y)
        return l_wbce + 0.1 * l_rk, dict(l_wbce=float(l_wbce.item()), l_rk=float(l_rk.item()))
    raise ValueError(arm)


def val_bce_only_obj(p6: torch.Tensor, y: torch.Tensor) -> float:
    p6 = p6.clamp(1e-6, 1.0 - 1e-6)
    return float(F.binary_cross_entropy(p6, y[None].expand_as(p6)).item())


def val_bce_pair_obj(p6: torch.Tensor, y: torch.Tensor) -> float:
    p6 = p6.clamp(1e-6, 1.0 - 1e-6)
    L = p6.shape[-1]
    y_e = y[None].expand_as(p6)
    l1 = F.binary_cross_entropy(p6, y_e)
    ii, jj = torch.triu_indices(L, L, offset=1, device=p6.device)
    l2 = F.binary_cross_entropy((p6[..., ii] * p6[..., jj]).clamp(1e-6, 1.0 - 1e-6), y_e[..., ii] * y_e[..., jj])
    return float((l1 + l2).item())


def val_b6_multi_aware_obj(p6: torch.Tensor, y: torch.Tensor) -> float:
    """Pre-fixed B6 checkpoint selection objective: single-label BCE - 0.005 * MultiF1(@0.25) (lower is better)."""
    p6_c = p6.clamp(1e-6, 1.0 - 1e-6)
    l1 = float(F.binary_cross_entropy(p6_c, y[None].expand_as(p6_c)).item())
    k_true = y.sum(dim=-1)
    mm = k_true >= 2
    if bool(mm.any()):
        b = (p6[:, mm, :] > 0.25)
        ym = (y[mm, :] > 0.5)[None]
        tp = (b & ym).sum(dim=-1).float()
        kp = b.sum(dim=-1).float()
        kt = k_true[mm][None].float()
        multi_f1 = float((200.0 * tp / (kp + kt).clamp_min(1.0)).mean().item())
    else:
        multi_f1 = 0.0
    return l1 - 0.005 * multi_f1
