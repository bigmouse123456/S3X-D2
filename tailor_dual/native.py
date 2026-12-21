import os as _os
from pathlib import Path as _Path
_WORKSPACE = _Path(_os.environ.get('S3X_WORKSPACE', _Path(__file__).resolve().parents[2])).expanduser().resolve()
import argparse
from copy import deepcopy
import math
import os
import random
import sys
import time
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent
TAILOR_ROOT = Path(str(_WORKSPACE / 'TAILOR'))
REF_ROOT = Path(str(_WORKSPACE / 'CARAT_experiments')) / 'hyper_p1_u2_paper_ablation_3seed_20261129_run1'
CALIB_DIR = Path(str(_WORKSPACE / 'CARAT_experiments')) / 'calib_check_mosei_20261130_run1'
POST_DIR = Path(str(_WORKSPACE / 'CARAT_experiments')) / 'plug_posthoc_check_20261203_run1'

for p in (POST_DIR, REF_ROOT / 'source_code', TAILOR_ROOT):
    sys.path.insert(0, str(p))

from src.models.models import TAILOR
from src.models.optimization import BertAdam
from models.c0_gated_lsr import sample_gated_availability
from models.es_proto_bank_alpha import CompactSharedSemantic
from models.hyper_direct_alpha_v5b import PerLabelLinear
DS=os.environ["DS"]
L=6 if DS=="mo" else 7
assert DS in ("mo","utt")

U2_CFG = {
    'rm_probability': 0.5,
    'double_missing_conditional_probability': 0.3,
    'conditional_single_drop_TAV': [1 / 3, 1 / 3, 1 / 3],
}
CONDS = ('TAV', 'TA', 'TV', 'AV', 'T', 'A', 'V')
FIX6 = CONDS[1:]
THR = 0.25
MODE_MASKS = {
    'TAV': torch.tensor([True, True, True]),
    'TA': torch.tensor([True, True, False]),
    'TV': torch.tensor([True, False, True]),
    'AV': torch.tensor([False, True, True]),
    'T': torch.tensor([True, False, False]),
    'A': torch.tensor([False, True, False]),
    'V': torch.tensor([False, False, True]),
}

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_tailor(device):
    """Build official TAILOR matching TAILOR/train.sh."""
    cfg = SimpleNamespace(
        text_dim=768, video_dim=(35 if L==6 else 1024), audio_dim=(74 if L==6 else 342), num_classes=L, aligned=True,
        max_words=60, max_frames=60, max_sequence=60, max_label=L,
        bert_num_hidden_layers=6, visual_num_hidden_layers=4, audio_num_hidden_layers=4,
        cross_num_hidden_layers=3, decoder_num_hidden_layers=1, hidden_size=256, local_rank=0,
    )
    prev_cwd = os.getcwd()
    try:
        os.chdir(TAILOR_ROOT)
        model = TAILOR.from_pretrained(
            'bert-base', 'visual-base', 'audio-base', 'cross-base', 'decoder-base',
            task_config=cfg,
        )
    finally:
        os.chdir(prev_cwd)
    for block,dim in [(model.bert,768),(model.visual,cfg.video_dim),(model.audio,cfg.audio_dim)]:
        if block.embeddings.word_embeddings.in_features != dim:
            block.embeddings.word_embeddings=nn.Linear(dim,256)
            block.embeddings.word_embeddings.apply(model.init_weights)
    return model.to(device)


def make_tailor_optimizer(model, total_steps: int, lr: float = 5e-5, warmup: float = 0.1):
    """Official TAILOR BertAdam setup from TAILOR/train.py."""
    param_optimizer = list(model.named_parameters())
    no_decay = ['bias', 'LayerNorm.bias', 'LayerNorm.weight']
    grouped = [
        {'params': [p for n, p in param_optimizer if not any(nd in n for nd in no_decay)], 'weight_decay': 0.01},
        {'params': [p for n, p in param_optimizer if any(nd in n for nd in no_decay)], 'weight_decay': 0.0},
    ]
    return BertAdam(
        grouped, lr=lr, warmup=warmup, schedule='warmup_linear',
        t_total=total_steps, weight_decay=0.01, max_grad_norm=1.0,
    )


def tailor_decode_from_unimodal(model, t_out, v_out, a_out, t_m, v_m, a_m, lbl_in, lbl_m):
    """Run TAILOR disentanglement -> hierarchical cross fusion -> label decoder -> prob."""
    B = t_out.size(0)
    li = lbl_in.unsqueeze(0).expand(B, -1)
    lm = lbl_m.unsqueeze(0).expand(B, -1)

    p_t = model.private_feature_extractor[0](t_out)
    p_v = model.private_feature_extractor[1](v_out)
    p_a = model.private_feature_extractor[2](a_out)

    c_t = model.common_feature_extractor(t_out)
    c_v = model.common_feature_extractor(v_out)
    c_a = model.common_feature_extractor(a_out)
    c_feat = c_t + c_v + c_a
    c_mask = torch.ones_like(t_m)

    _, cross_out, cross_mask = model._get_cross_output(p_t, p_v, p_a, c_feat, t_m, v_m, a_m, c_mask)
    dec_out = model.decoder(li, cross_out, lm, cross_mask)  # [B, 6, 256]
    probs = model.cross_classifier(dec_out).view(B, L).clamp(1e-6, 1.0 - 1e-6)
    return dec_out, probs


@torch.no_grad()
def eval_tailor_split(model, dataset, mixed_mask, device):
    """Exact bit-for-bit native TAILOR predictions for all 7 fixed conditions + mixed_mask."""
    model.eval()
    loader = DataLoader(dataset, batch_size=96, shuffle=False, num_workers=0)
    lbl_in = torch.arange(L, dtype=torch.long, device=device)
    lbl_m = torch.ones(L, dtype=torch.long, device=device)

    out_conds = {c: [] for c in CONDS}
    out_mixed = []
    labels = []

    offset = 0
    for batch in loader:
        t, t_m, v, v_m, a, a_m, y = [x.to(device) for x in batch]
        B = len(t)
        # Precompute observed & zero unimodal encodings once per batch (exact equivalence)
        to, vo, ao = model.get_text_visual_audio_output(
            model.text_norm(t), t_m, model.visual_norm(v), v_m, model.audio_norm(a), a_m
        )
        tz, vz, az = model.get_text_visual_audio_output(
            model.text_norm(torch.zeros_like(t)), t_m,
            model.visual_norm(torch.zeros_like(v)), v_m,
            model.audio_norm(torch.zeros_like(a)), a_m,
        )

        for c in CONDS:
            flag = MODE_MASKS[c]
            tc = to if flag[0] else tz
            ac = ao if flag[1] else az
            vc = vo if flag[2] else vz
            _, pr = tailor_decode_from_unimodal(model, tc, vc, ac, t_m, v_m, a_m, lbl_in, lbl_m)
            out_conds[c].append(pr.cpu().numpy())

        if mixed_mask is not None:
            mm = mixed_mask[offset:offset + B].to(device)
            tm_f = torch.where(mm[:, 0, None, None], to, tz)
            am_f = torch.where(mm[:, 1, None, None], ao, az)
            vm_f = torch.where(mm[:, 2, None, None], vo, vz)
            _, pr_m = tailor_decode_from_unimodal(model, tm_f, vm_f, am_f, t_m, v_m, a_m, lbl_in, lbl_m)
            out_mixed.append(pr_m.cpu().numpy())

        labels.append(y.cpu().numpy())
        offset += B

    res = {c: np.concatenate(out_conds[c], axis=0) for c in CONDS}
    res['labels'] = np.concatenate(labels, axis=0).astype(np.float32)
    if mixed_mask is not None:
        res['mixed'] = np.concatenate(out_mixed, axis=0)
    return res


def compute_unified_val_score(ev, val_mixed_mask_np):
    yv = ev['labels']
    f6_mi = float(mean([f1_score(yv, ev[c] > THR, average='micro', zero_division=0) for c in FIX6]))
    f6_ma = float(mean([f1_score(yv, ev[c] > THR, average='macro', zero_division=0) for c in FIX6]))
    mm = ~val_mixed_mask_np.all(1)
    mix_mi = float(f1_score(yv[mm], ev['mixed'][mm] > THR, average='micro', zero_division=0))
    f_tav = float(f1_score(yv, ev['TAV'] > THR, average='micro', zero_division=0))
    unified = 0.50 * mix_mi + 0.40 * f6_mi + 0.10 * f6_ma
    return unified, f_tav, f6_mi, mix_mi


@torch.no_grad()
def extract_tailor_lwr(model, dataset, device):
    """Extract strictly-unimodal TAILOR label-wise representations [N, 3, 6, 256] in (T, A, V) order.

    For each modality m in {T, A, V}, the other two modalities are zero-filled before TAILOR's
    disentanglement + cross-fusion + label-decoder -> zero leakage across modalities, and every
    representation sits directly in TAILOR's native label-decoder manifold.
    Also extracts complete-TAV decoder representations [N, 6, 256] (used ONLY for training supervision).
    """
    model.eval()
    loader = DataLoader(dataset, batch_size=96, shuffle=False, num_workers=0)
    lbl_in = torch.arange(L, dtype=torch.long, device=device)
    lbl_m = torch.ones(L, dtype=torch.long, device=device)

    feats, zeros, full_decs, labels = [], [], [], []
    for batch in loader:
        t, t_m, v, v_m, a, a_m, y = [x.to(device) for x in batch]
        to, vo, ao = model.get_text_visual_audio_output(
            model.text_norm(t), t_m, model.visual_norm(v), v_m, model.audio_norm(a), a_m
        )
        tz, vz, az = model.get_text_visual_audio_output(
            model.text_norm(torch.zeros_like(t)), t_m,
            model.visual_norm(torch.zeros_like(v)), v_m,
            model.audio_norm(torch.zeros_like(a)), a_m,
        )
        dec_t, _ = tailor_decode_from_unimodal(model, to, vz, az, t_m, v_m, a_m, lbl_in, lbl_m)
        dec_a, _ = tailor_decode_from_unimodal(model, tz, vz, ao, t_m, v_m, a_m, lbl_in, lbl_m)
        dec_v, _ = tailor_decode_from_unimodal(model, tz, vo, az, t_m, v_m, a_m, lbl_in, lbl_m)
        dec_z, _ = tailor_decode_from_unimodal(model, tz, vz, az, t_m, v_m, a_m, lbl_in, lbl_m)
        dec_full, _ = tailor_decode_from_unimodal(model, to, vo, ao, t_m, v_m, a_m, lbl_in, lbl_m)

        feats.append(torch.stack((dec_t, dec_a, dec_v), dim=1).cpu())
        zeros.append(torch.stack((dec_z, dec_z, dec_z), dim=1).cpu())
        full_decs.append(dec_full.cpu())
        labels.append(y.cpu())

    return dict(
        features=torch.cat(feats, dim=0),
        zero=torch.cat(zeros, dim=0),
        full_dec=torch.cat(full_decs, dim=0),
        labels=torch.cat(labels, dim=0),
    )
