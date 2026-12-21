import os as _os
from pathlib import Path as _Path
_WORKSPACE = _Path(_os.environ.get('S3X_WORKSPACE', _Path(__file__).resolve().parents[2])).expanduser().resolve()
import ast
import csv
import hashlib
import json
import math
import sys
import time
import types
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'selective'))
sys.path.insert(0, str(ROOT / 'selective/selfdistill'))
sys.path.insert(0, str(_WORKSPACE / 'CARAT_experiments/mmsa_bert768_u2_20261203_run1'))
sys.path.insert(0, str(_WORKSPACE / 'CARAT_experiments/lddu_m3ed_u2_3seed_20261206_run1'))

from common import conds, load, masks, store
from kernel import cca, retrieval
sys.path.insert(0, str(ROOT / 's3x_all_matrix'))
import backbones as R
M = R

OUT = ROOT / 'context_backbone'
DATA_MO = ROOT / 'selective/backbone'
LABEL_CSV = Path(str(_WORKSPACE / 'LDDU/dataset/dataset1/label.csv'))
EMOTION_DICT = {4: 0, 5: 1, 6: 2, 7: 3, 8: 4, 9: 5}
BENCHMARKS = ['mo_carat', 'mo_lddu', 'm3_lddu']
ARMS = ['B0_native', 'B1_static_ctx', 'B2_static_ctx_ret', 'B3_e7', 'B4_m2']
EPOCHS = 5
LR_BB_MAX, LR_BB_MIN = 2e-5, 2e-6
LR_HEAD_MAX, LR_HEAD_MIN = 5e-4, 5e-5

torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32 = False


def aligned_forward(self, t, tm, v, vm, a, am):
    if v.shape[1] > 60:
        v, _ = self.v2t_ctc(v)
        a, _ = self.a2t_ctc(a)
    return type(self).get_text_visual_audio_output(self, t, tm, v, vm, a, am)


def build_backbone(bench):
    if bench == 'mo_carat':
        net = R.build_carat_768(False, 'cuda')[0]
        net.load_state_dict(torch.load(R.ROOT / 'unaligned/checkpoints/carat_c0_u2.pt', map_location='cpu', weights_only=True))
        @torch.no_grad()
        def update(pos, neg, f, y, observed=None):
            assert observed is None
            for flag, p in [(1, pos), (0, neg)]:
                z = (y == flag).float()
                remaining = z.sum(0) - z.cumsum(0)
                coeff = (1 - net.proto_m) * z * torch.pow(net.proto_m, remaining)
                p.mul_(torch.pow(net.proto_m, z.sum(0))[:, None]).add_((coeff[..., None] * f).sum(0))
        net.update_protos = update
        return net, 1536, 6
    elif bench == 'mo_lddu':
        net = R.build_lddu_768(False, 'cuda')
        net.load_state_dict(torch.load(R.ROOT / 'unaligned/checkpoints/lddu_u2_rm.pt', map_location='cpu', weights_only=True))
        net.get_text_visual_audio_output = types.MethodType(aligned_forward, net)
        return net, 768, 6
    elif bench == 'm3_lddu':
        net = M.build_lddu_m3ed('cuda')
        net.load_state_dict(torch.load(ROOT / 'selective/m3/lddu/native17.pt', map_location='cpu', weights_only=True))
        return net, 768, 7
    else:
        raise ValueError(bench)
