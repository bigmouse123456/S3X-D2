"""Bonus: Mechanism diagnosis for A/TAILOR & M/TAILOR (why mAP rises while Macro-F1 drops vs C0+M2+M3)."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score

ROOT = Path('/home/lyz/CARAT_research_20261213')
OUT = ROOT / 'icml_rebuttal_suite/v5_tailor_diagnosis'
OUT.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(ROOT / 's3x_all_matrix_audit/nine'), str(ROOT / 's3x_all_matrix_audit')]
import verify as vf, stats as st

fair_cfgs = json.loads((vf.O / 'fair_configs.json').read_text())
MO_EMO = ['Happy', 'Sad', 'Anger', 'Surprise', 'Disgust', 'Fear']
M3_EMO = ['Happy', 'Neutral', 'Sad', 'Disgust', 'Anger', 'Fear', 'Surprise']

rows = []
for idx, k, ds, names in [
    (5, 'mosei768_aligned_tailor', 'mo', MO_EMO),
    (8, 'm3ed_tailor', 'utt', M3_EMO),
]:
    y_te = np.load(ROOT / f'{ds}_test.npz')['y'].astype(int)
    s3_te = vf.dat(k, 'test')
    p_c0 = np.load((vf.A if k == vf.ak else vf.T / ds) / 'U2_test.npz')['p'][:6][None]
    c0_te = (np.repeat(p_c0, 3, axis=0), np.zeros_like(p_c0).repeat(3, axis=0), s3_te[2])

    b_full, p_full = st.decode(s3_te, vf.read(vf.O / (k + '.json'))['refit'])['Q0C']
    b_ctrl, p_ctrl = st.decode(c0_te, fair_cfgs[k]['C0+M3+M4'])['Q0C']

    k_full = float(b_full.sum(-1).mean())
    k_ctrl = float(b_ctrl.sum(-1).mean())
    print(f'=== {k}: meanK ctrl={k_ctrl:.4f} -> full={k_full:.4f} (delta={k_full-k_ctrl:+.4f}) ===')
    for l, emo in enumerate(names):
        def cls_stat(b, p):
            tp = (b[..., l] & (y_te[None, None, :, l] == 1)).sum(-1)
            fp = (b[..., l] & (y_te[None, None, :, l] == 0)).sum(-1)
            fn = ((~b[..., l]) & (y_te[None, None, :, l] == 1)).sum(-1)
            f1 = (200.0 * tp / np.maximum(2 * tp + fp + fn, 1)).mean()
            rec = (100.0 * tp / np.maximum(tp + fn, 1)).mean()
            prec = (100.0 * tp / np.maximum(tp + fp, 1)).mean()
            ap = np.mean([100.0 * average_precision_score(y_te[:, l], p[s, c, :, l]) for s in range(3) for c in range(6)])
            n_pred = float(b[..., l].sum(-1).mean())
            return f1, prec, rec, ap, n_pred
        f1_c, pr_c, re_c, ap_c, np_c = cls_stat(b_ctrl, p_ctrl)
        f1_f, pr_f, re_f, ap_f, np_f = cls_stat(b_full, p_full)
        print(f'  {emo:9s} | dAP={ap_f-ap_c:+.3f} | dF1={f1_f-f1_c:+.3f} | dRec={re_f-re_c:+.2f} | dPrec={pr_f-pr_c:+.2f} | nPred: {np_c:.1f}->{np_f:.1f} ({np_f-np_c:+.1f})')
        rows.append(dict(
            cell=k, emotion=emo, meanK_ctrl=round(k_ctrl, 4), meanK_full=round(k_full, 4),
            AP_ctrl=round(ap_c, 3), AP_full=round(ap_f, 3), dAP=round(ap_f - ap_c, 3),
            F1_ctrl=round(f1_c, 3), F1_full=round(f1_f, 3), dF1=round(f1_f - f1_c, 3),
            nPred_ctrl=round(np_c, 1), nPred_full=round(np_f, 1), dnPred=round(np_f - np_c, 1),
        ))

with (OUT / 'tailor_map_vs_macro_diagnosis.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
