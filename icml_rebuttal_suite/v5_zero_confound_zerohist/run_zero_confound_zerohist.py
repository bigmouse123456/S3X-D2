"""Exp 1 (Zero-Confound): ZeroHist_SameArch using 100% BIT-IDENTICAL core.train_clean_m3_3seed & non-zero frame pooling.

Eliminates ALL preprocessing/clipping/pooling/val-BCE confounds flagged by ICML mock review:
  1. Uses exact run_aligned_tailor768_clean.py non-zero frame mean_pool for MOSEI Aligned 768-d.
  2. Calls core.train_clean_m3_3seed verbatim (no [-10,10] clip, identical standardization, identical RNG/generator,
     identical AdamW/lr/wd/epochs=20, identical val BCE formula) with CleanCtxHead monkey-patched to ZeroHistCleanCtxHead.
  3. Val-only Q0C calibration -> LOCK.json -> single-pass test + 2,000-resample grouped Bootstrap (seed=126).
"""
import csv
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/home/lyz/CARAT_research_20261213')
OUT = ROOT / 'icml_rebuttal_suite/v5_zero_confound_zerohist'
OUT.mkdir(parents=True, exist_ok=True)

sys.path[:0] = [
    str(ROOT / 'paper_final_9cell'),
    str(ROOT / 's3x_all_matrix_audit/nine'),
    str(ROOT / 's3x_all_matrix_audit'),
    str(ROOT / 's3x_all_matrix'),
]
import core as c_mod
import stats as st
import verify as vf
from run_m3ed_strict_causal import parse_m3ed_time, build_strict_m3ed_neighbors


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


OrigCleanCtxHead = c_mod.CleanCtxHead


class ZeroHistCleanCtxHead(OrigCleanCtxHead):
    """Exact same CleanCtxHead architecture & parameter count; ctx_mlp & gate active with h_bar=0, s_bar=0."""

    def forward(self, x_list, mask, nb_x_lists, nb_valid):
        h, s_loc = self.encode(x_list, mask)
        has_nb = (nb_valid.sum(dim=1, keepdim=True) > 0).float()
        h_bar = torch.zeros_like(h)
        s_bar = torch.zeros_like(s_loc)
        ctx_in = torch.cat([h, h_bar, s_bar, mask, has_nb], dim=-1)
        delta = self.ctx_mlp(ctx_in) * has_nb
        return s_loc + self.gate[None, :] * delta


def mean_pool_nonzero(arr):
    valid = (np.abs(arr).sum(axis=-1) > 0).astype(np.float32)
    denom = valid.sum(axis=-1, keepdims=True).clip(1.0)
    return (arr * valid[..., None]).sum(axis=1) / denom


def main():
    t0 = time.time()
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(1500 * (1024 ** 2) / torch.cuda.get_device_properties(0).total_memory)
    print(f'=== Exp 1: Zero-Confound ZeroHist_SameArch (device={device}) ===', flush=True)

    # 1. Load M3ED exact same way as run_m3ed_strict_causal.py
    ann = json.loads(Path('/home/lyz/datasets/M3ED/official/annotation.json').read_text())
    ann_idx = {uk: (dr, dk, oi, parse_m3ed_time(uv['StartTime']), parse_m3ed_time(uv['EndTime']))
               for dr, dlgs in ann.items() for dk, dv in dlgs.items() for oi, (uk, uv) in enumerate(dv['Dialog'].items())}
    m3_raw = {}
    for sp in ('train', 'valid', 'test'):
        d = np.load(ROOT / f'utt_{sp}.npz', allow_pickle=True)
        nb_i, nb_v, _ = build_strict_m3ed_neighbors(d['id'], ann_idx, max_k=2)
        m3_raw[sp] = dict(T=d['T'].astype(np.float32), A=d['A'].astype(np.float32), V=d['V'].astype(np.float32),
                          y=d['y'].astype(np.float32), g=d['g'], nb_idx=nb_i, nb_val=nb_v)

    # 2. Load MOSEI Aligned 768-d exact same way as run_aligned_tailor768_clean.py (NON-ZERO frame pooling!)
    with open('/home/lyz/datasets/CMU-MOSEI/mmsa_bert/Processed/aligned_50.pkl', 'rb') as f:
        apkl = pickle.load(f)
    mo_raw = {}
    for sp in ('train', 'valid', 'test'):
        mo = np.load(ROOT / f'mo_{sp}.npz', allow_pickle=True)
        d = apkl[sp]
        t = np.nan_to_num(d['text'].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        a = np.nan_to_num(d['audio'].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        v = np.nan_to_num(d['vision'].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        with open('/home/lyz/LDDU/dataset/dataset1/label.csv') as cf:
            rows_csv = [r for r in csv.DictReader(cf) if r['mode'] == sp]
        assert np.array_equal(np.array([r['video_id'] for r in rows_csv]), mo['g'])
        st_t = np.array([float(r['start_time']) for r in rows_csv], dtype=np.float64)
        en_t = np.array([float(r['end_time']) for r in rows_csv], dtype=np.float64)
        nb_i, nb_v = c_mod.build_causal_neighbors(mo['g'], st_t, en_t, max_k=2)
        mo_raw[sp] = dict(T=mean_pool_nonzero(t), A=mean_pool_nonzero(a), V=mean_pool_nonzero(v),
                          y=mo['y'].astype(np.float32), g=mo['g'], nb_idx=nb_i, nb_val=nb_v)
    del apkl

    # Monkey-patch core.CleanCtxHead -> ZeroHistCleanCtxHead and call core.train_clean_m3_3seed VERBATIM!
    c_mod.CleanCtxHead = ZeroHistCleanCtxHead
    print('  Training ZeroHist_SameArch via verbatim core.train_clean_m3_3seed on M3ED...', flush=True)
    zh_m3_va, zh_m3_te = c_mod.train_clean_m3_3seed(m3_raw['train'], m3_raw['valid'], m3_raw['test'], OUT / 'm3ed_zh', device)
    print('  Training ZeroHist_SameArch via verbatim core.train_clean_m3_3seed on MOSEI Aligned...', flush=True)
    zh_mo_va, zh_mo_te = c_mod.train_clean_m3_3seed(mo_raw['train'], mo_raw['valid'], mo_raw['test'], OUT / 'mosei_aligned_zh', device)
    c_mod.CleanCtxHead = OrigCleanCtxHead

    # Phase 1: Val-only fit & LOCK before test evaluation
    cells = [
        ('mosei768_aligned_tailor', 'mo', zh_mo_va, zh_mo_te),
        ('m3ed_carat', 'utt', zh_m3_va, zh_m3_te),
        ('m3ed_lddu', 'utt', zh_m3_va, zh_m3_te),
        ('m3ed_tailor', 'utt', zh_m3_va, zh_m3_te),
    ]
    cfgs = {}
    lock_files = {'run_zero_confound_zerohist.py': sha256(ROOT / 'icml_rebuttal_suite/v5_zero_confound_zerohist/run_zero_confound_zerohist.py')}
    for k, ds, zva, _ in cells:
        y_tr = np.load(ROOT / f'{ds}_train.npz')['y'].astype(int)
        y_va = np.load(ROOT / f'{ds}_valid.npz')['y'].astype(int)
        orig_va = vf.dat(k, 'valid')
        cfgs[k] = st.fit((orig_va[0], orig_va[1], zva), y_va, y_tr, True)
    (OUT / 'config.json').write_text(json.dumps(cfgs, indent=2))
    lock_files['config.json'] = sha256(OUT / 'config.json')
    for sub in ('m3ed_zh', 'mosei_aligned_zh'):
        for s in (1, 2, 3):
            lock_files[f'{sub}/Clean_Causal{s}.pt'] = sha256(OUT / sub / f'Clean_Causal{s}.pt')
            lock_files[f'{sub}/Clean_Causal{s}_valid.npz'] = sha256(OUT / sub / f'Clean_Causal{s}_valid.npz')
    (OUT / 'LOCK.json').write_text(json.dumps(dict(timestamp=time.strftime('%Y-%m-%d %H:%M:%S'), files=lock_files), indent=2))
    print('  LOCK.json written BEFORE test evaluation!', flush=True)

    # Phase 2: Single-pass test evaluation + 2,000-resample grouped Bootstrap
    rows = []
    for k, ds, _, zte in cells:
        y_te = np.load(ROOT / f'{ds}_test.npz')['y'].astype(int)
        grp = st.draw(np.load(ROOT / f'{ds}_test.npz')['g'], False)
        orig_te = vf.dat(k, 'test')
        orig_cfg = vf.read(vf.O / (k + '.json'))['refit']

        b_real, p_real = st.decode(orig_te, orig_cfg)['Q0C']
        b_zh, p_zh = st.decode((orig_te[0], orig_te[1], zte), cfgs[k])['Q0C']
        m_real = st.boot(b_real, p_real, y_te, grp)
        m_zh = st.boot(b_zh, p_zh, y_te, grp)
        ci = st.delta(m_real, m_zh)
        rec = dict(
            cell=k,
            Real_Micro=round(float(m_real['Micro'][0]), 3), Real_Macro=round(float(m_real['Macro'][0]), 3), Real_mAP=round(float(m_real['mAP'][0]), 3),
            ZeroHist_Micro=round(float(m_zh['Micro'][0]), 3), ZeroHist_Macro=round(float(m_zh['Macro'][0]), 3), ZeroHist_mAP=round(float(m_zh['mAP'][0]), 3),
            dMi=round(float(ci['Micro']['delta']), 3), lo_Mi=round(float(ci['Micro']['lo']), 3), hi_Mi=round(float(ci['Micro']['hi']), 3), sig_Mi=bool(ci['Micro']['sig']),
            dMa=round(float(ci['Macro']['delta']), 3), lo_Ma=round(float(ci['Macro']['lo']), 3), hi_Ma=round(float(ci['Macro']['hi']), 3), sig_Ma=bool(ci['Macro']['sig']),
            dmAP=round(float(ci['mAP']['delta']), 3), lo_mAP=round(float(ci['mAP']['lo']), 3), hi_mAP=round(float(ci['mAP']['hi']), 3), sig_mAP=bool(ci['mAP']['sig']),
        )
        rows.append(rec)
        print(
            f'  [{k:24s}] Real={rec["Real_Micro"]:.3f}/{rec["Real_Macro"]:.3f}/{rec["Real_mAP"]:.3f} | '
            f'ZeroHist={rec["ZeroHist_Micro"]:.3f}/{rec["ZeroHist_Macro"]:.3f}/{rec["ZeroHist_mAP"]:.3f} | '
            f'dMi={rec["dMi"]:+.3f}{"*" if rec["sig_Mi"] else " "} [{rec["lo_Mi"]:+.3f},{rec["hi_Mi"]:+.3f}] | '
            f'dMa={rec["dMa"]:+.3f}{"*" if rec["sig_Ma"] else " "} | '
            f'dmAP={rec["dmAP"]:+.3f}{"*" if rec["sig_mAP"] else " "} [{rec["lo_mAP"]:+.3f},{rec["hi_mAP"]:+.3f}]',
            flush=True,
        )
    with (OUT / 'zero_confound_results.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f'=== Exp 1 DONE in {time.time()-t0:.1f}s ===', flush=True)


if __name__ == '__main__':
    main()
