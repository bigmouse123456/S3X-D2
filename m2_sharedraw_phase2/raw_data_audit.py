"""Part A Raw Feature & History Audit (Train & Valid ONLY — ZERO test reads).

Audits raw T/A/V feature sources, dimensions, sample IDs/order, raw & standardized SHA256,
and strictly non-overlapping past-only history graphs across all 3 data protocols:
  - MOSEI_U (unaligned_50.pkl -> non-zero-frame mean-pooled T:768, A:74, V:35)
  - MOSEI_A (aligned_50.pkl   -> non-zero-frame mean-pooled T:768, A:74, V:35)
  - M3ED    (utt_{train,valid}.npz -> T:768, A:342, V:1024)
Caches train+valid mean-pooled arrays to cache_tv/ for fast repeatable M2 training.
"""
import csv
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

DIR = Path(__file__).resolve().parent
ROOT = DIR.parent
MMSA_PROC = Path('/home/lyz/datasets/CMU-MOSEI/mmsa_bert/Processed')
LABEL_CSV = Path('/home/lyz/LDDU/dataset/dataset1/label.csv')

sys.path.insert(0, str(ROOT / 'serial_m1_m2_phase2'))
from data_loader import build_mosei_history, build_m3ed_history


def sha256_arr(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def mean_pool_nonzero(arr: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    valid = (np.abs(arr).sum(axis=-1) > 0).astype(np.float32)
    denom = valid.sum(axis=-1, keepdims=True).clip(1.0)
    return ((arr * valid[..., None]).sum(axis=1) / denom).astype(np.float32)


def audit_and_cache_tv():
    cache_dir = DIR / 'cache_tv'
    cache_dir.mkdir(parents=True, exist_ok=True)
    audit = {}

    # 1. MOSEI history (shared by MOSEI_U and MOSEI_A)
    mo_hist = {}
    for sp in ('train', 'valid'):
        nb_i, nb_v, g, y, aud = build_mosei_history(sp)
        mo_hist[sp] = dict(nb_idx=nb_i, nb_val=nb_v, g=g, y=y, audit=aud)

    # 2. MOSEI_U and MOSEI_A from official MMSA pickles (train & valid ONLY!)
    proto_data = {}
    for proto, pkl_name in (('MOSEI_U', 'unaligned_50.pkl'), ('MOSEI_A', 'aligned_50.pkl')):
        pkl_p = MMSA_PROC / pkl_name
        print(f'  Loading {pkl_name} (train & valid only)...', flush=True)
        with pkl_p.open('rb') as f:
            raw_pkl = pickle.load(f)
        # Immediately discard test split in memory!
        if 'test' in raw_pkl:
            del raw_pkl['test']

        sp_out = {}
        sp_audit = {}
        for sp in ('train', 'valid'):
            d = raw_pkl[sp]
            y = mo_hist[sp]['y']
            g = mo_hist[sp]['g']
            assert len(d['text']) == len(y), f'{proto} {sp} length mismatch'
            # Verify IDs align with official label.csv video_id
            ids = np.array([str(x) for x in d['id']])
            vids = np.array([x.rsplit('$_$', 1)[0] for x in ids])
            assert np.array_equal(vids, g), f'{proto} {sp} video_id order mismatch!'

            T = mean_pool_nonzero(d['text'])
            A = mean_pool_nonzero(d['audio'])
            V = mean_pool_nonzero(d['vision'])
            sp_out[sp] = dict(T=T, A=A, V=V, y=y, g=g, ids=ids, nb_idx=mo_hist[sp]['nb_idx'], nb_val=mo_hist[sp]['nb_val'])
            sp_audit[sp] = dict(
                n_samples=len(y),
                dims=dict(T=int(T.shape[1]), A=int(A.shape[1]), V=int(V.shape[1])),
                raw_sha256=dict(T=sha256_arr(T), A=sha256_arr(A), V=sha256_arr(V)),
                ids_sha256=sha256_arr(np.array([x.encode('utf-8') for x in ids])),
                history_sha256=dict(nb_idx=sha256_arr(mo_hist[sp]['nb_idx']), nb_val=sha256_arr(mo_hist[sp]['nb_val'])),
                history_audit=mo_hist[sp]['audit'],
            )
        del raw_pkl

        # Standardized train/valid hashes
        means = {m: sp_out['train'][m].mean(axis=0, keepdims=True).astype(np.float32) for m in 'TAV'}
        stds = {m: sp_out['train'][m].std(axis=0, keepdims=True).clip(1e-6).astype(np.float32) for m in 'TAV'}
        for sp in ('train', 'valid'):
            std_shas = {m: sha256_arr((sp_out[sp][m] - means[m]) / stds[m]) for m in 'TAV'}
            sp_audit[sp]['std_sha256'] = std_shas
            np.savez_compressed(
                cache_dir / f'{proto}_{sp}.npz',
                T=sp_out[sp]['T'], A=sp_out[sp]['A'], V=sp_out[sp]['V'],
                y=sp_out[sp]['y'], g=sp_out[sp]['g'],
                nb_idx=sp_out[sp]['nb_idx'], nb_val=sp_out[sp]['nb_val'],
            )
        proto_data[proto] = sp_out
        audit[proto] = dict(
            source=str(pkl_p),
            shared_across_backbones=['carat', 'lddu', 'tailor'],
            p0_note=(
                'In archived P0, unaligned CARAT/LDDU/TAILOR and aligned CARAT/LDDU trained 128-d CleanCtxHead on backbone-specific 1536-d LSR/LWR caches; '
                'aligned TAILOR trained 64-d core.CleanCtxHead on aligned_50.pkl mean-pooled raw T/A/V.'
            ),
            splits=sp_audit,
        )

    # Compare MOSEI_U vs MOSEI_A raw features explicitly
    audit['MOSEI_U_vs_MOSEI_A'] = {
        m: dict(
            same_sha256=(audit['MOSEI_U']['splits']['valid']['raw_sha256'][m] == audit['MOSEI_A']['splits']['valid']['raw_sha256'][m]),
            valid_mean_abs_diff=float(np.abs(proto_data['MOSEI_U']['valid'][m] - proto_data['MOSEI_A']['valid'][m]).mean()),
        )
        for m in 'TAV'
    }

    # 3. M3ED (utt_train/valid.npz)
    m3_audit = {}
    m3_out = {}
    for sp in ('train', 'valid'):
        nb_i, nb_v, g, y, aud = build_m3ed_history(sp)
        d = np.load(ROOT / f'utt_{sp}.npz', allow_pickle=True)
        assert np.array_equal(d['y'].astype(int), y)
        T, A, V = d['T'].astype(np.float32), d['A'].astype(np.float32), d['V'].astype(np.float32)
        m3_out[sp] = dict(T=T, A=A, V=V, y=y, g=g, nb_idx=nb_i, nb_val=nb_v)
        m3_audit[sp] = dict(
            n_samples=len(y),
            dims=dict(T=int(T.shape[1]), A=int(A.shape[1]), V=int(V.shape[1])),
            raw_sha256=dict(T=sha256_arr(T), A=sha256_arr(A), V=sha256_arr(V)),
            history_sha256=dict(nb_idx=sha256_arr(nb_i), nb_val=sha256_arr(nb_v)),
            history_audit=aud,
        )
    means = {m: m3_out['train'][m].mean(axis=0, keepdims=True).astype(np.float32) for m in 'TAV'}
    stds = {m: m3_out['train'][m].std(axis=0, keepdims=True).clip(1e-6).astype(np.float32) for m in 'TAV'}
    for sp in ('train', 'valid'):
        m3_audit[sp]['std_sha256'] = {m: sha256_arr((m3_out[sp][m] - means[m]) / stds[m]) for m in 'TAV'}
        np.savez_compressed(
            cache_dir / f'M3ED_{sp}.npz',
            T=m3_out[sp]['T'], A=m3_out[sp]['A'], V=m3_out[sp]['V'],
            y=m3_out[sp]['y'], g=m3_out[sp]['g'],
            nb_idx=m3_out[sp]['nb_idx'], nb_val=m3_out[sp]['nb_val'],
        )
    audit['M3ED'] = dict(
        source=str(ROOT / 'utt_{train,valid}.npz'),
        shared_across_backbones=['carat', 'lddu', 'tailor'],
        p0_note='In archived P0, all 3 M3ED backbones shared 64-d core.CleanCtxHead trained on utt_{train,valid}.npz raw T/A/V.',
        splits=m3_audit,
    )

    (DIR / 'partA_input_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print('[DONE Input Audit] Saved partA_input_audit.json & cache_tv/', flush=True)
    print('  MOSEI_U vs MOSEI_A valid_mean_abs_diff:', {k: round(v['valid_mean_abs_diff'], 5) for k, v in audit['MOSEI_U_vs_MOSEI_A'].items()}, flush=True)


if __name__ == '__main__':
    audit_and_cache_tv()
