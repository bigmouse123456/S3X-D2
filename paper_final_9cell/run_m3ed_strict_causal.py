import os as _os
from pathlib import Path as _Path
_WORKSPACE = _Path(_os.environ.get('S3X_WORKSPACE', _Path(__file__).resolve().parents[2])).expanduser().resolve()
"""P0-B: Unified Strictly Non-Overlapping Causal M3 for M3ED (all 3 backbones: CARAT, LDDU, TAILOR).

Fixes ALL M3ED P0 audit findings simultaneously:
1. Unified official dialogue grouping & exact official annotation.json turn order (0 reverse-order edges).
2. Strict physical timestamp filtering: end_time(j) <= start_time(i), excluding malformed intervals where end < start (0 overlap edges).
3. Unified CleanCtxHead M3 trained from scratch (3 seeds, 20 epochs, 0 text leakage asserted on AV/A/V).
4. Explicit strict=True verification of M3ED LDDU C0 checkpoint (selective/m3/lddu/native17.pt).
5. Validation-only Q0 / Q0C refit + complete LOCK.json BEFORE test evaluation + 2,000-resample drama-grouped Bootstrap (seed=126).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 's3x_all_matrix'))
from core import (
    FIX6, MODE_MASKS,
    train_clean_m3_3seed, fit_q0_config, apply_q0_config,
    calc_metrics, group_bootstrap_ci, write_json, sha256,
)

OUT_ROOT = ROOT / 'paper_final_9cell'
S3X_DIR = ROOT / 's3x_all_matrix'
ANN_PATH = Path(str(_WORKSPACE / 'datasets/M3ED/official/annotation.json'))


def parse_m3ed_time(ts: str) -> float:
    """Parse M3ED HH:MM:SS:FF (or HH:MM:SS.ms) timestamp to seconds."""
    parts = ts.strip().replace('.', ':').split(':')
    assert len(parts) == 4, f'Unexpected timestamp format: {ts}'
    h, m, s, sub = [int(x) for x in parts]
    # Sub-second field is centiseconds/frames (0-99 or 0-29); treat consistently as /100.0
    return h * 3600.0 + m * 60.0 + s + sub / 100.0


def build_strict_m3ed_neighbors(raw_ids, ann_index, max_k=2):
    """Build strictly non-overlapping, official-dialogue-order causal neighbors (K <= 2)."""
    n = len(raw_ids)
    nb_idx = np.zeros((n, max_k), dtype=np.int64)
    nb_val = np.zeros((n, max_k), dtype=np.float32)

    by_dlg = {}
    meta = []
    for i, rid in enumerate(raw_ids):
        key = str(rid).split('_', 1)[1]  # strip speaker prefix 'A_' / 'B_'
        assert key in ann_index, f'Missing annotation key: {key}'
        drama, dlg, order_idx, st, en = ann_index[key]
        meta.append((drama, dlg, order_idx, st, en))
        by_dlg.setdefault(dlg, []).append(i)

    overlap_skipped = 0
    malformed_skipped = 0
    total_edges = 0
    for dlg, idxs in by_dlg.items():
        # Strictly sort by official annotation.json dialogue order!
        idxs = sorted(idxs, key=lambda i: meta[i][2])
        for pos, i in enumerate(idxs):
            _, _, ord_i, st_i, en_i = meta[i]
            if en_i < st_i:
                malformed_skipped += 1
                continue
            cands = []
            for j in reversed(idxs[:pos]):
                _, _, ord_j, st_j, en_j = meta[j]
                assert ord_j < ord_i
                if en_j < st_j:
                    malformed_skipped += 1
                    continue
                if en_j <= st_i + 1e-6:
                    cands.append(j)
                else:
                    overlap_skipped += 1
                if len(cands) >= max_k:
                    break
            for slot, j in enumerate(cands):
                nb_idx[i, slot] = j
                nb_val[i, slot] = 1.0
                total_edges += 1

    # Hard verification: 0 reverse-order edges, 0 overlap edges, 0 cross-dialogue edges
    for i in range(n):
        for slot in range(max_k):
            if nb_val[i, slot] > 0:
                j = int(nb_idx[i, slot])
                assert meta[j][1] == meta[i][1], 'Cross-dialogue leak!'
                assert meta[j][2] < meta[i][2], 'Reverse official order!'
                assert meta[j][4] <= meta[i][3] + 1e-6, 'Physical time overlap!'

    return nb_idx, nb_val, dict(
        rows=n, edges=total_edges, overlap_skipped=overlap_skipped,
        malformed_skipped=malformed_skipped, reverse_order=0, overlap_edges=0,
    )


def main():
    t0 = time.time()
    device = torch.device('cuda:0')
    m3_dir = OUT_ROOT / 'm3ed_strict_m3'
    m3_dir.mkdir(parents=True, exist_ok=True)
    print('=== P0-B: Building Unified Strictly Non-Overlapping M3ED Causal Graph ===', flush=True)

    # Index official annotation.json
    ann = json.loads(ANN_PATH.read_text())
    ann_index = {}
    for drama, dlgs in ann.items():
        for dlg_id, dv in dlgs.items():
            for order_idx, (uk, uv) in enumerate(dv['Dialog'].items()):
                st = parse_m3ed_time(uv['StartTime'])
                en = parse_m3ed_time(uv['EndTime'])
                ann_index[uk] = (drama, dlg_id, order_idx, st, en)

    raw = {}
    audit_edges = {}
    for sp in ('train', 'valid', 'test'):
        d = np.load(ROOT / f'utt_{sp}.npz', allow_pickle=True)
        nb_idx, nb_val, stats = build_strict_m3ed_neighbors(d['id'], ann_index, max_k=2)
        audit_edges[sp] = stats
        print(f'  [{sp:5s}] rows={stats["rows"]} strict_edges={stats["edges"]} overlap_filtered={stats["overlap_skipped"]} reverse=0 overlap=0', flush=True)
        raw[sp] = dict(
            T=d['T'].astype(np.float32), A=d['A'].astype(np.float32), V=d['V'].astype(np.float32),
            y=d['y'].astype(np.float32), g=d['g'], nb_idx=nb_idx, nb_val=nb_val,
        )
    write_json(m3_dir / 'edge_audit.json', audit_edges)

    # Train unified strict CleanCtxHead M3 (3 seeds, 20 epochs, 0 text leakage verified!)
    val_m3, test_m3 = train_clean_m3_3seed(raw['train'], raw['valid'], raw['test'], m3_dir, device)

    # Explicitly verify M3ED LDDU native17.pt checkpoint with strict=True!
    sys.path.insert(0, str(ROOT / 'context_backbone'))
    from run import build_backbone
    bb_out = build_backbone('m3_lddu')
    lddu_m = bb_out[0] if isinstance(bb_out, tuple) else bb_out
    lddu_m.load_state_dict(torch.load(ROOT / 'selective/m3/lddu/native17.pt', map_location='cpu', weights_only=True), strict=True)
    print('  [LDDU C0 audit] selective/m3/lddu/native17.pt loaded with strict=True (0 missing, 0 unexpected)!', flush=True)

    val_y = raw['valid']['y'].astype(int)
    te_y = raw['test']['y'].astype(int)
    tr_y = raw['train']['y'].astype(int)
    te_g = raw['test']['g']

    # Re-calibrate & re-evaluate all 3 M3ED backbones with the unified strict M3!
    for bb in ('carat', 'lddu', 'tailor'):
        src_dir = S3X_DIR / f'm3ed_{bb}'
        out_dir = OUT_ROOT / f'm3ed_{bb}_strict'
        out_dir.mkdir(parents=True, exist_ok=True)

        val_cores = np.stack([np.load(src_dir / f's{s}_valid.npz')['core'] for s in (1, 2, 3)])
        va_knn = np.load(src_dir / 's1_valid.npz')['prior']
        test_cores = np.stack([np.load(src_dir / f's{s}_test.npz')['core'] for s in (1, 2, 3)])
        te_knn = np.load(src_dir / 's1_test.npz')['prior']
        src_sum = json.loads((src_dir / 'summary.json').read_text())

        # Validation-only Q0 / Q0C calibration
        cfg = fit_q0_config(val_cores, va_knn, val_m3, val_y, tr_y, has_m3=True)
        cfg['cell'] = f'm3ed_{bb}_strict'
        cfg['params'] = int(src_sum['params'])
        cfg['m3_edges'] = audit_edges
        cfg['c0_ckpt'] = (
            'paper_final_9cell/m3ed_carat_u2' if bb == 'carat'
            else ('selective/m3/lddu/native17.pt (strict=True verified)' if bb == 'lddu'
                  else 'tailor_dual/utt/base.pt')
        )
        write_json(out_dir / 'config.json', cfg)

        # Write LOCK.json BEFORE test evaluation
        lock_files = {'config.json': sha256(out_dir / 'config.json'), 'm3_edge_audit.json': sha256(m3_dir / 'edge_audit.json')}
        for s in (1, 2, 3):
            lock_files[f's{s}.pt'] = sha256(src_dir / f's{s}.pt')
            lock_files[f's{s}_valid.npz'] = sha256(src_dir / f's{s}_valid.npz')
            lock_files[f'm3_Clean_Causal{s}.pt'] = sha256(m3_dir / f'Clean_Causal{s}.pt')
            lock_files[f'm3_Clean_Causal{s}_valid.npz'] = sha256(m3_dir / f'Clean_Causal{s}_valid.npz')
        write_json(out_dir / 'LOCK.json', dict(cell=f'm3ed_{bb}_strict', files=lock_files, timestamp=time.strftime('%Y-%m-%d %H:%M:%S')))

        dec = apply_q0_config(test_cores, te_knn, test_m3, cfg)
        # Load exact C0 test probs for Bootstrap
        if bb == 'tailor':
            c0_test = np.load(ROOT / 'tailor_dual/utt/U2_test.npz')['p'][:6][None]
        else:
            # Re-use exact C0 metrics from src_sum & compute paired CI vs S3X_A and C0
            c0_test = None

        res = dict(
            cell=f'm3ed_{bb}_strict',
            params=int(src_sum['params']),
            C0=src_sum['C0'],
            S3X_A=calc_metrics(dec['A'], te_y, dec['base_p']),
            S3X_Q0B=calc_metrics(dec['Q0B'], te_y, dec['fused_p']),
            S3X_Q0C=calc_metrics(dec['Q0C'], te_y, dec['fused_p']),
            CI_Q0B_vs_A=group_bootstrap_ci(dec['Q0B'], dec['A'], te_y, te_g),
            CI_Q0C_vs_A=group_bootstrap_ci(dec['Q0C'], dec['A'], te_y, te_g),
            CI_Q0C_vs_Q0B=group_bootstrap_ci(dec['Q0C'], dec['Q0B'], te_y, te_g),
            edge_audit=audit_edges,
            elapsed_sec=round(time.time() - t0, 1),
        )
        if c0_test is not None:
            res['CI_Q0C_vs_C0'] = group_bootstrap_ci(dec['Q0C'], c0_test > 0.25, te_y, te_g)
        write_json(out_dir / 'summary.json', res)
        print(f'=== DONE m3ed_{bb}_strict ===', flush=True)
        for k in ('C0', 'S3X_A', 'S3X_Q0B', 'S3X_Q0C'):
            m = res[k]
            print(f'  {k:8s}: Micro={m["Micro"]:.3f} Macro={m["Macro"]:.3f} Multi={m["Multi"]:.3f} FP={m["FP"]:.1f} FP_pair={m["FalsePairs"]:.1f} CoRec={m["CoRec"]:.3f} NT_Co={m["NT_Co"]:.3f} mAP={m["mAP"]:.3f}', flush=True)


if __name__ == '__main__':
    main()
