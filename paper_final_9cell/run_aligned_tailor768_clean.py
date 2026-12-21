import os as _os
from pathlib import Path as _Path
_WORKSPACE = _Path(_os.environ.get('S3X_WORKSPACE', _Path(__file__).resolve().parents[2])).expanduser().resolve()
"""P0-A: Clean MOSEI Aligned 768-d TAILOR with fixed U2 early-stopping, own CleanCtxHead M3,
strict pre-test LOCK.json, and 2,000-resample video-grouped Bootstrap."""
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import TensorDataset

os.environ['DS'] = 'mo'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 's3x_all_matrix'))
from core import (
    FIX6, MODE_MASKS, PLAN,
    set_seed, sample_u2_masks,
    build_m1_bank_and_donors, TailorS3X,
    train_s3x_3seed, predict_s3x,
    build_causal_neighbors, train_clean_m3_3seed,
    fit_q0_config, apply_q0_config,
    calc_metrics, group_bootstrap_ci, write_json, sha256,
)

OUT_ROOT = ROOT / 'paper_final_9cell'
TAILOR_DUAL = ROOT / 'tailor_dual'
ALIGNED_PKL = Path(str(_WORKSPACE / 'datasets/CMU-MOSEI/mmsa_bert/Processed/aligned_50.pkl'))


def load_aligned_768_tensors():
    with ALIGNED_PKL.open('rb') as f:
        raw = pickle.load(f)
    out = {}
    for sp in ('train', 'valid', 'test'):
        d = raw[sp]
        mo = np.load(ROOT / f'mo_{sp}.npz', allow_pickle=True)
        y = mo['y'].astype(np.float32)
        assert len(d['text']) == len(y)
        t = np.nan_to_num(d['text'].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        a = np.nan_to_num(d['audio'].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        v = np.nan_to_num(d['vision'].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

        def mean_pool(arr):
            valid = (np.abs(arr).sum(axis=-1) > 0).astype(np.float32)
            denom = valid.sum(axis=-1, keepdims=True).clip(1.0)
            return (arr * valid[..., None]).sum(axis=1) / denom

        # Exact timestamps from official label.csv (same 0-violation source as tailor_dual/context.py)
        import csv
        with open(str(_WORKSPACE / 'LDDU/dataset/dataset1/label.csv')) as cf:
            rows = [r for r in csv.DictReader(cf) if r['mode'] == sp]
        g_csv = np.array([r['video_id'] for r in rows])
        assert np.array_equal(g_csv, mo['g']), f'Video ID mismatch on {sp}'
        st = np.array([float(r['start_time']) for r in rows], dtype=np.float64)
        en = np.array([float(r['end_time']) for r in rows], dtype=np.float64)
        nb_idx, nb_val = build_causal_neighbors(mo['g'], st, en, max_k=2)
        out[sp] = dict(
            t=torch.from_numpy(t), a=torch.from_numpy(a), v=torch.from_numpy(v),
            y=torch.from_numpy(y), g=mo['g'],
            # Raw mean-pooled features for TAILOR's own M3 CleanCtxHead
            m3_raw=dict(T=mean_pool(t), A=mean_pool(a), V=mean_pool(v), y=y, nb_idx=nb_idx, nb_val=nb_val),
        )
    return out


def extract_tailor_cache(model, splits, device, t_nat):
    model.eval()
    lbl_in = torch.arange(6, dtype=torch.long, device=device)
    lbl_m = torch.ones(6, dtype=torch.long, device=device)
    caches, c0_probs = {}, {}
    for sp in ('train', 'valid', 'test'):
        d = splits[sp]
        n = len(d['y'])
        seq_len = d['t'].shape[1]
        om_all = torch.ones((n, seq_len), dtype=torch.long)
        ds = TensorDataset(d['t'], om_all, d['v'], om_all, d['a'], om_all, d['y'])
        caches[sp] = t_nat.extract_tailor_lwr(model, ds, device)
        if sp in ('valid', 'test'):
            cond_p = []
            with torch.no_grad():
                for c in FIX6 + ('TAV',):
                    fl = MODE_MASKS[c].float().to(device)
                    chunks = []
                    for ids in torch.arange(n).split(128):
                        B = len(ids)
                        t = d['t'][ids].to(device) * fl[0]
                        a = d['a'][ids].to(device) * fl[1]
                        v = d['v'][ids].to(device) * fl[2]
                        om = torch.ones((B, seq_len), dtype=torch.long, device=device)
                        to, vo, ao = model.get_text_visual_audio_output(
                            model.text_norm(t), om, model.visual_norm(v), om, model.audio_norm(a), om
                        )
                        _, p = t_nat.tailor_decode_from_unimodal(model, to, vo, ao, om, om, om, lbl_in, lbl_m)
                        chunks.append(p.clamp(1e-6, 1.0 - 1e-6).cpu())
                    cond_p.append(torch.cat(chunks).numpy())
            c0_probs[sp] = np.stack(cond_p, axis=0)  # [7, N, 6] (FIX6 + TAV)
    return caches, c0_probs


def main():
    t0 = time.time()
    device = torch.device('cuda:0')
    out_dir = OUT_ROOT / 'mosei768_aligned_tailor'
    out_dir.mkdir(parents=True, exist_ok=True)
    print('=== P0-A: Clean MOSEI Aligned 768-d TAILOR (Fixed U2 + S3-X + Own M3 + Q0C) ===', flush=True)

    set_seed(1)
    sys.path.insert(0, str(TAILOR_DUAL))
    import native as t_nat
    model = t_nat.build_tailor(device)
    splits = load_aligned_768_tensors()

    base_pt = out_dir / 'base.pt'
    if base_pt.is_file():
        model.load_state_dict(torch.load(base_pt, map_location=device, weights_only=True))
    else:
        print('  Training TAILOR-U2 (20 epochs, strict val decode)...', flush=True)
        set_seed(1)
        n_tr = len(splits['train']['y'])
        total_steps = (n_tr // 64 + 1) * 20
        opt = t_nat.make_tailor_optimizer(model, total_steps, lr=5e-5, warmup=0.1)
        rng = np.random.default_rng(1)
        gen = torch.Generator().manual_seed(1)
        lbl_in = torch.arange(6, dtype=torch.long, device=device)
        lbl_m = torch.ones(6, dtype=torch.long, device=device)
        best_vl, best_ep, best_st = float('inf'), -1, None

        for ep in range(1, 21):
            model.train()
            perm = torch.randperm(n_tr, generator=gen)
            for ids in perm.split(64):
                B = len(ids)
                m = sample_u2_masks(B, rng, device=device).float()
                t = splits['train']['t'][ids].to(device) * m[:, 0, None, None]
                a = splits['train']['a'][ids].to(device) * m[:, 1, None, None]
                v = splits['train']['v'][ids].to(device) * m[:, 2, None, None]
                y = splits['train']['y'][ids].to(device)
                om = torch.ones((B, t.shape[1]), dtype=torch.long, device=device)
                opt.zero_grad(set_to_none=True)
                loss = model(t, om, v, om, a, om, lbl_in, lbl_m, groundTruth_labels=y, training=True)
                if isinstance(loss, tuple):
                    loss = loss[0]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            model.eval()
            vls = []
            with torch.no_grad():
                for c in FIX6:
                    fl = MODE_MASKS[c].float().to(device)
                    for ids in torch.arange(len(splits['valid']['y'])).split(128):
                        B = len(ids)
                        t = splits['valid']['t'][ids].to(device) * fl[0]
                        a = splits['valid']['a'][ids].to(device) * fl[1]
                        v = splits['valid']['v'][ids].to(device) * fl[2]
                        y = splits['valid']['y'][ids].to(device)
                        om = torch.ones((B, t.shape[1]), dtype=torch.long, device=device)
                        to, vo, ao = model.get_text_visual_audio_output(
                            model.text_norm(t), om, model.visual_norm(v), om, model.audio_norm(a), om
                        )
                        _, p = t_nat.tailor_decode_from_unimodal(model, to, vo, ao, om, om, om, lbl_in, lbl_m)
                        p = p.clamp(1e-6, 1.0 - 1e-6)
                        assert not torch.equal(p, y), 'BUG: val prob == y!'
                        vls.append(float(F.binary_cross_entropy(p, y)))
            vl = float(np.mean(vls))
            if vl < best_vl:
                best_vl, best_ep = vl, ep
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f'    [TAILOR-U2] ep={ep:02d}/20 val_bce={vl:.4f} (best={best_vl:.4f} @ ep {best_ep})', flush=True)
        torch.save(best_st, base_pt)
        model.load_state_dict(best_st)

    model.eval().requires_grad_(False)
    caches, c0_probs = extract_tailor_cache(model, splits, device, t_nat)
    tr_d, va_d, te_d = caches['train'], caches['valid'], caches['test']
    torch.save(tr_d, out_dir / 'cache_train.pt')
    torch.save(va_d, out_dir / 'cache_valid.pt')
    torch.save(te_d, out_dir / 'cache_test.pt')
    np.savez_compressed(out_dir / 'U2_valid.npz', p=c0_probs['valid'].astype(np.float32))
    np.savez_compressed(out_dir / 'U2_test.npz', p=c0_probs['test'].astype(np.float32))

    # M1 cross-video CCA Top-16 donors
    tr_g, te_g = splits['train']['g'], splits['test']['g']
    bank = build_m1_bank_and_donors(tr_d, va_d, te_d, device, train_gids=tr_g,
                                    gamma=PLAN['cca_gamma'], cca_dim=PLAN['cca_dim'],
                                    k=PLAN['k'], temp=PLAN['retrieval_temp'])

    # M2 TailorS3X (3 seeds, 18 epochs, zero attention)
    make_net = lambda: TailorS3X(model, hidden=256, labels=6)
    val_cores, param_count = train_s3x_3seed(make_net, None, tr_d, va_d, bank, out_dir, device)

    # M3 Own CleanCtxHead on raw standardized aligned_50 mean-pooled features (0 text leakage verified!)
    val_m3, test_m3 = train_clean_m3_3seed(
        splits['train']['m3_raw'], splits['valid']['m3_raw'], splits['test']['m3_raw'],
        out_dir / 'm3', device,
    )

    val_y = va_d['labels'].numpy().astype(int)
    te_y = te_d['labels'].numpy().astype(int)
    tr_y = tr_d['labels'].numpy().astype(int)

    # M4 Validation-only Q0 / Q0C calibration
    cfg = fit_q0_config(val_cores, bank['va_knn'], val_m3, val_y, tr_y, has_m3=True)
    cfg['cell'] = 'mosei768_aligned_tailor'
    cfg['params'] = int(param_count)
    write_json(out_dir / 'config.json', cfg)

    # Write complete LOCK.json BEFORE single-pass test evaluation
    lock_files = {'base.pt': sha256(base_pt), 'config.json': sha256(out_dir / 'config.json')}
    for s in (1, 2, 3):
        for fn in (f's{s}.pt', f's{s}_valid.npz', f'm3/Clean_Causal{s}.pt', f'm3/Clean_Causal{s}_valid.npz'):
            lock_files[fn] = sha256(out_dir / fn)
    write_json(out_dir / 'LOCK.json', dict(cell='mosei768_aligned_tailor', files=lock_files, timestamp=time.strftime('%Y-%m-%d %H:%M:%S')))

    # Single-pass test inference
    test_cores = []
    for s in (1, 2, 3):
        net = make_net().to(device)
        net.load_state_dict(torch.load(out_dir / f's{s}.pt', map_location=device, weights_only=True))
        te_p = predict_s3x(net, None, bank, te_d, bank['te_lookup'], device)
        np.savez_compressed(out_dir / f's{s}_test.npz', core=te_p.astype(np.float32), prior=bank['te_knn'].astype(np.float32))
        test_cores.append(te_p)
    test_cores = np.stack(test_cores, axis=0)

    dec = apply_q0_config(test_cores, bank['te_knn'], test_m3, cfg)
    c0_test = c0_probs['test'][:6][None]
    c0_b = c0_test > 0.25

    res = dict(
        cell='mosei768_aligned_tailor',
        params=int(param_count),
        C0=calc_metrics(c0_b, te_y, c0_test),
        S3X_A=calc_metrics(dec['A'], te_y, dec['base_p']),
        S3X_Q0B=calc_metrics(dec['Q0B'], te_y, dec['fused_p']),
        S3X_Q0C=calc_metrics(dec['Q0C'], te_y, dec['fused_p']),
        CI_Q0B_vs_C0=group_bootstrap_ci(dec['Q0B'], c0_b, te_y, te_g),
        CI_Q0C_vs_C0=group_bootstrap_ci(dec['Q0C'], c0_b, te_y, te_g),
        CI_Q0C_vs_Q0B=group_bootstrap_ci(dec['Q0C'], dec['Q0B'], te_y, te_g),
        elapsed_sec=round(time.time() - t0, 1),
    )
    write_json(out_dir / 'summary.json', res)
    print(f'=== DONE P0-A aligned_tailor ({res["elapsed_sec"]}s) ===', flush=True)
    for k in ('C0', 'S3X_A', 'S3X_Q0B', 'S3X_Q0C'):
        m = res[k]
        print(f'  {k:8s}: Micro={m["Micro"]:.3f} Macro={m["Macro"]:.3f} Multi={m["Multi"]:.3f} FP={m["FP"]:.1f} FP_pair={m["FalsePairs"]:.1f} CoRec={m["CoRec"]:.3f} NT_Co={m["NT_Co"]:.3f} mAP={m["mAP"]:.3f}', flush=True)


if __name__ == '__main__':
    main()
