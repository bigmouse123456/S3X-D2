import os as _os
from pathlib import Path as _Path
_WORKSPACE = _Path(_os.environ.get('S3X_WORKSPACE', _Path(__file__).resolve().parents[2])).expanduser().resolve()
"""Run S3-X + Q0 on M3ED Utterance-Level (17,427 / 2,821 / 4,201, 7 emotions, 11 test dramas)
across all 3 backbones: TAILOR, LDDU, CARAT.

Usage:
  CUDA_VISIBLE_DEVICES=2 python run_m3ed.py --backbone tailor
  CUDA_VISIBLE_DEVICES=2 python run_m3ed.py --backbone lddu
  CUDA_VISIBLE_DEVICES=2 python run_m3ed.py --backbone carat
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from core import (
    ROOT, OUT_ROOT, FIX6, MODE_MASKS, PLAN,
    set_seed, sample_u2_masks,
    build_m1_bank_and_donors, CaratS3X, LdduS3X, TailorS3X,
    train_s3x_3seed, predict_s3x,
    build_causal_neighbors, train_clean_m3_3seed,
    fit_q0_config, apply_q0_config,
    calc_metrics, group_bootstrap_ci, write_json, sha256,
)

TAILOR_DUAL = ROOT / 'tailor_dual'


def load_utt_raw():
    """Load M3ED utterance-level raw features, labels, drama groups, and dialogue IDs."""
    out = {}
    for sp in ('train', 'valid', 'test'):
        d = np.load(ROOT / f'utt_{sp}.npz', allow_pickle=True)
        # Dialogue ID is prefix before last underscore in utt id (e.g. 'drama_dlg_utt')
        ids = [str(x) for x in d['id']]
        dlgs = [x.rsplit('_', 1)[0] for x in ids]
        nb_idx, nb_val = build_causal_neighbors(dlgs, max_k=2)
        out[sp] = dict(
            T=d['T'].astype(np.float32),
            A=d['A'].astype(np.float32),
            V=d['V'].astype(np.float32),
            y=d['y'].astype(np.float32),
            g=d['g'],
            dlgs=np.array(dlgs),
            nb_idx=nb_idx,
            nb_val=nb_val,
        )
    return out


def standardize_utt_for_backbone(raw):
    """Standardize T, A, V using train mean/std clamped to [-5, 5], shape [N, 1, d_m]."""
    stats = {}
    for m in 'TAV':
        t = torch.tensor(raw['train'][m], dtype=torch.float32)
        sd, mu = torch.std_mean(t, dim=0)
        stats[m] = (mu, sd.clamp_min(1e-5))
    out = {}
    for sp in ('train', 'valid', 'test'):
        X = [((torch.tensor(raw[sp][m], dtype=torch.float32) - stats[m][0]) / stats[m][1]).clamp(-5, 5)[:, None, :] for m in 'TAV']
        y = torch.tensor(raw[sp]['y'], dtype=torch.float32)
        out[sp] = (X, y)
    return out


@torch.no_grad()
def extract_lddu_m3ed(model, X_splits, device):
    model.eval()
    lbl_in = torch.arange(7, dtype=torch.long, device=device)
    caches = {}
    c0_probs = {}
    for sp in ('train', 'valid', 'test'):
        X, y = X_splits[sp]
        n = len(y)
        feats, zeros = [], []
        ones_b = torch.ones((256, 1), dtype=torch.long, device=device)
        for ids in torch.arange(n).split(256):
            B = len(ids)
            t, a, v = [X[m][ids].to(device) for m in range(3)]
            om = ones_b[:B]
            lf = model.embedding_layer(lbl_in.unsqueeze(0).expand(B, -1))
            to, vo, ao = model.get_text_visual_audio_output(model.text_norm(t), om, model.visual_norm(v), om, model.audio_norm(a), om)
            l_vat = model.label_wise_attention(lf, vo, ao, to)
            feats.append(torch.stack((l_vat[2], l_vat[1], l_vat[0]), dim=1).cpu())
            tz, vz, az = model.get_text_visual_audio_output(
                model.text_norm(torch.zeros_like(t)), om,
                model.visual_norm(torch.zeros_like(v)), om,
                model.audio_norm(torch.zeros_like(a)), om,
            )
            lz_vat = model.label_wise_attention(lf, vz, az, tz)
            zeros.append(torch.stack((lz_vat[2], lz_vat[1], lz_vat[0]), dim=1).cpu())
        caches[sp] = dict(features=torch.cat(feats), zero=torch.cat(zeros), labels=y)

        if sp in ('valid', 'test'):
            cond_p = []
            for c in FIX6:
                flag = MODE_MASKS[c].to(device)
                chunks = []
                for ids in torch.arange(n).split(256):
                    B = len(ids)
                    m = flag[None].expand(B, -1)
                    lwr = torch.where(m[..., None, None], caches[sp]['features'][ids].to(device), caches[sp]['zero'][ids].to(device))
                    l_vat = [lwr[:, 2], lwr[:, 1], lwr[:, 0]]
                    mus, stds = [], []
                    for idx in range(3):
                        mu, lv = model.encoder[idx].encode(l_vat[idx])
                        mus.append(mu)
                        stds.append(torch.exp(0.5 * lv.clamp(-10.0, 10.0)))
                    cp = model.common_classfier(torch.cat(l_vat, dim=-1)).squeeze(-1)
                    mf = torch.cat(mus, dim=-1)
                    sf = torch.cat(stds, dim=-1)
                    mp = torch.cat([model.final_classifier[i](mf[:, i:i + 1, :]).squeeze(-1) for i in range(7)], dim=-1)
                    sp_p = torch.cat([model.var_classifier1[i](sf[:, i:i + 1, :]).squeeze(-1) for i in range(7)], dim=-1)
                    chunks.append((mp * cp + sp_p * (1.0 - cp)).clamp(1e-6, 1.0 - 1e-6).cpu())
                cond_p.append(torch.cat(chunks).numpy())
            c0_probs[sp] = np.stack(cond_p, axis=0)[None]  # [1, 6, N, 7]
    return caches, c0_probs


def build_and_train_carat_m3ed(X_splits, out_dir: Path, device):
    """Train utterance-level CARAT-U2 on M3ED (20 epochs, ~60s) and extract (N, 3, 7, 256) LSR cache."""
    ckpt_p = out_dir / 'carat_u2_m3ed.pt'
    cache_p = out_dir / 'carat_lsr_m3ed.pt'
    ref_root = Path(str(_WORKSPACE / 'CARAT_experiments/hyper_p1_u2_paper_ablation_3seed_20261129_run1'))
    sys.path.insert(0, str(ref_root / 'source_code'))
    from main import get_args, build_carat
    from models.alpha_es_neighbors import FrozenAlphaReplay
    cfg_dir = str(ref_root / 'source_code/models/configs')
    sys.argv = [
        'main.py', '--do_train', '--aligned',
        '--data_path', str(_WORKSPACE / 'datasets/M3ED/processed/m3ed_data_60.pt'),
        '--num_classes', '7',
        '--text_dim', '768', '--video_dim', '1024', '--audio_dim', '342',
        '--visual_num_hidden_layers', '4', '--text_num_hidden_layers', '6', '--audio_num_hidden_layers', '4',
        '--binary_threshold', '0.25',
        '--text_model', cfg_dir, '--visual_model', cfg_dir, '--audio_model', cfg_dir,
    ]
    args = get_args()
    model = build_carat(args)
    for block, dim in ((model.text, 768), (model.visual, 1024), (model.audio, 342)):
        if block.embeddings.word_embeddings.in_features != dim:
            block.embeddings.word_embeddings = torch.nn.Linear(dim, block.embeddings.word_embeddings.out_features)
    model = model.to(device)

    if ckpt_p.is_file():
        model.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=True))
    else:
        print('  [M3ED CARAT] Training utterance-level CARAT-U2 (20 epochs)...', flush=True)
        set_seed(1)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        X_tr, y_tr = X_splits['train']
        X_va, y_va = X_splits['valid']
        X_tr_d = [t.to(device) for t in X_tr]
        y_tr_d = y_tr.to(device)
        X_va_d = [t.to(device) for t in X_va]
        y_va_d = y_va.to(device)
        n_tr = len(y_tr)
        rng = np.random.default_rng(1)
        gen = torch.Generator().manual_seed(1)
        lbl_in = torch.arange(7, dtype=torch.long, device=device)
        best_vl, best_st = float('inf'), None

        for ep in range(1, 21):
            model.train()
            perm = torch.randperm(n_tr, generator=gen).to(device)
            for ids in perm.split(64):
                B = len(ids)
                m = sample_u2_masks(B, rng, device=device).float()
                t_b = X_tr_d[0][ids] * m[:, 0, None, None]
                a_b = X_tr_d[1][ids] * m[:, 1, None, None]
                v_b = X_tr_d[2][ids] * m[:, 2, None, None]
                om = torch.ones((B, 1), dtype=torch.long, device=device)
                opt.zero_grad(set_to_none=True)
                out = model(t_b, om, v_b, om, a_b, om, lbl_in, torch.ones(7, dtype=torch.long, device=device),
                            groundTruth_labels=y_tr_d[ids], training=True)
                loss = out[0]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            # Val BCE across FIX6
            model.eval()
            vloss_list = []
            with torch.no_grad():
                for c in FIX6:
                    fl = MODE_MASKS[c].float().to(device)
                    for ids in torch.arange(len(y_va), device=device).split(256):
                        B = len(ids)
                        om = torch.ones((B, 1), dtype=torch.long, device=device)
                        out = model(X_va_d[0][ids] * fl[0], om, X_va_d[2][ids] * fl[2], om, X_va_d[1][ids] * fl[1], om,
                                    lbl_in, torch.ones(7, dtype=torch.long, device=device), training=False)
                        p = out[2].clamp(1e-6, 1.0 - 1e-6)
                        vloss_list.append(float(F.binary_cross_entropy(p, y_va_d[ids])))
            vl = float(np.mean(vloss_list))
            if vl < best_vl:
                best_vl = vl
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        torch.save(best_st, ckpt_p)
        model.load_state_dict(best_st)
        print(f'  [M3ED CARAT] Done CARAT-U2 val_bce={best_vl:.4f}', flush=True)

    model.eval().requires_grad_(False)
    backend = FrozenAlphaReplay(model)

    # Extract LSR cache & C0 probs
    lbl_in = torch.arange(7, dtype=torch.long, device=device)
    caches, c0_probs = {}, {}
    with torch.no_grad():
        for sp in ('train', 'valid', 'test'):
            X, y = X_splits[sp]
            n = len(y)
            feats, zeros = [], []
            for ids in torch.arange(n).split(256):
                B = len(ids)
                t, a, v = [X[m][ids].to(device) for m in range(3)]
                om = torch.ones((B, 1), dtype=torch.long, device=device)
                # Extract label-specific representations (T, A, V)
                t_h, _ = model.text(model.text_norm(t), om, output_all_encoded_layers=False)
                v_h, _ = model.visual(model.visual_norm(v), om, output_all_encoded_layers=False)
                a_h, _ = model.audio(model.audio_norm(a), om, output_all_encoded_layers=False)
                ft, _ = model.text_attention(t_h, (1 - om).bool())
                fv, _ = model.visual_attention(v_h, (1 - om).bool())
                fa, _ = model.audio_attention(a_h, (1 - om).bool())
                feats.append(torch.stack((ft, fa, fv), dim=1).cpu())

                t_h0, _ = model.text(model.text_norm(torch.zeros_like(t)), om, output_all_encoded_layers=False)
                v_h0, _ = model.visual(model.visual_norm(torch.zeros_like(v)), om, output_all_encoded_layers=False)
                a_h0, _ = model.audio(model.audio_norm(torch.zeros_like(a)), om, output_all_encoded_layers=False)
                ft0, _ = model.text_attention(t_h0, (1 - om).bool())
                fv0, _ = model.visual_attention(v_h0, (1 - om).bool())
                fa0, _ = model.audio_attention(a_h0, (1 - om).bool())
                zeros.append(torch.stack((ft0, fa0, fv0), dim=1).cpu())
            caches[sp] = dict(features=torch.cat(feats), zero=torch.cat(zeros), labels=y)

            if sp in ('valid', 'test'):
                cond_p = []
                for c in FIX6:
                    fl = MODE_MASKS[c].float().to(device)
                    chunks = []
                    for ids in torch.arange(n).split(256):
                        B = len(ids)
                        om = torch.ones((B, 1), dtype=torch.long, device=device)
                        out = model(X[0][ids].to(device) * fl[0], om, X[2][ids].to(device) * fl[2], om, X[1][ids].to(device) * fl[1], om,
                                    lbl_in, torch.ones(7, dtype=torch.long, device=device), training=False)
                        chunks.append(out[2].clamp(1e-6, 1.0 - 1e-6).cpu())
                    cond_p.append(torch.cat(chunks).numpy())
                c0_probs[sp] = np.stack(cond_p, axis=0)[None]
    return backend, caches, c0_probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backbone', required=True, choices=['tailor', 'lddu', 'carat'])
    args = ap.parse_args()
    bb = args.backbone
    t0 = time.time()
    device = torch.device('cuda:0')
    out_dir = OUT_ROOT / f'm3ed_{bb}'
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'=== Running M3ED Utterance-Level S3-X + Q0: {bb} ===', flush=True)

    raw = load_utt_raw()
    tr_g = raw['train']['g']
    te_g = raw['test']['g']

    if bb == 'tailor':
        os.environ['DS'] = 'utt'
        sys.path.insert(0, str(TAILOR_DUAL))
        import native as t_nat
        model = t_nat.build_tailor(device)
        st = torch.load(TAILOR_DUAL / 'utt/base.pt', map_location=device, weights_only=True)
        st = {k: v for k, v in st.items() if k in model.state_dict() and v.shape == model.state_dict()[k].shape}
        model.load_state_dict(st, strict=False)
        model.eval().requires_grad_(False)
        tr_d = torch.load(TAILOR_DUAL / 'utt/train.pt', map_location='cpu', weights_only=True)
        va_d = torch.load(TAILOR_DUAL / 'utt/valid.pt', map_location='cpu', weights_only=True)
        te_d = torch.load(TAILOR_DUAL / 'utt/test.pt', map_location='cpu', weights_only=True)
        make_net = lambda: TailorS3X(model, hidden=256, labels=7)
        backend = None
        c0_val = np.load(TAILOR_DUAL / 'utt/U2_valid.npz')['p'][:6][None]
        c0_test = np.load(TAILOR_DUAL / 'utt/U2_test.npz')['p'][:6][None]
        val_m3 = np.stack([np.load(TAILOR_DUAL / f'utt/Causal{s}_valid.npz')['p'][:6] for s in (1, 2, 3)])
        test_m3 = np.stack([np.load(TAILOR_DUAL / f'utt/Causal{s}_test.npz')['p'][:6] for s in (1, 2, 3)])

    elif bb == 'lddu':
        sys.path.insert(0, str(ROOT / 'context_backbone'))
        from run import build_backbone
        bb_out = build_backbone('m3_lddu')
        model = (bb_out[0] if isinstance(bb_out, tuple) else bb_out).to(device)
        ckpt = torch.load(ROOT / 'context_backbone_v2/m3_lddu/B0_native1.pt', map_location=device, weights_only=False)
        st = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
        model.load_state_dict(st, strict=False)
        model.eval().requires_grad_(False)
        X_splits = standardize_utt_for_backbone(raw)
        caches, c0_probs = extract_lddu_m3ed(model, X_splits, device)
        tr_d, va_d, te_d = caches['train'], caches['valid'], caches['test']
        c0_val, c0_test = c0_probs['valid'], c0_probs['test']
        make_net = lambda: LdduS3X(model, hidden=256, labels=7)
        backend = None
        val_m3, test_m3 = train_clean_m3_3seed(raw['train'], raw['valid'], raw['test'], out_dir / 'm3', device)

    elif bb == 'carat':
        X_splits = standardize_utt_for_backbone(raw)
        backend, caches, c0_probs = build_and_train_carat_m3ed(X_splits, out_dir, device)
        tr_d, va_d, te_d = caches['train'], caches['valid'], caches['test']
        c0_val, c0_test = c0_probs['valid'], c0_probs['test']
        make_net = lambda: CaratS3X(backend, hidden=256, labels=7)
        val_m3, test_m3 = train_clean_m3_3seed(raw['train'], raw['valid'], raw['test'], out_dir / 'm3', device)

    # M1 cross-drama CCA Top-16 donors
    bank = build_m1_bank_and_donors(tr_d, va_d, te_d, device, train_gids=tr_g,
                                    gamma=PLAN['cca_gamma'], cca_dim=PLAN['cca_dim'],
                                    k=PLAN['k'], temp=PLAN['retrieval_temp'])

    # Train S3-X (3 seeds, 18 epochs)
    val_cores, param_count = train_s3x_3seed(make_net, backend, tr_d, va_d, bank, out_dir, device)

    val_y = va_d['labels'].numpy().astype(int)
    te_y = te_d['labels'].numpy().astype(int)
    tr_y = tr_d['labels'].numpy().astype(int)

    cfg = fit_q0_config(val_cores, bank['va_knn'], val_m3, val_y, tr_y, has_m3=True)
    cfg['cell'] = f'm3ed_{bb}'
    cfg['params'] = int(param_count)
    write_json(out_dir / 'config.json', cfg)

    lock_files = {fn: sha256(out_dir / fn) for s in (1, 2, 3) for fn in (f's{s}.pt', f's{s}_valid.npz')}
    lock_files['config.json'] = sha256(out_dir / 'config.json')
    write_json(out_dir / 'LOCK.json', dict(cell=f'm3ed_{bb}', files=lock_files, timestamp=time.strftime('%Y-%m-%d %H:%M:%S')))

    test_cores = []
    for s in (1, 2, 3):
        net = make_net().to(device)
        net.load_state_dict(torch.load(out_dir / f's{s}.pt', map_location=device, weights_only=True))
        te_p = predict_s3x(net, backend, bank, te_d, bank['te_lookup'], device)
        np.savez_compressed(out_dir / f's{s}_test.npz', core=te_p.astype(np.float32), prior=bank['te_knn'].astype(np.float32))
        test_cores.append(te_p)
    test_cores = np.stack(test_cores, axis=0)

    dec = apply_q0_config(test_cores, bank['te_knn'], test_m3, cfg)
    c0_b = c0_test > 0.25

    res = dict(
        cell=f'm3ed_{bb}',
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
    print(f'=== DONE m3ed_{bb} ({res["elapsed_sec"]}s) ===', flush=True)
    for k in ('C0', 'S3X_A', 'S3X_Q0B', 'S3X_Q0C'):
        m = res[k]
        print(f'  {k:8s}: Micro={m["Micro"]:.3f} Macro={m["Macro"]:.3f} Multi={m["Multi"]:.3f} FP={m["FP"]:.1f} FP_pair={m["FalsePairs"]:.1f} CoRec={m["CoRec"]:.3f} NT_Co={m["NT_Co"]:.3f} mAP={m["mAP"]:.3f}', flush=True)


if __name__ == '__main__':
    main()
