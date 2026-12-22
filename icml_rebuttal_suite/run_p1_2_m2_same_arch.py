"""ICML Rebuttal Suite — Part 2 (P1-2): M2 Same-Architecture Historical Content Ablation.

Directly isolates historical semantic content from residual network capacity (ctx_mlp + gate) on:
  - MOSEI Aligned 768-d (TAILOR) — using exact core.CleanCtxHead
  - M3ED Strict Causal 7-cls (CARAT, LDDU, TAILOR) — using exact core.CleanCtxHead

Two new controls matching the EXACT same CleanCtxHead architecture, parameter count, & active residual path:
  1. CrossSource_Matched (Zero retraining, 10 random cross-video / cross-drama matched-K replacements):
       Keep trained Clean_Causal{1,2,3}.pt weights, keep exact has_nb & neighbor count K_i,
       replace neighbor utterances with utterances from OTHER videos / dramas.
  2. ZeroHist_SameArch (3-seed fresh training, 20 epochs, exact same CleanCtxHead & BCE loss):
       Keep ctx_mlp & gate active (exact same has_nb flag, exact same parameter count & optimizer),
       but strictly zero out historical features & scores (h_bar = 0, s_bar = 0) during training & inference!

Strict validation-only Q0C fitting -> p1_2_LOCK.json -> single-pass test evaluation + 2,000-resample grouped Bootstrap.
"""
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path('/home/lyz/CARAT_research_20261213')
OUT = ROOT / 'icml_rebuttal_suite/p1_2_m2_same_arch'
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


class ZeroHistCleanCtxHead(c_mod.CleanCtxHead):
    """Exact same CleanCtxHead architecture & parameter count, keeping ctx_mlp & gate active with h_bar=0, s_bar=0."""

    def forward(self, x_list, mask, nb_x_lists, nb_valid):
        h, s_loc = self.encode(x_list, mask)
        has_nb = (nb_valid.sum(dim=1, keepdim=True) > 0).float()
        h_bar = torch.zeros_like(h)
        s_bar = torch.zeros_like(s_loc)
        ctx_in = torch.cat([h, h_bar, s_bar, mask, has_nb], dim=-1)
        delta = self.ctx_mlp(ctx_in) * has_nb
        return s_loc + self.gate[None, :] * delta


def train_zero_hist_3seed(tr_raw, va_raw, te_raw, out_dir: Path, device):
    """Train 3-seed ZeroHistCleanCtxHead with exact same hyperparameters as core.train_clean_m3_3seed."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Standardize T/A/V using train stats (exact match to core.train_clean_m3_3seed)
    tr_x, va_x, te_x = [], [], []
    dims = []
    for k in ('T', 'A', 'V'):
        mu = tr_raw[k].mean(0, keepdims=True)
        sd = tr_raw[k].std(0, keepdims=True) + 1e-6
        tr_x.append(torch.tensor(np.clip((tr_raw[k] - mu) / sd, -10, 10), dtype=torch.float32))
        va_x.append(torch.tensor(np.clip((va_raw[k] - mu) / sd, -10, 10), dtype=torch.float32))
        te_x.append(torch.tensor(np.clip((te_raw[k] - mu) / sd, -10, 10), dtype=torch.float32))
        dims.append(tr_raw[k].shape[1])

    L = tr_raw['y'].shape[1]
    tr_y = torch.tensor(tr_raw['y'], dtype=torch.float32)
    va_y = torch.tensor(va_raw['y'], dtype=torch.float32)
    tr_nbv = torch.tensor(tr_raw['nb_val'], dtype=torch.float32)
    va_nbv = torch.tensor(va_raw['nb_val'], dtype=torch.float32)
    te_nbv = torch.tensor(te_raw['nb_val'], dtype=torch.float32)

    val_preds, test_preds = [], []
    for seed in (1, 2, 3):
        c_mod.set_seed(seed)
        net = ZeroHistCleanCtxHead(dims, L).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        rng = np.random.default_rng(seed + 100)
        n = len(tr_y)
        best_loss = 1e9
        best_sd = None
        for ep in range(1, 21):
            net.train()
            perm = torch.randperm(n)
            for idx in perm.split(128):
                xb = [t[idx].to(device) for t in tr_x]
                yb = tr_y[idx].to(device)
                nbv = tr_nbv[idx].to(device)
                m = c_mod.sample_u2_masks(len(idx), rng, device).float()
                opt.zero_grad(set_to_none=True)
                logits = net(xb, m, None, nbv)
                loss = F.binary_cross_entropy_with_logits(logits, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            # Validation BCE loss across FIX6
            net.eval()
            v_losses = []
            with torch.no_grad():
                for cn in c_mod.FIX6:
                    m_c = c_mod.MODE_MASKS[cn].float().to(device)
                    for idx in torch.arange(len(va_y)).split(512):
                        xb = [t[idx].to(device) for t in va_x]
                        logits = net(xb, m_c.expand(len(idx), 3), None, va_nbv[idx].to(device))
                        v_losses.append(F.binary_cross_entropy_with_logits(logits, va_y[idx].to(device)).item())
            vl = float(np.mean(v_losses))
            if vl < best_loss:
                best_loss = vl
                best_sd = {k: v.cpu().clone() for k, v in net.state_dict().items()}

        torch.save(best_sd, out_dir / f'ZeroHist{seed}.pt')
        net.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
        net.eval()
        for sp_name, sp_x, sp_nbv, store in (('valid', va_x, va_nbv, val_preds), ('test', te_x, te_nbv, test_preds)):
            cond_p = []
            with torch.no_grad():
                for cn in c_mod.FIX6:
                    m_c = c_mod.MODE_MASKS[cn].float().to(device)
                    ch = []
                    for idx in torch.arange(len(sp_nbv)).split(512):
                        xb = [t[idx].to(device) for t in sp_x]
                        ch.append(torch.sigmoid(net(xb, m_c.expand(len(idx), 3), None, sp_nbv[idx].to(device))).cpu().numpy())
                    cond_p.append(np.concatenate(ch, axis=0))
            arr = np.stack(cond_p, axis=0).astype(np.float32)
            np.savez_compressed(out_dir / f'ZeroHist{seed}_{sp_name}.npz', p=arr)
            store.append(arr)
    return np.stack(val_preds, axis=0), np.stack(test_preds, axis=0)


@torch.no_grad()
def eval_cross_source_matched(m3_ckpt_dir: Path, tr_raw, te_raw, device, n_reps=10):
    """Keep trained Clean_Causal{1,2,3}.pt weights & exact has_nb/K_i, replace history with OTHER video/drama."""
    tr_x_mu, tr_x_sd, te_x = [], [], []
    dims = []
    for k in ('T', 'A', 'V'):
        mu = tr_raw[k].mean(0, keepdims=True)
        sd = tr_raw[k].std(0, keepdims=True) + 1e-6
        te_x.append(torch.tensor(np.clip((te_raw[k] - mu) / sd, -10, 10), dtype=torch.float32))
        dims.append(tr_raw[k].shape[1])
    L = tr_raw['y'].shape[1]
    nb_val = torch.tensor(te_raw['nb_val'], dtype=torch.float32)
    groups = np.asarray(te_raw['g'])
    N = len(groups)
    # Precompute cross-group candidate pools
    other_pools = {g: np.where(groups != g)[0] for g in set(groups)}

    nets = []
    for s in (1, 2, 3):
        net = c_mod.CleanCtxHead(dims, L).to(device).eval()
        net.load_state_dict(torch.load(m3_ckpt_dir / f'Clean_Causal{s}.pt', map_location=device, weights_only=True), strict=True)
        nets.append(net)

    rep_preds = []
    rng = np.random.default_rng(2026)
    for rep in range(n_reps):
        # Sample 2 cross-source neighbors for every utterance (matching exact nb_val!)
        cross_idx = np.zeros((N, 2), dtype=np.int64)
        for i in range(N):
            pool = other_pools[groups[i]]
            cross_idx[i] = rng.choice(pool, size=2, replace=False)
        c_idx_t = torch.tensor(cross_idx, dtype=torch.long)

        seed_ps = []
        for net in nets:
            cond_p = []
            for cn in c_mod.FIX6:
                m_c = c_mod.MODE_MASKS[cn].float().to(device)
                ch = []
                for idx in torch.arange(N).split(512):
                    xb = [t[idx].to(device) for t in te_x]
                    nb_b = [t[c_idx_t[idx]].to(device) for t in te_x]
                    ch.append(torch.sigmoid(net(xb, m_c.expand(len(idx), 3), nb_b, nb_val[idx].to(device))).cpu().numpy())
                cond_p.append(np.concatenate(ch, axis=0))
            seed_ps.append(np.stack(cond_p, axis=0))
        rep_preds.append(np.stack(seed_ps, axis=0).astype(np.float32))
    return rep_preds  # list of 10 arrays, each [3, 6, N, L]


def main():
    t0 = time.time()
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(1500 * (1024 ** 2) / torch.cuda.get_device_properties(0).total_memory)
    print(f'=== [P1-2] M2 Same-Architecture History Content Ablation (device={device}) ===', flush=True)

    # 1. Load M3ED strict non-overlapping raw data
    ann = json.loads(Path('/home/lyz/datasets/M3ED/official/annotation.json').read_text())
    ann_idx = {uk: (dr, dk, oi, parse_m3ed_time(uv['StartTime']), parse_m3ed_time(uv['EndTime']))
               for dr, dlgs in ann.items() for dk, dv in dlgs.items() for oi, (uk, uv) in enumerate(dv['Dialog'].items())}
    m3_raw = {}
    for sp in ('train', 'valid', 'test'):
        d = np.load(ROOT / f'utt_{sp}.npz', allow_pickle=True)
        nb_i, nb_v, _ = build_strict_m3ed_neighbors(d['id'], ann_idx, max_k=2)
        m3_raw[sp] = dict(T=d['T'].astype(np.float32), A=d['A'].astype(np.float32), V=d['V'].astype(np.float32),
                          y=d['y'].astype(np.float32), g=d['g'], nb_idx=nb_i, nb_val=nb_v)

    # 2. Load MOSEI Aligned 768-d raw data (same as paper_final_9cell/run_aligned_tailor768_clean.py)
    import pickle
    with open('/home/lyz/datasets/CMU-MOSEI/mmsa_bert/Processed/aligned_50.pkl', 'rb') as f:
        apkl = pickle.load(f)
    mo_raw = {}
    for sp in ('train', 'valid', 'test'):
        ref = np.load(ROOT / f'mo_{sp}.npz', allow_pickle=True)
        v = apkl[sp]
        T = np.nan_to_num(v['text'].astype(np.float32)).mean(axis=1)
        A = np.nan_to_num(v['audio'].astype(np.float32)).mean(axis=1)
        V = np.nan_to_num(v['vision'].astype(np.float32)).mean(axis=1)
        with open('/home/lyz/LDDU/dataset/dataset1/label.csv') as cf:
            rows_csv = [r for r in csv.DictReader(cf) if r['mode'] == sp]
        assert np.array_equal(np.array([r['video_id'] for r in rows_csv]), ref['g']), f'Video ID mismatch on {sp}'
        st_t = np.array([float(r['start_time']) for r in rows_csv], dtype=np.float64)
        en_t = np.array([float(r['end_time']) for r in rows_csv], dtype=np.float64)
        nb_i, nb_v = c_mod.build_causal_neighbors(ref['g'], st_t, en_t, max_k=2)
        mo_raw[sp] = dict(T=T, A=A, V=V, y=ref['y'].astype(np.float32), g=ref['g'], nb_idx=nb_i, nb_val=nb_v)
    del apkl

    # Train 3-seed ZeroHist_SameArch on BOTH M3ED & MOSEI Aligned!
    print('  Training ZeroHist_SameArch (3 seeds) on M3ED...', flush=True)
    zh_m3_va, zh_m3_te = train_zero_hist_3seed(m3_raw['train'], m3_raw['valid'], m3_raw['test'], OUT / 'm3ed_zerohist', device)
    print('  Training ZeroHist_SameArch (3 seeds) on MOSEI Aligned...', flush=True)
    zh_mo_va, zh_mo_te = train_zero_hist_3seed(mo_raw['train'], mo_raw['valid'], mo_raw['test'], OUT / 'mosei_aligned_zerohist', device)

    # Run 10-rep CrossSource_Matched inference (same weights, same has_nb, other video/drama history)
    print('  Running 10-rep CrossSource_Matched on M3ED & MOSEI Aligned...', flush=True)
    cs_m3_reps = eval_cross_source_matched(ROOT / 'paper_final_9cell/m3ed_strict_m3', m3_raw['train'], m3_raw['test'], device, n_reps=10)
    cs_mo_reps = eval_cross_source_matched(ROOT / 'paper_final_9cell/mosei768_aligned_tailor/m3', mo_raw['train'], mo_raw['test'], device, n_reps=10)

    # Phase 1: Validation-only fit for ZeroHist_SameArch on 4 cells (Aligned TAILOR, M3ED CARAT/LDDU/TAILOR)
    cells = [
        ('mosei768_aligned_tailor', 'mo', zh_mo_va, zh_mo_te, cs_mo_reps),
        ('m3ed_carat', 'utt', zh_m3_va, zh_m3_te, cs_m3_reps),
        ('m3ed_lddu', 'utt', zh_m3_va, zh_m3_te, cs_m3_reps),
        ('m3ed_tailor', 'utt', zh_m3_va, zh_m3_te, cs_m3_reps),
    ]
    zh_cfgs = {}
    lock_files = {'run_p1_2_m2_same_arch.py': sha256(ROOT / 'icml_rebuttal_suite/run_p1_2_m2_same_arch.py')}
    for k, ds, zva, _, _ in cells:
        y_tr = np.load(ROOT / f'{ds}_train.npz')['y'].astype(int)
        y_va = np.load(ROOT / f'{ds}_valid.npz')['y'].astype(int)
        orig_va = vf.dat(k, 'valid')
        zh_cfgs[k] = st.fit((orig_va[0], orig_va[1], zva), y_va, y_tr, True)
    (OUT / 'p1_2_config.json').write_text(json.dumps(zh_cfgs, indent=2))
    lock_files['p1_2_config.json'] = sha256(OUT / 'p1_2_config.json')
    for sub in ('m3ed_zerohist', 'mosei_aligned_zerohist'):
        for s in (1, 2, 3):
            lock_files[f'{sub}/ZeroHist{s}.pt'] = sha256(OUT / sub / f'ZeroHist{s}.pt')
            lock_files[f'{sub}/ZeroHist{s}_valid.npz'] = sha256(OUT / sub / f'ZeroHist{s}_valid.npz')
    (OUT / 'p1_2_LOCK.json').write_text(json.dumps(dict(timestamp=time.strftime('%Y-%m-%d %H:%M:%S'), files=lock_files), indent=2))
    print('  p1_2_LOCK.json written BEFORE test evaluation!', flush=True)

    # Phase 2: Single-pass test evaluation + 2,000-resample grouped Bootstrap
    rows = []
    for k, ds, _, zte, cs_reps in cells:
        y_te = np.load(ROOT / f'{ds}_test.npz')['y'].astype(int)
        g_raw = np.load(ROOT / f'{ds}_test.npz')['g']
        grp = st.draw(g_raw, False)

        orig_te = vf.dat(k, 'test')
        orig_cfg = vf.read(vf.O / (k + '.json'))['refit']

        # 1. Real NearestPast (Full locked)
        b_real, p_real = st.decode(orig_te, orig_cfg)['Q0C']
        m_real = st.boot(b_real, p_real, y_te, grp)

        # 2. ZeroHist_SameArch (retrained 3-seed same residual architecture, h_bar=0, s_bar=0)
        b_zh, p_zh = st.decode((orig_te[0], orig_te[1], zte), zh_cfgs[k])['Q0C']
        m_zh = st.boot(b_zh, p_zh, y_te, grp)
        ci_zh = st.delta(m_real, m_zh)

        # 3. CrossSource_Matched (10 reps, exact same orig_cfg weights/thresholds/w, other video/drama history)
        cs_mis, cs_mas, cs_maps = [], [], []
        for rep_h in cs_reps:
            b_cs, p_cs = st.decode((orig_te[0], orig_te[1], rep_h), orig_cfg)['Q0C']
            mi_c, ma_c = st.f1(b_cs, y_te)
            cs_mis.append(mi_c); cs_mas.append(ma_c)
        # Also bootstrap rep 0 for paired CI + report 10-rep mean!
        b_cs0, p_cs0 = st.decode((orig_te[0], orig_te[1], cs_reps[0]), orig_cfg)['Q0C']
        m_cs0 = st.boot(b_cs0, p_cs0, y_te, grp)
        ci_cs0 = st.delta(m_real, m_cs0)

        rec = dict(
            cell=k,
            Real_Micro=round(float(m_real['Micro'][0]), 3),
            Real_Macro=round(float(m_real['Macro'][0]), 3),
            Real_mAP=round(float(m_real['mAP'][0]), 3),
            ZeroHist_Micro=round(float(m_zh['Micro'][0]), 3),
            ZeroHist_Macro=round(float(m_zh['Macro'][0]), 3),
            ZeroHist_mAP=round(float(m_zh['mAP'][0]), 3),
            dMi_Real_vs_ZeroHist=round(float(ci_zh['Micro']['delta']), 3),
            lo_Mi_ZH=round(float(ci_zh['Micro']['lo']), 3),
            hi_Mi_ZH=round(float(ci_zh['Micro']['hi']), 3),
            sig_Mi_ZH=bool(ci_zh['Micro']['sig']),
            dMa_Real_vs_ZeroHist=round(float(ci_zh['Macro']['delta']), 3),
            sig_Ma_ZH=bool(ci_zh['Macro']['sig']),
            dmAP_Real_vs_ZeroHist=round(float(ci_zh['mAP']['delta']), 3),
            sig_mAP_ZH=bool(ci_zh['mAP']['sig']),
            CrossSrc10_Micro=round(float(np.mean(cs_mis)), 3),
            CrossSrc10_Macro=round(float(np.mean(cs_mas)), 3),
            dMi_Real_vs_CrossSrc10=round(float(m_real['Micro'][0] - np.mean(cs_mis)), 3),
            dMa_Real_vs_CrossSrc10=round(float(m_real['Macro'][0] - np.mean(cs_mas)), 3),
            sig_Mi_CS0=bool(ci_cs0['Micro']['sig']),
            sig_Ma_CS0=bool(ci_cs0['Macro']['sig']),
        )
        rows.append(rec)
        print(
            f'  [{k:24s}] Real={rec["Real_Micro"]:.3f}/{rec["Real_Macro"]:.3f} | '
            f'ZeroHist={rec["ZeroHist_Micro"]:.3f}/{rec["ZeroHist_Macro"]:.3f} '
            f'(dMi={rec["dMi_Real_vs_ZeroHist"]:+.3f}{"*" if rec["sig_Mi_ZH"] else " "} dMa={rec["dMa_Real_vs_ZeroHist"]:+.3f}{"*" if rec["sig_Ma_ZH"] else " "} dmAP={rec["dmAP_Real_vs_ZeroHist"]:+.3f}{"*" if rec["sig_mAP_ZH"] else " "}) | '
            f'CrossSrc10={rec["CrossSrc10_Micro"]:.3f}/{rec["CrossSrc10_Macro"]:.3f} '
            f'(dMi={rec["dMi_Real_vs_CrossSrc10"]:+.3f}{"*" if rec["sig_Mi_CS0"] else " "} dMa={rec["dMa_Real_vs_CrossSrc10"]:+.3f}{"*" if rec["sig_Ma_CS0"] else " "})',
            flush=True,
        )

    with (OUT / 'p1_2_results.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f'=== P1-2 DONE in {time.time()-t0:.1f}s ===', flush=True)


if __name__ == '__main__':
    main()
