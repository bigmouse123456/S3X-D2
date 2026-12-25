"""Exp 4 (P1): M1 Retrieval Quality, Reconstruction Quality, and Top-K Sensitivity (K in {1,4,8,16,32,64}).

Evaluates on the 3 representative cells:
  - mosei768_unaligned_carat
  - mosei768_aligned_tailor
  - m3ed_tailor

Part 4.1: Retrieval & Reconstruction Quality comparison across 5 methods:
  1. Random (uniform random K=16 training donors)
  2. Mean Feature (training modality mean feature, training label prior)
  3. Raw Cosine (visible modality cosine similarity in backbone feature space, K=16, temp=0.07)
  4. CCA Retrieval (48-d regularized MCCA visible-view cosine, K=16, temp=0.07, weighted donor feature avg)
  5. CCA + Reconstruction (48-d MCCA retrieval + trained OrigM1 cross_base linear reconstruction)
  Metrics: Donor Label Cosine ↑, Donor Label Jaccard ↑, Reconstruction Cosine ↑, Recon MSE ↓, kNN mAP ↑, Full M1 mAP ↑.

Part 4.2: Top-K Sensitivity for K in {1, 4, 8, 16, 32, 64} under CCA Retrieval + Reconstruction.
Runs on GPU 2 (cuda:2).
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import average_precision_score

DIR = Path(__file__).resolve().parent
ROOT = DIR.parent
S3X = ROOT / 's3x_all_matrix'
SER_DIR = ROOT / 'serial_m1_m2_phase2'

for p in (S3X, SER_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import core as c
from data_loader import CELL_META, get_archived_lam_and_prior, load_cell_test

CELLS_3 = ('mosei768_unaligned_carat', 'mosei768_aligned_tailor', 'm3ed_tailor')
KS = (1, 4, 8, 16, 32, 64)
DEV = torch.device('cuda:0')
torch.set_num_threads(2)


def write_csv(path: Path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def compute_map(p_6, y_np):
    # p_6: [6, N, L], y_np: [N, L]
    yb = (y_np == 1)
    aps = []
    for ci in range(6):
        for li in range(y_np.shape[1]):
            if yb[:, li].sum() > 0:
                aps.append(average_precision_score(yb[:, li], p_6[ci, :, li]) * 100.0)
    return float(np.mean(aps))


def label_sim_metrics(p_vote_6, y_np):
    """Donor Label Cosine similarity and soft Jaccard vs query ground-truth label vector."""
    # p_vote_6: [6, N, L], y_np: [N, L]
    y_f = y_np.astype(np.float64)
    nonempty = (y_f.sum(axis=-1) > 0)
    y_ne = y_f[nonempty]
    y_norm = np.linalg.norm(y_ne, axis=-1).clip(1e-8)
    cos_list, jac_list = [], []
    for ci in range(6):
        pv = p_vote_6[ci, nonempty].astype(np.float64)
        pv_norm = np.linalg.norm(pv, axis=-1).clip(1e-8)
        cos = ((pv * y_ne).sum(axis=-1) / (pv_norm * y_norm)).mean()
        # Soft Jaccard (Ruzicka similarity): sum(min(p,y)) / sum(max(p,y))
        num = np.minimum(pv, y_ne).sum(axis=-1)
        den = np.maximum(pv, y_ne).sum(axis=-1).clip(1e-8)
        jac = (num / den).mean()
        cos_list.append(cos)
        jac_list.append(jac)
    return float(np.mean(cos_list)), float(np.mean(jac_list))


@torch.no_grad()
def eval_missing_recon_quality(recon_6, gt_feats, tr_mean, fix6_masks):
    """Compute Raw Cosine ↑, Centered Cosine ↑ (after subtracting train mean), and MSE ↓ on missing modalities."""
    cos_vals, ccos_vals, mse_vals = [], [], []
    for ci in range(6):
        mb = fix6_masks[ci]
        for mi in range(3):
            if not bool(mb[mi]):
                r = recon_6[ci, :, mi, :]
                g = gt_feats[:, mi, :]
                mu = tr_mean[0, mi, :]
                cos = F.cosine_similarity(r, g, dim=-1).mean().item()
                rc, gc = r - mu, g - mu
                if rc.norm(dim=-1).max().item() < 1e-8:
                    ccos = 0.0
                else:
                    ccos = F.cosine_similarity(rc, gc, dim=-1).mean().item()
                mse = F.mse_loss(r, g).item()
                cos_vals.append(cos)
                ccos_vals.append(ccos)
                mse_vals.append(mse)
    return float(np.mean(cos_vals)), float(np.mean(ccos_vals)), float(np.mean(mse_vals))


@torch.no_grad()
def retrieve_topk(tr_v_list, te_v_list, fix6_masks, k: int, temp: float = 0.07):
    """Compute Top-K donor indices [6, N_te, K] and softmax weights [6, N_te, K] from normalized view lists."""
    N_te = te_v_list[0].shape[0]
    tr_n = [F.normalize(v, dim=-1) for v in tr_v_list]
    te_n = [F.normalize(v, dim=-1) for v in te_v_list]
    sel_all = torch.empty((6, N_te, k), dtype=torch.long, device=DEV)
    w_all = torch.empty((6, N_te, k), dtype=torch.float32, device=DEV)
    for ci in range(6):
        mb = fix6_masks[ci]
        vis = [mi for mi in range(3) if bool(mb[mi])]
        for st_i in range(0, N_te, 512):
            en_i = min(N_te, st_i + 512)
            sim = sum(te_n[mi][st_i:en_i] @ tr_n[mi].T for mi in vis) / float(len(vis))
            topv, topi = sim.topk(k, dim=-1)
            sel_all[ci, st_i:en_i] = topi
            w_all[ci, st_i:en_i] = F.softmax(topv / temp, dim=-1)
    return sel_all, w_all


@torch.no_grad()
def run_m1_with_custom_lookup(m1_net, te_d, bank, sel_6, w_6, fix6_masks, lam6):
    """Run frozen OrigM1 (seed 1) with custom donor lookup (sel_6, w_6) -> returns recon_6, knn_6, core_6, m1_6."""
    feats = te_d['features'].float().to(DEV)
    zeros = te_d['zero'].float().to(DEV)
    tr_y = bank['train_labels'].to(DEV)
    N = len(feats)
    D = feats.flatten(2).shape[-1]
    L = tr_y.shape[1]

    recon_6 = torch.empty((6, N, 3, D), dtype=torch.float32, device=DEV)
    knn_6 = np.zeros((6, N, L), dtype=np.float32)
    core_6 = np.zeros((6, N, L), dtype=np.float32)
    m1_6 = np.zeros((6, N, L), dtype=np.float32)

    for ci in range(6):
        mb = fix6_masks[ci]
        lv = float(lam6[ci])
        for st_i in range(0, N, 512):
            en_i = min(N, st_i + 512)
            idx_v = torch.arange(st_i, en_i, device=DEV)
            m_b = mb[None].expand(len(idx_v), -1)
            x_in = torch.where(m_b[..., None, None], feats[idx_v], zeros[idx_v])
            sel_b, w_b = sel_6[ci, idx_v], w_6[ci, idx_v]
            m1_net.lookup = (sel_b, w_b)
            det = m1_net(x_in, m_b, bank, return_details=True)
            m1_net.lookup = None
            recon_6[ci, st_i:en_i] = det['recon'].flatten(2)
            pk = (w_b[..., None] * tr_y[sel_b]).sum(dim=1)
            pc = det['final']
            knn_6[ci, st_i:en_i] = pk.cpu().numpy()
            core_6[ci, st_i:en_i] = pc.cpu().numpy()
            m1_6[ci, st_i:en_i] = ((1.0 - lv) * pc + lv * pk).cpu().numpy()
    return recon_6, knn_6, core_6, m1_6


def main():
    t0 = time.time()
    print('=== Exp 4: M1 Retrieval & Reconstruction Quality + Top-K Sensitivity (GPU 2) ===', flush=True)
    fix6_masks = torch.stack([c.MODE_MASKS[cn] for cn in c.FIX6]).to(DEV)
    qual_rows = []
    topk_rows = []

    for cell in CELLS_3:
        print(f'\n--- Cell: {cell} ---', flush=True)
        cell_d = load_cell_test(cell, DEV)
        meta = cell_d['meta']
        lam_raw, prior, _ = get_archived_lam_and_prior(cell)
        lam_arr = np.asarray(lam_raw, dtype=np.float32)
        lam6 = np.repeat(lam_arr[0], 6 // lam_arr.shape[1])
        tr_d, te_d, bank = cell_d['tr_d'], cell_d['te_d'], cell_d['bank']
        y_te = te_d['labels'].numpy().astype(int)

        tr_flat = tr_d['features'].float().flatten(2).to(DEV)  # [N_tr, 3, D]
        te_flat = te_d['features'].float().flatten(2).to(DEV)  # [N_te, 3, D]
        tr_y = bank['train_labels'].to(DEV)
        N_tr, N_te = len(tr_flat), len(te_flat)

        # Load frozen OrigM1 seed 1
        m1_net = cell_d['make_net']().to(DEV)
        m1_net.load_state_dict(torch.load(meta['m1_dir'] / 's1.pt', map_location=DEV, weights_only=True), strict=True)
        m1_net.eval()

        # Fit 48-d MCCA projections on train to support arbitrary K in {1,4,8,16,32,64}
        tr_views = [tr_flat[:, mi, :] for mi in range(3)]
        te_views = [te_flat[:, mi, :] for mi in range(3)]
        cca_mu, cca_W = c.fit_cca_48(tr_views, gamma=c.PLAN['cca_gamma'], dim=c.PLAN['cca_dim'], device=DEV)
        tr_cca = [((tr_views[mi].float() - cca_mu[mi].to(DEV).float()) @ cca_W[mi].to(DEV).float()) for mi in range(3)]
        te_cca = [((te_views[mi].float() - cca_mu[mi].to(DEV).float()) @ cca_W[mi].to(DEV).float()) for mi in range(3)]

        tr_mean = tr_flat.mean(dim=0, keepdim=True)  # [1, 3, D]
        prior_prob = tr_y.mean(dim=0).cpu().numpy()

        # 1. Random donors (K=16)
        gen = torch.Generator(device=DEV).manual_seed(126)
        sel_rnd = torch.randint(0, N_tr, (6, N_te, 16), generator=gen, device=DEV)
        w_rnd = torch.full((6, N_te, 16), 1.0 / 16.0, device=DEV)
        rec_rnd = torch.stack([(w_rnd[ci, :, :, None, None] * tr_flat[sel_rnd[ci]]).sum(dim=1) for ci in range(6)])
        knn_rnd = np.stack([(w_rnd[ci, :, :, None] * tr_y[sel_rnd[ci]]).sum(dim=1).cpu().numpy() for ci in range(6)])
        cos_r, ccos_r, mse_r = eval_missing_recon_quality(rec_rnd, te_flat, tr_mean, fix6_masks)
        lcos_r, ljac_r = label_sim_metrics(knn_rnd, y_te)
        _, _, _, m1_rnd = run_m1_with_custom_lookup(m1_net, te_d, bank, sel_rnd, w_rnd, fix6_masks, lam6)
        qual_rows.append(dict(cell=cell, method='Random', donor_lbl_cos=round(lcos_r, 4), donor_lbl_jac=round(ljac_r, 4),
                              recon_cos=round(cos_r, 4), centered_cos=round(ccos_r, 4), recon_mse=round(mse_r, 4),
                              knn_mAP=round(compute_map(knn_rnd, y_te), 3), m1_mAP=round(compute_map(m1_rnd, y_te), 3)))

        # 2. Mean Feature (train mean per modality, train label prior prob)
        rec_mean = tr_mean[None].expand(6, N_te, 3, -1)
        knn_mean = np.broadcast_to(prior_prob[None, None, :], (6, N_te, len(prior_prob))).copy()
        cos_m, ccos_m, mse_m = eval_missing_recon_quality(rec_mean, te_flat, tr_mean, fix6_masks)
        lcos_m, ljac_m = label_sim_metrics(knn_mean, y_te)
        qual_rows.append(dict(cell=cell, method='Mean_Feature', donor_lbl_cos=round(lcos_m, 4), donor_lbl_jac=round(ljac_m, 4),
                              recon_cos=round(cos_m, 4), centered_cos=round(ccos_m, 4), recon_mse=round(mse_m, 4),
                              knn_mAP=round(compute_map(knn_mean, y_te), 3), m1_mAP=np.nan))

        # 3. Raw Cosine Retrieval (K=16, weighted donor average)
        sel_raw, w_raw = retrieve_topk(tr_views, te_views, fix6_masks, k=16, temp=c.PLAN['retrieval_temp'])
        rec_raw = torch.stack([(w_raw[ci, :, :, None, None] * tr_flat[sel_raw[ci]]).sum(dim=1) for ci in range(6)])
        knn_raw = np.stack([(w_raw[ci, :, :, None] * tr_y[sel_raw[ci]]).sum(dim=1).cpu().numpy() for ci in range(6)])
        cos_rw, ccos_rw, mse_rw = eval_missing_recon_quality(rec_raw, te_flat, tr_mean, fix6_masks)
        lcos_rw, ljac_rw = label_sim_metrics(knn_raw, y_te)
        _, _, _, m1_raw = run_m1_with_custom_lookup(m1_net, te_d, bank, sel_raw, w_raw, fix6_masks, lam6)
        qual_rows.append(dict(cell=cell, method='Raw_Cosine', donor_lbl_cos=round(lcos_rw, 4), donor_lbl_jac=round(ljac_rw, 4),
                              recon_cos=round(cos_rw, 4), centered_cos=round(ccos_rw, 4), recon_mse=round(mse_rw, 4),
                              knn_mAP=round(compute_map(knn_raw, y_te), 3), m1_mAP=round(compute_map(m1_raw, y_te), 3)))

        # 4. CCA Retrieval (K=16, raw donor feature average WITHOUT cross_base)
        sel_cca16, w_cca16 = retrieve_topk(tr_cca, te_cca, fix6_masks, k=16, temp=c.PLAN['retrieval_temp'])
        rec_cca_avg = torch.stack([(w_cca16[ci, :, :, None, None] * tr_flat[sel_cca16[ci]]).sum(dim=1) for ci in range(6)])
        knn_cca16 = np.stack([(w_cca16[ci, :, :, None] * tr_y[sel_cca16[ci]]).sum(dim=1).cpu().numpy() for ci in range(6)])
        cos_c16, ccos_c16, mse_c16 = eval_missing_recon_quality(rec_cca_avg, te_flat, tr_mean, fix6_masks)
        lcos_c16, ljac_c16 = label_sim_metrics(knn_cca16, y_te)
        qual_rows.append(dict(cell=cell, method='CCA_Retrieval', donor_lbl_cos=round(lcos_c16, 4), donor_lbl_jac=round(ljac_c16, 4),
                              recon_cos=round(cos_c16, 4), centered_cos=round(ccos_c16, 4), recon_mse=round(mse_c16, 4),
                              knn_mAP=round(compute_map(knn_cca16, y_te), 3), m1_mAP=np.nan))

        # 5. CCA + Reconstruction (K=16, with trained cross_base linear adapter)
        rec_cb16, _, _, m1_cb16 = run_m1_with_custom_lookup(m1_net, te_d, bank, sel_cca16, w_cca16, fix6_masks, lam6)
        cos_cb, ccos_cb, mse_cb = eval_missing_recon_quality(rec_cb16, te_flat, tr_mean, fix6_masks)
        qual_rows.append(dict(cell=cell, method='CCA_plus_Recon', donor_lbl_cos=round(lcos_c16, 4), donor_lbl_jac=round(ljac_c16, 4),
                              recon_cos=round(cos_cb, 4), centered_cos=round(ccos_cb, 4), recon_mse=round(mse_cb, 4),
                              knn_mAP=round(compute_map(knn_cca16, y_te), 3), m1_mAP=round(compute_map(m1_cb16, y_te), 3)))

        # Part 4.2: Top-K Sensitivity K in {1, 4, 8, 16, 32, 64}
        for k in KS:
            sel_k, w_k = retrieve_topk(tr_cca, te_cca, fix6_masks, k=k, temp=c.PLAN['retrieval_temp'])
            rec_k, knn_k, core_k, m1_k = run_m1_with_custom_lookup(m1_net, te_d, bank, sel_k, w_k, fix6_masks, lam6)
            cos_k, ccos_k, mse_k = eval_missing_recon_quality(rec_k, te_flat, tr_mean, fix6_masks)
            lcos_k, ljac_k = label_sim_metrics(knn_k, y_te)
            topk_rows.append(dict(
                cell=cell, K=k,
                donor_lbl_cos=round(lcos_k, 4), donor_lbl_jac=round(ljac_k, 4),
                recon_cos=round(cos_k, 4), centered_cos=round(ccos_k, 4), recon_mse=round(mse_k, 4),
                knn_mAP=round(compute_map(knn_k, y_te), 3),
                core_mAP=round(compute_map(core_k, y_te), 3),
                m1_mAP=round(compute_map(m1_k, y_te), 3),
            ))
        print(f'  [{cell}] done ({time.time()-t0:.1f}s)', flush=True)

    # Mean across 3 cells
    for m in ('Random', 'Mean_Feature', 'Raw_Cosine', 'CCA_Retrieval', 'CCA_plus_Recon'):
        sub = [r for r in qual_rows if r['method'] == m]
        row = dict(cell='MEAN_3CELL', method=m)
        for k in ('donor_lbl_cos', 'donor_lbl_jac', 'recon_cos', 'centered_cos', 'recon_mse', 'knn_mAP', 'm1_mAP'):
            vs = [r[k] for r in sub if not np.isnan(r[k])]
            row[k] = round(float(np.mean(vs)), 4) if vs else np.nan
        qual_rows.append(row)

    for k in KS:
        sub = [r for r in topk_rows if r['K'] == k]
        row = dict(cell='MEAN_3CELL', K=k)
        for f in ('donor_lbl_cos', 'donor_lbl_jac', 'recon_cos', 'centered_cos', 'recon_mse', 'knn_mAP', 'core_mAP', 'm1_mAP'):
            row[f] = round(float(np.mean([r[f] for r in sub])), 4)
        topk_rows.append(row)

    write_csv(DIR / 'exp4_m1_retrieval_quality.csv', qual_rows)
    write_csv(DIR / 'exp4_m1_topk_sensitivity.csv', topk_rows)

    print('\n=== Exp 4.1: Retrieval & Reconstruction Quality (MEAN_3CELL) ===')
    for r in qual_rows:
        if r['cell'] == 'MEAN_3CELL':
            print(f"  {r['method']:15s}: LblCos={r['donor_lbl_cos']:.4f} LblJac={r['donor_lbl_jac']:.4f} "
                  f"CtrCos={r['centered_cos']:.4f} MSE={r['recon_mse']:.4f} kNN_mAP={r['knn_mAP']:.3f} M1_mAP={r['m1_mAP']}")
    print('\n=== Exp 4.2: Top-K Sensitivity (MEAN_3CELL) ===')
    for r in topk_rows:
        if r['cell'] == 'MEAN_3CELL':
            print(f"  K={r['K']:2d}: LblCos={r['donor_lbl_cos']:.4f} RecCos={r['recon_cos']:.4f} "
                  f"MSE={r['recon_mse']:.4f} kNN_mAP={r['knn_mAP']:.3f} M1_mAP={r['m1_mAP']:.3f}")
    print(f'\nExp 4 finished in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
