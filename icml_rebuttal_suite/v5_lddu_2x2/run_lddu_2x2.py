"""Exp 2: Complete 2x2 Factorial Ablation (Mean vs CCA x No-kNN vs +kNN) on MOSEI Unaligned 768-d LDDU.

Proves that M1 CCA retrieved feature reconstruction complements kNN label voting on LDDU (not a TAILOR-only effect):
  1. Trains 3-seed LdduS3X with cross-video leave-own-video-out Mean Donor (exact donor.py recipe & core.train_s3x_3seed).
  2. Fits validation-only configs for Mean_noKNN, Mean+kNN, and CCA_noKNN (CCA+kNN uses locked refit).
  3. Writes LOCK.json BEFORE single-pass test evaluation + 2,000-resample video-grouped Bootstrap (seed=126).
"""
import csv
import hashlib
import inspect
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/home/lyz/CARAT_research_20261213')
OUT = ROOT / 'icml_rebuttal_suite/v5_lddu_2x2'
OUT.mkdir(parents=True, exist_ok=True)
MMSA_ROOT = Path('/home/lyz/CARAT_experiments/mmsa_bert768_u2_20261203_run1')

sys.path[:0] = [
    str(ROOT / 's3x_all_matrix_audit/nine'),
    str(ROOT / 's3x_all_matrix_audit'),
    str(ROOT / 's3x_all_matrix'),
    str(MMSA_ROOT),
]
import core as c_mod
import stats as st
import verify as vf


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_mean_bank(tr, g_tr, sp_cache, g_sp, device):
    """Exact cross-video leave-own-video-out Mean Donor bank (identical to supplement/donor.py)."""
    a = tr['features'].half()
    n = len(a)
    v = len(g_sp)
    assert set(g_tr).isdisjoint(g_sp)
    _, inv = np.unique(g_tr, return_inverse=True)
    ni = inv.max() + 1

    def look(idx):
        ix = torch.tensor(idx, device=device, dtype=torch.long)[None].expand(8, -1, -1)
        return ix, torch.full((1, 1, idx.shape[1]), 1.0 / idx.shape[1], device=device).expand_as(ix)

    vals = a.float().flatten(1)
    ix = torch.from_numpy(inv)
    agg = torch.zeros(ni, vals.shape[1]).index_add_(0, ix, vals)
    totals = vals.sum(0, keepdim=True)
    vals = torch.cat([(totals - agg) / (n - torch.bincount(ix))[:, None], totals / n]).reshape(-1, *a.shape[1:])
    ti = inv[:, None]
    vi = np.full((v, 1), ni)
    return dict(
        own_features=vals.to(device),
        base_rate=tr['labels'].float().mean(0).to(device),
        tr_lookup=look(ti),
        va_lookup=look(vi),
        va_knn=np.zeros((6, v, sp_cache['labels'].shape[-1]), dtype=np.float32),
    )


def main():
    t0 = time.time()
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(2400 * (1024 ** 2) / torch.cuda.get_device_properties(0).total_memory)
    print(f'=== Exp 2: MOSEI Unaligned 768-d LDDU 2x2 Factorial Ablation (device={device}) ===', flush=True)

    # 1. Load Unaligned 768-d LDDU backbone & LSR cache (exact same as run_mosei768.py)
    sys.argv = [sys.argv[0]]
    from run_bert768 import build_lddu_768
    model = build_lddu_768(aligned=False, device=device)
    ckpt = torch.load(MMSA_ROOT / 'unaligned/checkpoints/lddu_u2_rm.pt', map_location=device, weights_only=True)
    model.load_state_dict(ckpt, strict=False)
    model.eval().requires_grad_(False)
    cache = torch.load(MMSA_ROOT / 'unaligned/cache/lddu_lwr.pt', map_location='cpu', weights_only=True)
    tr, va, te = cache['train'], cache['valid'], cache['test']
    g_tr = np.load(ROOT / 'mo_train.npz', allow_pickle=True)['g']
    g_va = np.load(ROOT / 'mo_valid.npz', allow_pickle=True)['g']
    g_te = np.load(ROOT / 'mo_test.npz', allow_pickle=True)['g']
    y_tr = tr['labels'].numpy().astype(int)
    y_va = va['labels'].numpy().astype(int)
    y_te = te['labels'].numpy().astype(int)
    make_net = lambda: c_mod.LdduS3X(model, hidden=256, labels=6)

    # 2. Train 3-seed Mean Donor LdduS3X (exact core.train_s3x_3seed, 18 epochs)
    mean_dir = OUT / 'lddu_mean'
    mean_dir.mkdir(parents=True, exist_ok=True)
    bank_va = build_mean_bank(tr, g_tr, va, g_va, device)
    c_mod.train_s3x_3seed(make_net, None, tr, va, bank_va, mean_dir, device, seeds=(1, 2, 3))
    del bank_va
    torch.cuda.empty_cache()

    # 3. Validation-only fitting for Mean_noKNN, Mean+kNN, CCA_noKNN
    k = 'mosei768_unaligned_lddu'
    cca_va = vf.dat(k, 'valid')  # (cca_core, cca_knn, m2_ctx)
    mean_core_va = np.stack([np.load(mean_dir / f's{s}_valid.npz')['core'][:6] for s in (1, 2, 3)])

    # Helper: st.fit with kNN disabled (lam = 0)
    env_noknn = vars(st).copy()
    src_fit = inspect.getsource(st.fit)
    exec(src_fit[:src_fit.index(' lam=[]')] + ' lam=[[0.,0.] for _ in a]\n' + src_fit[src_fit.index(' base=fuse'):], env_noknn)

    cfgs = {
        'Mean_noKNN': env_noknn['fit']((mean_core_va, np.zeros_like(cca_va[1]), cca_va[2]), y_va, y_tr, True),
        'Mean+kNN': st.fit((mean_core_va, cca_va[1], cca_va[2]), y_va, y_tr, True),
        'CCA_noKNN': env_noknn['fit']((cca_va[0], np.zeros_like(cca_va[1]), cca_va[2]), y_va, y_tr, True),
        'CCA+kNN(Full)': vf.read(vf.O / (k + '.json'))['refit'],
    }
    (OUT / 'config.json').write_text(json.dumps(cfgs, indent=2))

    # Write LOCK.json BEFORE test inference!
    lock_files = {
        'run_lddu_2x2.py': sha256(OUT / 'run_lddu_2x2.py'),
        'config.json': sha256(OUT / 'config.json'),
    }
    for s in (1, 2, 3):
        lock_files[f'lddu_mean/s{s}.pt'] = sha256(mean_dir / f's{s}.pt')
        lock_files[f'lddu_mean/s{s}_valid.npz'] = sha256(mean_dir / f's{s}_valid.npz')
    (OUT / 'LOCK.json').write_text(json.dumps(dict(timestamp=time.strftime('%Y-%m-%d %H:%M:%S'), files=lock_files), indent=2))
    print('  LOCK.json written BEFORE test evaluation!', flush=True)

    # 4. Single-pass test inference for Mean Donor 3 seeds
    bank_te = build_mean_bank(tr, g_tr, te, g_te, device)
    mean_core_te_list = []
    for s in (1, 2, 3):
        net = make_net().to(device).eval()
        net.load_state_dict(torch.load(mean_dir / f's{s}.pt', map_location=device, weights_only=True), strict=True)
        p_te = c_mod.predict_s3x(net, None, bank_te, te, bank_te['va_lookup'], device)
        np.savez_compressed(mean_dir / f's{s}_test.npz', core=p_te.astype(np.float32), prior=bank_te['va_knn'])
        mean_core_te_list.append(p_te[:6])
    mean_core_te = np.stack(mean_core_te_list)
    del bank_te
    torch.cuda.empty_cache()

    # 5. Evaluate all 4 cells of the 2x2 factorial table + 2,000-resample grouped Bootstrap!
    cca_te = vf.dat(k, 'test')
    grp = st.draw(g_te, False)
    bundles_te = {
        'Mean_noKNN': (mean_core_te, np.zeros_like(cca_te[1]), cca_te[2]),
        'Mean+kNN': (mean_core_te, cca_te[1], cca_te[2]),
        'CCA_noKNN': (cca_te[0], np.zeros_like(cca_te[1]), cca_te[2]),
        'CCA+kNN(Full)': cca_te,
    }
    mets = {}
    rows_2x2 = []
    for arm_n, bun in bundles_te.items():
        b_m, p_m = st.decode(bun, cfgs[arm_n])['Q0C']
        mv = st.boot(b_m, p_m, y_te, grp)
        mets[arm_n] = mv
        rows_2x2.append(dict(
            cell=k, arm=arm_n,
            Micro=round(float(mv['Micro'][0]), 3),
            Macro=round(float(mv['Macro'][0]), 3),
            Multi=round(float(mv['Multi'][0]), 3),
            mAP=round(float(mv['mAP'][0]), 3),
            TruePairs=round(float(mv['TruePairs'][0]), 2),
            FalsePairs=round(float(mv['FalsePairs'][0]), 2),
        ))
        print(f'  [{arm_n:14s}] Mi={mv["Micro"][0]:.3f} Ma={mv["Macro"][0]:.3f} mAP={mv["mAP"][0]:.3f} TP={mv["TruePairs"][0]:.1f} FPair={mv["FalsePairs"][0]:.1f}', flush=True)

    rows_ci = []
    for cname, a_k, b_k in [
        ('CCA+kNN - Mean+kNN (Recon w/ kNN)', 'CCA+kNN(Full)', 'Mean+kNN'),
        ('CCA_noKNN - Mean_noKNN (Recon no kNN)', 'CCA_noKNN', 'Mean_noKNN'),
        ('Mean+kNN - Mean_noKNN (kNN on Mean)', 'Mean+kNN', 'Mean_noKNN'),
        ('CCA+kNN - CCA_noKNN (kNN on CCA)', 'CCA+kNN(Full)', 'CCA_noKNN'),
    ]:
        ci = st.delta(mets[a_k], mets[b_k])
        rows_ci.append(dict(
            cell=k, contrast=cname,
            dMi=round(float(ci['Micro']['delta']), 3), lo_Mi=round(float(ci['Micro']['lo']), 3), hi_Mi=round(float(ci['Micro']['hi']), 3), sig_Mi=bool(ci['Micro']['sig']),
            dMa=round(float(ci['Macro']['delta']), 3), lo_Ma=round(float(ci['Macro']['lo']), 3), hi_Ma=round(float(ci['Macro']['hi']), 3), sig_Ma=bool(ci['Macro']['sig']),
            dmAP=round(float(ci['mAP']['delta']), 3), lo_mAP=round(float(ci['mAP']['lo']), 3), hi_mAP=round(float(ci['mAP']['hi']), 3), sig_mAP=bool(ci['mAP']['sig']),
            dTP=round(float(ci['TruePairs']['delta']), 2), sig_TP=bool(ci['TruePairs']['sig']),
        ))
        print(
            f'  {cname:38s}: dMi={ci["Micro"]["delta"]:+.3f}{"*" if ci["Micro"]["sig"] else " "} [{ci["Micro"]["lo"]:+.3f},{ci["Micro"]["hi"]:+.3f}] | '
            f'dMa={ci["Macro"]["delta"]:+.3f}{"*" if ci["Macro"]["sig"] else " "} [{ci["Macro"]["lo"]:+.3f},{ci["Macro"]["hi"]:+.3f}] | '
            f'dmAP={ci["mAP"]["delta"]:+.3f}{"*" if ci["mAP"]["sig"] else " "} [{ci["mAP"]["lo"]:+.3f},{ci["mAP"]["hi"]:+.3f}]',
            flush=True,
        )

    for fn, rs in (('lddu_2x2_table.csv', rows_2x2), ('lddu_2x2_paired.csv', rows_ci)):
        with (OUT / fn).open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0].keys()))
            w.writeheader()
            w.writerows(rs)
    print(f'=== Exp 2 DONE in {time.time()-t0:.1f}s ===', flush=True)


if __name__ == '__main__':
    main()
