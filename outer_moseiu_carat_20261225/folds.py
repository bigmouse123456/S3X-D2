import sys,os,json,hashlib,fcntl
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
R=D.parent
EXP=R.parent/'CARAT_experiments'
M=EXP/'mmsa_bert768_u2_20261203_run1'
REF=EXP/'hyper_p1_u2_paper_ablation_3seed_20261129_run1/source_code'
sys.path.insert(0,str(M))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as fp:
        for chunk in iter(lambda:fp.read(1048576),b''):h.update(chunk)
    return h.hexdigest()
def frozen(p,data):
    s=json.dumps(data,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+'\n'
    if p.exists(): assert p.read_text()==s,p
    else:
        with p.open('x') as f:f.write(s)
def guard(path):
    handle=path.open('a')
    fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return handle
sources=[R/f'mo_{sp}.npz' for sp in ('train','valid')]
def join(k):
    if k=='id':return np.load(D/'ids.npy')
    if k in ['T','A','V']:return np.concatenate([np.load(R/f'm2_sharedraw_phase2/cache_tv/MOSEI_U_{sp}.npz')[k] for sp in ('train','valid')])
    return np.concatenate([np.load(p)[k] for p in sources])
def split():
    groups=join('g').astype(str)
    ids=join('id').astype(str)
    assert len(np.unique(ids))==len(ids)==18197
    names=np.unique(groups)
    assert len(names)==2549
    perm=np.array_split(np.random.default_rng(126).permutation(names),5)
    parts=[]
    for j,held in enumerate(perm):
        remain=np.setdiff1d(names,held)
        valid=np.random.default_rng(9126+j).choice(remain,340,replace=False)
        tr=np.setdiff1d(remain,valid)
        sets=[np.flatnonzero(np.isin(groups,x)) for x in (tr,valid,held)]
        assert sorted(np.concatenate(sets).tolist())==list(range(len(ids)))
        parts.append(sets)
    assert np.array_equal(np.sort(np.concatenate([x[2] for x in parts])),np.arange(len(ids)))
    return groups,ids,parts
def protocol():
    g,ids,parts=split()
    paths=sources+[D/f for f in ['folds.py','backbone.py','prepare_cv.py','env.sh','ids.npy','raw.json']]
    paths+=[M/'run_bert768.py',REF/'main.py',R.parent/'LDDU/dataset/dataset1/label.csv']
    paths+=sorted((REF/'models').glob('*.py'))+sorted((REF/'models/configs').glob('*.json'))
    paths+=[R/p for p in ('s3x_all_matrix/core.py','m2_sharedraw_phase3/stage1_train_valid_lock.py','m2_sharedraw_phase3/phase3_losses.py','m2_sharedraw_phase2/m2_models.py','s3x_all_matrix_audit/stats.py','final_unified_c4srr15_ablation/stageA_valid_cv_and_lock.py','b10_n2_final_ablation/stageA_train_valid_lock.py','b10_native_calibration/stageA_valid_and_lock.py','m2_sharedraw_phase2/cache_tv/MOSEI_U_train.npz','m2_sharedraw_phase2/cache_tv/MOSEI_U_valid.npz')]
    desc=dict(study="Retrospective MOSEI Unaligned BERT 768 CARAT grouped generalization pilot, train and valid only. No evaluation or fitting on original test. Combined pickle deserialized at preparation.",
        split="5 outer folds (509-510 videos each, RNG 126), 340 inner validation videos per fold (9126+zero-based index); 1699-1700 fit videos. One inner split per fold.",
        method="Fresh native U2 CARAT 768-d unaligned per fold, seed 1 20 epochs. OrigM1 18 epochs and B10 20 epochs seeds 1/2/3. Train-only statistics, prior, CCA and donors. Inner validation for epoch, lambda, w, N2 alpha and mu. No outer selection. C4_srr15 gamma .5 beta .1 rr .15 threshold .25.",
        eval="Pooled out-of-fold over all 2549 videos. Six masks TA TV AV T A V and three seeds averaged after metric computation. Primary paired Micro/Macro for Full vs C0, N0, N2. Holm over six comparisons, seed 126 paired video bootstrap (20000 conditional on fits). Secondary mAP on fused probabilities, Multi, TruePairs and FalsePairs. Report all 5 folds. Additional A0..A7 matched ablations.",
        folds=[{role:dict(groups=np.unique(g[ix]).tolist(),n=len(ix),idx_hash=hashlib.sha256(ix.tobytes()).hexdigest()) for role,ix in zip(('fit','cal','outer'),sl)} for sl in parts],
        sha256={str(p):sha(p) for p in paths})
    frozen(D/'PROTOCOL.json',desc)
    return g,ids,parts
def directory(k):
    d=D/f'fold{k+1}'
    d.mkdir(exist_ok=True)
    return d
def tensors(ix,blind=False):
    import torch
    from functools import lru_cache
    def take(m):
        a,b=(np.load(D/f'{sp}_{m}.npy',mmap_mode='r') for sp in ('train','valid'))
        out=np.empty((len(ix),*a.shape[1:]),dtype=np.float32)
        for i in range(0,len(ix),256):
            sel=ix[i:i+256]
            for z,mask,off in [(a,sel<len(a),0),(b,sel>=len(a),len(a))]:
                if mask.any(): out[i:i+len(sel)][mask]=z[sel[mask]-off]
        return torch.from_numpy(out)
    inputs=[take(m) for m in 'TVA']
    mask=torch.ones((len(ix),50),dtype=torch.long)
    y=torch.zeros(len(ix),6) if blind else torch.from_numpy(join('y')[ix]).float()
    return torch.utils.data.TensorDataset(*[t for x in inputs for t in (x,mask)],y)
def setup(d):
    import torch
    save=sys.argv
    try:
        sys.argv=save[:1]
        import run_bert768 as base
    finally:sys.argv=save
    torch.backends.cuda.matmul.allow_tf32=False
    assert torch.cuda.device_count()==1 and str(torch.cuda.get_device_properties(0).uuid) in ['121c6939-1f0e-3736-b254-b60d417101b3','c85f7f80-4ce9-2fc6-54d0-8d3962c9135b']
    return base,torch.device('cuda:0')
