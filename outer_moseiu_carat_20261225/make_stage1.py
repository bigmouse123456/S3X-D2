from pathlib import Path
P=Path('../outer_m3ed_tailor_20261225')
q=(P/'folds.py').read_text()
q=q[:q.index('sys.path.insert')]+'''EXP=R.parent/'CARAT_experiments'
M=EXP/'mmsa_bert768_u2_20261203_run1'
REF=EXP/'hyper_p1_u2_paper_ablation_3seed_20261129_run1/source_code'
sys.path.insert(0,str(M))
'''+q[q.index('def sha'):]
q=q.replace("f'utt_","f'mo_").replace("def join(k):","""def join(k):
    if k=='id':return np.load(D/'ids.npy')
    if k in ['T','A','V']:return np.concatenate([np.load(R/f'm2_sharedraw_phase2/cache_tv/MOSEI_U_{sp}.npz')[k] for sp in ('train','valid')])""")
q=q.replace('20248','18197').replace('len(names)==45','len(names)==2549').replace('np.random.default_rng(126).permutation(names).reshape(5,9)','np.array_split(np.random.default_rng(126).permutation(names),5)').replace('choice(remain,6','choice(remain,340')
q=q[:q.index('    paths=sources')]+'''    paths=sources+[D/f for f in ['folds.py','backbone.py','prepare_cv.py','env.sh','ids.npy','raw.json']]
    paths+=[M/'run_bert768.py',REF/'main.py',R.parent/'LDDU/dataset/dataset1/label.csv']
    paths+=sorted((REF/'models').glob('*.py'))+sorted((REF/'models/configs').glob('*.json'))
'''+q[q.index('    paths+=[R/p'):]
q=q.replace('M3ED_','MOSEI_U_').replace('M3ED TAILOR','MOSEI Unaligned BERT 768 CARAT').replace('No original test.','No evaluation or fitting on original test. Combined pickle deserialized at preparation.').replace('9 dramas each','509-510 videos each').replace('6 inner validation dramas','340 inner validation videos').replace('30 fit dramas','1699-1700 fit videos').replace('U2 TAILOR','U2 CARAT 768-d unaligned').replace('all 45 dramas','all 2549 videos').replace('drama bootstrap','video bootstrap')
q=q[:q.index('    a=[torch.from_numpy')]+'''    from functools import lru_cache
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
'''+q[q.index('    torch.backends.cuda.matmul'):]
Path('folds.py').write_text(q)
