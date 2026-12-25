"""Train only on fit indices and tune on calibration. Never select anything on outer folds."""
import os,sys
if __name__=='__main__' and len(sys.argv)==2 and sys.argv[1] in ('3','4'):
    os.environ['CUDA_VISIBLE_DEVICES']='GPU-c85f7f80-4ce9-2fc6-54d0-8d3962c9135b'
from context_cv import *
sys.path[:0]=[str(R/'m3_c4_final_confirmation'),str(R/'final_unified_c4srr15_ablation')]
import stats as st
from stageA_valid_cv_and_lock import apply_c4_srr, fit_w_on_valid, fit_n2_alpha_on_valid, apply_native_alpha
from stageA_cv_and_lock import fit_lam_exact_stats
from torch.nn import functional as F
seeds=(1,2,3)
def verify(p):
    hashes=json.loads(p.read_text())
    for name,h in hashes.items():
        assert sha(p.parent/name)==h,(p,name)
def decode(parts,cfg):
    pi=np.array(cfg['pi'])
    prior=np.array(cfg['prior'])
    out={}
    for j,p in enumerate(parts):
        out['A'+str(j)]=p>.25
        out['A'+str(j+4)]=apply_c4_srr(p,pi,np.array(cfg['mu'][j]),prior,.5,.1,.15)[0]
    out['N2']=apply_native_alpha(parts[3],prior,cfg['alpha'])
    return out

def full_probs(c0,core,knn,ctx,cfg):
    pb,pf=st.fuse((core,knn,ctx),cfg['lam'],cfg['w'])
    w=np.array(cfg['wc'],'f')[:,None,None,None]
    return [c0,pb,(1-w)*c0+w*ctx,pf]

def fit_cfg(c0,core,knn,ctx,yt,yv):
    pi=yt.astype(float).mean(0)
    prior=st.logit(pi)
    lam=fit_lam_exact_stats(core,knn,yv)
    pb,_=st.fuse((core,knn,ctx),lam,[0.]*3)
    cfg=dict(pi=pi.tolist(),prior=prior.tolist(),lam=lam,w=fit_w_on_valid(pb,ctx,yv),wc=fit_w_on_valid(c0,ctx,yv))
    p=full_probs(c0,core,knn,ctx,cfg)
    cfg['alpha']=float(fit_n2_alpha_on_valid(p[-1],yv,prior)[0])
    cfg['mu']=[v.astype(float).mean(axis=(0,2)).tolist() for v in p]
    return cfg
def rep(q):return np.broadcast_to(q[None],(3,*q.shape))
def load_backend(d,dev):
    base,_=setup(d)
    mod,_=base.build_carat_768(False,dev)
    mod.load_state_dict(torch.load(d/'base.pt',map_location=dev,weights_only=True),strict=True)
    return base.FrozenAlphaReplay(mod)
@torch.no_grad()
def rawbase(backend,data,dev):
    base,_=setup(D)
    arr=[]
    for flag in c.FIX6:
        pred=[]
        m=c.MODE_MASKS[flag].to(dev)
        for ix in torch.arange(len(data['labels'])).split(256):
            z=torch.where(m[None,:,None,None],data['features'][ix].to(dev),data['zero'][ix].to(dev))
            pred.append(base.c0_predict_probs(backend,z).cpu().numpy())
        arr.append(np.concatenate(pred))
    return rep(np.stack(arr))
@torch.no_grad()
def features(backend,x,dev):
    api,_=setup(D)
    loader=api.DataLoader
    def local_loader(*a,**kw):
        kw['num_workers']=0
        return loader(*a,**kw)
    api.DataLoader=local_loader
    try: data=api.extract_carat_lsr(backend.model,x,False,dev)
    finally: api.DataLoader=loader
    assert torch.isfinite(data['features']).all()
    return data
@torch.no_grad()
def check_native(be,x,c0,dev):
    t,tm,v,vm,a,am,y=[q[:64].to(dev) for q in x.tensors]
    labels=torch.arange(6,device=dev)
    errors=[]
    for i,key in enumerate(c.FIX6):
        mt,ma,mv=c.MODE_MASKS[key].float().to(dev)
        prob=be.model(t*mt,tm,v*mv,vm,a*ma,am,labels,torch.ones_like(labels),training=False)[2]
        errors.append(float(np.max(np.abs(prob.cpu().numpy()-c0[0,i,:len(t)]))))
    assert max(errors)<2e-5,errors
    return errors

def make_bank(tr,va,dev,g,d):
    # Capture exact fitted training-only projections. Use validation twice because the
    # legacy API requires two queries. Outer representations do not exist yet.
    orig=c.fit_cca_48
    def record(*a,**kw):
        means,mats=orig(*a,**kw)
        torch.save(([x.cpu() for x in means],[x.cpu() for x in mats]),d/'cca.pt')
        return means,mats
    c.fit_cca_48=record
    try: bank=c.build_m1_bank_and_donors(tr,va,va,dev,train_gids=g)
    finally:c.fit_cca_48=orig
    del bank['te_lookup'],bank['te_knn']
    return bank

@torch.no_grad()
def query(tr,ev,dev,d):
    # No covariance / retrieval fit on evaluation features.
    a,b=torch.load(d/'cca.pt',map_location=dev,weights_only=True)
    mu=tr['features'].mean(dim=0,keepdim=True)
    def emb(X):
        x=X['features']-mu
        return [F.normalize((F.normalize(x[:,j].reshape(len(x),-1),dim=-1).to(dev)-a[j])@b[j],dim=-1) for j in range(3)]
    t,q=emb(tr),emb(ev)
    n=len(ev['features'])
    sel=torch.zeros((8,n,16),dtype=torch.long,device=dev)
    weights=torch.zeros_like(sel,dtype=torch.float32)
    votes=torch.empty((6,n,6),device=dev)
    y=tr['labels'].to(dev)
    for ci,name in enumerate(c.FIX6):
        j=int(c.mask_code(c.MODE_MASKS[name][None]))
        mods=[m for m,code in enumerate('TAV') if code in name]
        for z in torch.arange(n,device=dev).split(256):
            sim=sum(q[m][z]@t[m].T for m in mods)/len(mods)
            val,ix=sim.topk(16,dim=1)
            w=(val/.08).softmax(dim=1)
            sel[j,z]=ix
            weights[j,z]=w
            votes[ci,z]=(w[...,None]*y[ix]).sum(dim=1)
    bank=dict(own_features=tr['features'].to(device=dev,dtype=torch.float16),train_labels=y,base_rate=y.mean(0))
    return bank,(sel,weights),votes.cpu().numpy()

def train_m1(k):
    g,uid,ss=protocol()
    fit,cal,_=ss[k]
    d=directory(k)
    handle=guard(d/'m1.guard')
    verify(d/'BASE.json')
    base,dev=setup(d)
    c.set_seed(1)
    print(time.ctime(),'M1 starting',k+1,os.environ['CUDA_VISIBLE_DEVICES'],flush=True)
    model=load_backend(d,dev)
    x=tensors(cal)
    tr=features(model,tensors(fit),dev)
    va=features(model,x,dev)
    c0=rawbase(model,va,dev)
    errors=check_native(model,x,c0,dev)
    print("C0 replay",errors,flush=True)
    frozen(d/'c0_parity.json',dict(validation=errors))
    del x
    torch.cuda.empty_cache()
    make=lambda:c.CaratS3X(model,hidden=256,labels=6)
    if not (d/'M1.json').exists():
        with (D/"cca.guard").open("a") as h:
            fcntl.flock(h,fcntl.LOCK_EX)
            bank=make_bank(tr,va,dev,g[fit],d)
            torch.cuda.empty_cache()
        q,lookup,votes=query(tr,va,dev,d)
        assert np.max(np.abs(votes-bank['va_knn']))<1e-6
        assert torch.equal(lookup[0],bank['va_lookup'][0])
        del q,lookup
        print(time.ctime(),'CCA validation replay OK',flush=True)
        core,npar=c.train_s3x_3seed(make,model,tr,va,bank,d,dev,seeds=seeds)
        assert npar==1580806 and np.isfinite(core).all()
        frozen(d/'M1.json',{f:sha(d/f) for f in ['cca.pt']+[f's{s}{suf}' for s in seeds for suf in ('.pt','_valid.npz')]})
    verify(d/'M1.json')
    verify(d/'b10/READY.json')
    core,knn=[np.stack([np.load(d/f's{s}_valid.npz')[key] for s in seeds]) for key in ('core','prior')]
    ctx=np.stack([np.load(d/f'b10/B10_s{s}_valid.npz')['p'] for s in seeds])
    yt,yv=[a['labels'].numpy().astype(int) for a in (tr,va)]
    cfg=fit_cfg(c0,core,knn,ctx,yt,yv)
    frozen(d/'cfg.json',cfg)
    np.savez_compressed(d/'c0_valid.npz',p=c0[0])
    frozen(d/'READY.json',{p:sha(d/p) for p in ('BASE.json','runtime.json','c0_parity.json','b10/READY.json','M1.json','cfg.json','c0_valid.npz','../adapters.py','../PROTOCOL.json')})
    print(time.ctime(),'calibrated',k+1,flush=True)

if __name__=='__main__':
    for k in map(int,sys.argv[1:]):train_m1(k)
