from folds import *
import time,torch
sys.path[:0]=[str(R/x) for x in ('s3x_all_matrix','s3x_all_matrix_audit','m2_sharedraw_phase3','m2_sharedraw_phase2')]
import core as c
import stage1_train_valid_lock as phase3
from m2_models import FlexibleParallelM2
ann_path=Path('/home/lyz/datasets/M3ED/official/annotation.json')

def graph():
    g,ids,_=split()
    # Only timing metadata of the development dramas is used from the shared annotation file.
    ann=json.loads(ann_path.read_text())
    index={}
    def stamp(t):
        h,m,s,sub=map(int,t.strip().replace('.',':').split(':'))
        return 100*(h*3600+m*60+s)+sub
    for name in np.unique(g):
        for dlg,v in ann[name].items():
            for j,(key,x) in enumerate(v['Dialog'].items()):
                index[key]=(name,dlg,j,stamp(x['StartTime']),stamp(x['EndTime']))
    meta=[index[k.split('_',1)[1]] for k in ids]
    past={}
    re=np.zeros((len(ids),2),int)
    vv=np.zeros_like(re,dtype='f')
    for i,(name,dlg,order,a,b) in enumerate(meta):
        assert name==g[i]
        past.setdefault((name,dlg),[]).append(i)
    for hist in past.values():
        hist.sort(key=lambda i:meta[i][2])
        for pos,i in enumerate(hist):
            name,dlg,order,a,b=meta[i]
            if b<a:continue
            prev=[j for j in hist[:pos][::-1] if meta[j][3]<=meta[j][4]<=a][:2]
            re[i,:len(prev)]=prev
            vv[i,:len(prev)]=1
    start=0
    for sp in ('train','valid'):
        z=np.load(R/'m2_sharedraw_phase2/cache_tv'/f'M3ED_{sp}.npz')
        n=len(z['g'])
        assert np.array_equal(z['g'],g[start:start+n])
        mask=z['nb_val']>0
        assert np.array_equal(mask,vv[start:start+n]>0)
        assert np.array_equal(z['nb_idx'][mask]+start,re[start:start+n][mask])
        start+=n
    return re,vv

def subgraph(ix,nb,v):
    rev=np.full(len(nb),-1,dtype=int)
    rev[ix]=np.arange(len(ix))
    ok=v[ix]>0
    local=np.where(ok,rev[nb[ix]],0)
    assert np.all(local>=0)
    return local,v[ix]
def audit():
    g,uid,parts=protocol()
    idx,v=graph()
    desc=[]
    for ss in parts:
        assert len(set.union(*(set(g[ix]) for ix in ss)))==sum(len(set(g[ix])) for ix in ss)==45
        desc.append({tag:dict(count=len(ix),dramas=len(set(g[ix])),past_edges=int(subgraph(ix,idx,v)[1].sum())) for tag,ix in zip(('train','valid','outer'),ss)})
    print('Checked',len(g),'utterances',len(set(g)),'dramas',int(v.sum()),'strict past edges',flush=True)
    frozen(D/'HISTORY_CHECK.json',dict(folds=desc,protocol=sha(D/'PROTOCOL.json'),annotation_sha256=sha(ann_path),history_matches_archive=True,overlap=0,nb_max=2))
    return idx,v,parts

def xinput(ix,idx,v,means,stds,dev):
    x=[torch.from_numpy((join(m)[ix]-means[m])/stds[m]).to(dev) for m in 'TAV']
    nb,mask=subgraph(ix,idx,v)
    return x,torch.from_numpy(nb).to(dev),torch.from_numpy(mask).to(dev)

def train(k,dev,idx,v,ss):
    d=directory(k)/'b10'
    d.mkdir(exist_ok=True)
    handle=guard(d/'fit.guard')
    if (d/'READY.json').exists():return
    fit,cal,_=ss
    means={}; stds={}
    for m in 'TAV':
        f=join(m)[fit]
        means[m]=f.mean(0,keepdims=True)
        stds[m]=f.std(0,keepdims=True).clip(1e-6)
    np.savez(d/'norm.npz',**{m:means[m] for m in means},**{m+'sd':stds[m] for m in stds})
    xt,it,vt=xinput(fit,idx,v,means,stds,dev)
    xv,iv,vv=xinput(cal,idx,v,means,stds,dev)
    yt,yv=[torch.from_numpy(join('y')[ix]).float().to(dev) for ix in (fit,cal)]
    data=dict(proto='M3ED',dims=[t.shape[1] for t in xt],L=7,X_tr=xt,X_va=xv,Y_tr=yt,Y_va=yv,
              y_va_np=yv.cpu().numpy().astype(int),y_tr_prior=yt.mean(0),nb_ti=it,nb_tv=vt,nb_vi=iv,nb_vv=vv)
    print(time.ctime(),'B10 start fold',k+1,flush=True)
    preds,meta=phase3.train_3seed_phase3(data,'B10',d,dev)
    assert np.isfinite(preds).all() and max(meta['leak_max_diff'].values())==0
    frozen(d/'meta.json',meta)
    files=['norm.npz','meta.json']+[f'B10_s{s}{suf}' for s in (1,2,3) for suf in ('.pt','_valid.npz')]
    frozen(d/'READY.json',{f:sha(d/f) for f in files}|{'../../context_cv.py':sha(D/'context_cv.py')})

@torch.no_grad()
def infer(d,dev,ix,idx,v):
    z=np.load(d/'norm.npz')
    x,nb,mask=xinput(ix,idx,v,z,{m:z[m+'sd'] for m in 'TAV'},dev)
    out=[]
    for s in (1,2,3):
        net=FlexibleParallelM2([t.shape[1] for t in x],7,torch.full((7,),0.5)).to(dev)
        net.load_state_dict(torch.load(d/f'B10_s{s}.pt',map_location=dev,weights_only=True))
        net.eval()
        p=[]
        for m in c.FIX6:
            flag=c.MODE_MASKS[m].to(dev).float()[None]
            p.append(torch.cat([torch.sigmoid(net([t[j] for t in x],[t[nb[j]] for t in x],flag.expand(len(j),3),mask[j])) for j in torch.arange(len(ix),device=dev).split(512)]))
        out.append(torch.stack(p).cpu().numpy())
    return np.stack(out)

if __name__=='__main__':
    idx,v,parts=audit()
    for k in map(int,sys.argv[1:]):
        _,dev=setup(directory(k))
        train(k,dev,idx,v,parts[k])
