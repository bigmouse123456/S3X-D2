"""Verify all prediction caches without importing project training or evaluation functions."""
from folds import *
import csv
import torch
from sklearn.metrics import f1_score,average_precision_score
def checkhash(d,files):
    for f,x in files.items():
        assert sha(d/f)==x,f
def read(d,name):
    return json.loads((d/name).read_text())
def rank(a,k):
    return (-a).argsort(axis=-1,kind='stable').argsort(axis=-1)<k[...,None]
def logit(x,eps=1e-6):
    x=np.array(x,dtype=float).clip(eps,1-eps)
    return np.log(x)-np.log1p(-x)
def main():
    g,u,parts=split()
    y=join('y').astype('i')
    checkhash(D,read(D,'CHECKS.json')['files'])
    checkhash(D,read(D,'OUTPUTS.json'))
    checkhash(D,read(D,'LOCK.json'))
    checkhash(D,read(D,'PROTOCOL.json')['sha256'])
    stored=list(csv.DictReader((D/'scores.csv').open()))
    preds={k:[] for k in ('A0','A3','A7','N2')}
    out=[]; total=0
    for j,(fit,cal,ev) in enumerate(parts):
        d=directory(j)
        for q in ['BASE.json','READY.json','M1.json','b10/READY.json','OOF.json']:
            checkhash((d/q).parent,read(d,q))
        cfg=read(d,'cfg.json')
        norm=np.load(d/'b10/norm.npz')
        for m in 'TAV':
            a=join(m)[fit]
            assert np.array_equal(norm[m],a.mean(0,keepdims=True))
            assert np.array_equal(norm[m+'sd'],a.std(0,keepdims=True).clip(1e-6))
        pi=y[fit].mean(0)
        assert np.allclose(pi,cfg['pi']) and np.allclose(logit(pi),cfg['prior'])
        for s in (1,2,3):
            w=torch.load(d/f'b10/B10_s{s}.pt',weights_only=True,map_location='cpu')
            assert np.allclose(w['prior_logit'].numpy(),logit(pi),rtol=1e-5,atol=1e-6)
        z=np.load(d/'oof.npz')
        assert np.array_equal(z['ix'],ev)
        assert np.isin(z['donor'],fit).all()
        total+=z['donor'].size
        out.append(ev)
        for k in preds:preds[k].append(z[k])
        for val in (True,False):
            if val:
                a,b=[np.stack([np.load(d/f's{s}_valid.npz')[tag] for s in (1,2,3)]) for tag in ('core','prior')]
                h=np.stack([np.load(d/f'b10/B10_s{s}_valid.npz')['p'] for s in (1,2,3)])
            else:a,b,h=z['cores'],z['knn'][None],z['b10']
            l=np.repeat(np.array(cfg['lam'],dtype='f'),3,axis=1)[:,:,None,None]
            w=np.array(cfg['w'],dtype='f')[:,None,None,None]
            p=((1-l)*a+l*b)*(1-w)+w*h
            if val:
                mu=p.astype(float).mean((0,2))
                assert np.allclose(mu,cfg['mu'][3],atol=1e-12,rtol=0)
            else:
                assert np.array_equal(p,z['p3'])
                sc=logit(p)+.5*(logit(pi)-logit(mu)[None,:,None,:])+.1*(1-p.sum(-1,keepdims=True,dtype=float))
                assert np.array_equal(z['A3'],p>.25)
                assert np.array_equal(z['A7'],rank(sc-.15*logit(pi),(sc>np.log(1/3)).sum(-1)))
                assert np.array_equal(z['N2'],rank(logit(p,1e-7)-cfg['alpha']*logit(pi),(p>.25).sum(-1)))
    ix=np.concatenate(out)
    assert len(np.unique(ix))==len(ix)==len(g)
    yy=y[ix]
    diff=[]
    for k,arr in preds.items():
        b=np.concatenate(arr,axis=2)
        row=next(r for r in stored if r['fold']=='pooled' and r['arm'].split('_')[0]==k)
        for m in ('micro','macro','samples'):
            mask=yy.sum(1)>=2 if m=='samples' else np.ones(len(yy),bool)
            score=100*np.mean([f1_score(yy[mask],q[mask],average=m,zero_division=0) for ar in b for q in ar])
            diff.append(abs(score-float(row['Multi' if m=='samples' else m.capitalize()])))
    assert max(diff)<1e-8
    ans=dict(checked_predictions=['A0','A3','A7','N2'],n=len(ix),dramas=len(set(g)),folds=len(parts),
        n_donor_refs=total,donors_outside_fit=0,mean_std_prior_checked=True,mu_replayed=True,decoder_disagreements=0,max_abs_f1_error=float(max(diff)))
    frozen(D/'INDEPENDENT_CHECK.json',ans)
    print(ans)
if __name__=='__main__':main()
