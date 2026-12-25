"""Score after all blind predictions are archived. F1 in percent; pairs counts averaged across the six masks and three seeds."""
from evaluate import *
import csv
from sklearn.metrics import average_precision_score
def write(name,rows):
    f=D/name
    with f.open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
names=['A0_C0','A1_M1','A2_C0_B10','A3_N0','A4_C0_C4','A5_M1_C4','A6_C0_B10_C4','A7_Full','N2']
keys=['A'+str(i) for i in range(8)]+['N2']
metrics=['Micro','Macro','Multi','TruePairs','FalsePairs']
def basic(b,y,p=None):
    q=b.astype(np.int32)
    hit=q*y[None,None]
    den=q.sum(2)+y.sum(0)
    tp=hit.sum(2)
    mi=200*tp.sum(-1)/den.sum(-1).clip(1)
    ma=(200*tp/den.clip(1)).mean(-1)
    k=q.sum(-1)
    kt=hit.sum(-1)
    n=y.sum(-1)
    multi=(200*kt/(k+n).clip(1))[:,:,n>=2].mean(-1)
    ok=(kt*(kt-1)//2).sum(-1)
    bad=(k*(k-1)//2).sum(-1)-ok
    res=dict(zip(metrics,[float(x.mean()) for x in (mi,ma,multi,ok,bad)]))
    if p is not None:
        res['mAP']=100*np.mean([average_precision_score(y,r) for a in p for r in a])
    return res
def boot(b,y,g,W):
    _,gi=np.unique(g,return_inverse=True)
    t=b*y
    den=b.sum(2)+y.sum(0)
    def by_group(x):
        x=np.moveaxis(x,2,0)
        a=np.zeros((W.shape[1],)+x.shape[1:])
        np.add.at(a,gi,x)
        return a.reshape(len(a),-1)
    tp=by_group(t)
    de=by_group(b+y)
    L=y.shape[1]
    out=[]
    for ww in np.array_split(W,20):
        h=(ww@tp).reshape(len(ww),-1,L)
        d=(ww@de).reshape(len(ww),-1,L)
        out.append(np.array([(200*h.sum(-1)/d.sum(-1).clip(1)).mean(-1),(200*h/d.clip(1)).mean((1,2))]))
    return np.concatenate(out,axis=1)
def main():
    lock()
    verify(D/'OUTPUTS.json')
    g,ids,parts=split()
    K=len(g)
    seen=np.zeros(K,int)
    fold=np.zeros(K,int)
    b={k:np.empty((3,6,K,6),bool) for k in keys}
    p={k:np.empty((3,6,K,6),'f') for k in range(4)}
    for j,(_,_,o) in enumerate(parts):
        d=directory(j)
        verify(d/'OOF.json')
        z=np.load(d/'oof.npz')
        assert np.array_equal(o,z['ix'])
        seen[o]+=1
        fold[o]=j+1
        for k in keys:b[k][:,:,o,:]=z[k]
        for k in p:p[k][:,:,o,:]=z['p'+str(k)]
    assert np.all(seen==1)
    y=join('y').astype(int)
    assert set(np.unique(y))=={0,1}
    scores=[];details=[];strata=[]
    for j in range(6):
        take=np.arange(K) if j==0 else parts[j-1][2]
        for ki,k in enumerate(keys):
            arm=names[ki]
            u=b[k][:,:,take]
            prob=p[ki%4 if ki<8 else 3][:,:,take]
            row=basic(u,y[take],prob)
            ref=c.calc_metrics(u,y[take])
            assert all(abs(row[t]-ref[t])<1e-8 for t in metrics)
            r=dict(fold=j or 'pooled',arm=arm,n=len(take),videos=len(set(g[take])),**row,
                TruePairs_per_1000=1000*row['TruePairs']/len(take),FalsePairs_per_1000=1000*row['FalsePairs']/len(take))
            scores.append(r)
            if not j:
                print(arm,{m:round(float(v),4) for m,v in row.items()},flush=True)
                for ci,cn in enumerate(c.FIX6):
                    strata.append(dict(arm=arm,condition=cn,**basic(u[:,ci:ci+1],y,prob[:,ci:ci+1])))
                for s in seeds:
                    details.append(dict(arm=arm,seed=s,**basic(u[s-1:s],y,prob[s-1:s])))
    write('scores.csv',scores)
    write('per_seed.csv',details)
    write('per_condition.csv',strata)
    write('coverage.csv',[dict(video=name,outer_fold=int(fold[g==name][0]),utterances=int((g==name).sum())) for name in np.unique(g)])
    rng=np.random.default_rng(126)
    W=np.stack([np.bincount(i,minlength=2549) for i in rng.integers(2549,size=(20000,2549))])
    W=np.vstack([np.ones(2549),W])
    h={k:boot(b[k],y,g,W) for k in ('A7','A0','A3','N2')}
    for k,z in h.items():
        assert np.allclose(z[:,0],[scores[keys.index(k)][q] for q in metrics[:2]],atol=1e-9,rtol=0)
    tests=[]
    for k in ('A0','A3','N2'):
        for j,m in enumerate(metrics[:2]):
            diff=h['A7'][j]-h[k][j]
            lo,hi=np.quantile(diff[1:],[.025,.975])
            pv=min(1.,2*(1+min((diff[1:]<=0).sum(),(diff[1:]>=0).sum()))/20001)
            tests.append(dict(contrast='Full minus '+names[keys.index(k)],metric=m,delta=diff[0],lo=lo,hi=hi,p_raw=pv))
    mx=0.
    for j,r in enumerate(sorted(tests,key=lambda r:r['p_raw'])):
        mx=max(mx,min(1.,r['p_raw']*(len(tests)-j)))
        r.update(p_holm=mx,significant=bool(mx<.05))
    for t in tests:print(t)
    write('paired_primary.csv',tests)
    changes=[]
    for j in range(6):
        part=scores[j*len(keys):(j+1)*len(keys)]
        for k in ['A0','A3','N2','A6','A5']:
            changes.append(dict(fold=j or 'pooled',contrast='Full minus '+names[keys.index(k)],**{m:part[7][m]-part[keys.index(k)][m] for m in metrics+['mAP']}))
    write('deltas.csv',changes)
    frozen(D/'CHECKS.json',dict(coverage=K,unique_ids=len(set(ids)),unique_videos=len(set(g)),outer_once=True,
        all_folds_verified=True,metrics_match_core=True,n_boot=20000,seed=126,primary_tests=6,
        files={n:sha(D/n) for n in ['scores.csv','per_seed.csv','per_condition.csv','paired_primary.csv','deltas.csv','coverage.csv','LOCK.json','OUTPUTS.json']}))
if __name__=='__main__':main()
