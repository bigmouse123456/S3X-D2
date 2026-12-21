import sys,csv,json,hashlib
from pathlib import Path
import numpy as np
Z=Path(__file__).resolve().parent
S=Z.parent/'decoder_slim_nine'
sys.path.insert(0,str(S))
import experiment as e
def load(n):
 with (S/n).open() as f:return list(csv.DictReader(f))
cfg=e.read(S/'config.json');sh=e.read(S/'shared_config.json')
for lock,root in [('LOCK.json',S.parent),('shared_LOCK.json',S)]:
 for name,h in e.read(S/lock)['files'].items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==h
ref={(r['cell'],r['arm']):r for r in load('test.csv')+load('shared_test.csv')}
pair={(r['cell'],r['arm'],r['ref'],r['metric']):r for r in load('paired.csv')+load('shared_paired.csv')}
errs=[];c_err=[];out=[];bits=0;nc=0
def evalm(b,y,W,ids):
 nG=W.shape[1]
 def pool(A):
  v=A.transpose(2,0,1,*range(3,A.ndim))
  v=v.reshape(len(ids),-1)
  agg=np.zeros((nG,v.shape[1]))
  np.add.at(agg,ids,v)
  return (W@agg).reshape(len(W),3,6,-1)
 def mu(t):return t.reshape(len(W),-1).mean(axis=1)
 a=np.broadcast_to(y,b.shape)
 t=pool(a&b);den=pool(a.astype(float)+b)
 k=b.sum(-1);h=(a&b).sum(-1);n=a.sum(-1)
 true=pool(h*(h-1)//2);false=pool((k*(k-1)-h*(h-1))//2)
 return dict(Micro=mu(200*t.sum(-1)/den.sum(-1).clip(1)),Macro=mu(200*t/den.clip(1)),Multi=mu(pool((n>=2)*200.*h/(n+k).clip(1))/pool(n>=2).clip(1)),TruePairs=mu(true),FalsePairs=mu(false),FP=mu(pool(k-h)))
for i,k in enumerate(e.keys):
 c=cfg[k];_,p,y,g=e.data(k,'test',c);y=y.astype(bool)
 _,ids=np.unique(g,return_inverse=True);ng=int(ids.max()+1)
 rng=np.random.default_rng(126)
 if i==0:w=rng.multinomial(ng,np.full(ng,1/ng),size=2000)
 else:
  draws=rng.integers(ng,size=(2000,ng))
  w=np.bincount((draws+ng*np.arange(2000)[:,None]).ravel(),minlength=2000*ng).reshape(2000,ng)
 W=np.vstack([np.ones(ng),w])
 b=p>np.array(c['cuts'])[:,:,None,None];q=p.astype(float).clip(1e-7,1-1e-7)
 s=np.log(q)-np.log1p(-q)-c['alpha']*np.array(c['prior'])
 r=(-s).argsort(kind='stable').argsort()
 z=r<b.sum(-1,keepdims=True);assert np.array_equal(b.sum(-1),z.sum(-1));bits+=z.size
 ar=dict(D0=p>.25,D1=b,D2=z,D3=p>np.array(c['D3']['table'])[:,:,None,:],D4=p>np.array(c['D4']['table'])[:,:,None,:],D5=p>np.array(sh['tables'][k])[:,:,None,:])
 v={a:evalm(x,y,W,ids) for a,x in ar.items()}
 for a in ar:
  for m,h in v[a].items():errs.append(abs(h[0]-float(ref[k,a][m])))
 for (kk,a,base,m),o in pair.items():
  if kk!=k or m not in v[a]:continue
  h=v[a][m]-v[base][m]
  lo,hi=np.quantile(h[1:],[.025,.975]);nc+=1
  c_err.extend(abs(float(o[f])-value) for f,value in zip(['delta','lo','hi'],[h[0],lo,hi]))
  assert (lo>0 or hi<0)==(o['sig']=='True')
  if base=='D2' or (a=='D1' and base=='D0'):
   out.append(dict(cell=k,arm=a,base=base,metric=m,delta=h[0],lo=lo,hi=hi))
 print(k,max(errs),max(c_err),flush=True)
assert max(c_err)<1e-8 and max(errs)<1e-8
with open(Z/'paired_check.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
res=dict(checked_points=len(errs),checked_intervals=nc,max_point_error=max(errs),max_interval_or_delta_error=max(c_err),D2_label_positions=bits,K_mismatches=0)
print(res)
(Z/'checks.json').write_text(json.dumps(res,indent=2))
