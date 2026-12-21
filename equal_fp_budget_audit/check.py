import numpy as np,csv,json,sys,time,hashlib,inspect
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent;Q=R/'equal_fp_budget_eval';U=R/'s3x_all_matrix_audit';O=U/'nine'
sys.path[:0]=[str(O),str(U)]
import verify as v,stats as s
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_text())
def dump(f,x):(P/f).write_text(json.dumps(x,indent=2,ensure_ascii=False))
def csvout(f,rows):
 with (P/f).open('w') as a:
  w=csv.DictWriter(a,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for fn,b in read(Q/'LOCK.json')['files'].items():
 p=(O if fn=='fair_configs.json' else Q)/fn
 assert sha(p)==b
for fn in ['summary.json','equal_fp_results.csv','equal_fpair_results.csv']:assert (Q/fn).stat().st_mtime_ns>(Q/'LOCK.json').stat().st_mtime_ns
cfg=read(Q/'val_thresholds.json');fair=read(O/'fair_configs.json')
strong='C0+M3+Q0C'
def pair(x):return x*(x-1)//2
def cost(m,y,t):
 k=m.sum(-1);h=(m*y).sum(-1)
 return ((k-h) if t=='fp' else pair(k)-pair(h)).sum((-1,))
def rank(p,d):
 z=np.clip(p.astype(float),1e-7,1-1e-7)
 a=np.log(z)-np.log1p(-z)-d['alpha']*np.array(d['prior'])
 return (-a).argsort(axis=-1,kind='stable').argsort(axis=-1)
def apply(p,r,tau):
 m=p>np.asarray(tau)[...,None,None]
 if r is None:return m
 return r<m.sum(-1,keepdims=True)
def fit(p,r,y,target,mode):
 # Accumulate marginal costs along descending threshold events. Strict > excludes the whole tie block.
 z=-np.sort(-p,axis=-1)
 i=np.argsort(-p,axis=-1,kind='stable') if r is None else np.argsort(r,axis=-1)
 truth=np.take_along_axis(np.broadcast_to(y,p.shape),i,axis=-1)
 inc=1-truth if mode=='fp' else np.arange(p.shape[-1])-truth*(truth.cumsum(-1)-1)
 z=z.reshape(3,6,-1);inc=inc.reshape(z.shape)
 ix=np.argsort(-z,axis=-1)
 cross=np.take_along_axis(inc,ix,-1).cumsum(-1)>target[...,None]
 assert cross.any(-1).all()
 j=np.take_along_axis(ix,cross.argmax(-1)[...,None],-1)
 tau=np.take_along_axis(z,j,-1)[...,0].astype(float)
 assert (cost(apply(p,r,tau),y,mode)<=target).all()
 return tau
def get(k,sp):
 ds='utt' if k.startswith('m3ed') else 'mo'
 z=np.load(R/f'{ds}_{sp}.npz');y=z['y'].astype(int)
 a,b,h=v.dat(k,sp)
 if k==v.first:
  a,b=[np.stack([np.load(O/'supplement/B_standard'/f's{j}_{sp}.npz')[l] for j in (1,2,3)]) for l in ('core','prior')]
 if k.endswith('tailor'):base=np.load((v.A if k==v.ak else v.T/ds)/f'U2_{sp}.npz')['p'][:6][None]
 elif ds=='utt':base=np.load(O/f'{k}_c0_valid.npy') if sp=='valid' else np.load(U/f'{k}_data.npz')['c0']
 else:
  setting,bb=k[9:].split('_');raw=np.load(v.M/setting/'probs'/('carat_c0_u2.npz' if bb=='carat' else 'lddu_u2_rm.npz'))
  assert np.array_equal(raw[sp+'_labels'],y)
  base=np.stack([raw[sp+'_'+cond] for cond in v.conds])[None]
 base=np.broadcast_to(base,a.shape);d=cfg['s3_cfgs'][k];f=fair[k]['C0+M3+M4']
 if sp=='valid':
  train=np.load(R/f'{ds}_train.npz')['y'].astype(int)
  env=vars(s).copy();exec(inspect.getsource(s.fit).replace('range(19)','range(1)'),env)
  for new,old in [(s.fit((a,b,h),y,train),d),(env['fit']((base,np.zeros_like(base),h),y,train),f)]:
   for field in ['lam','w','alpha','prior','cuts']:np.testing.assert_allclose(new[field],old[field],rtol=0,atol=1e-10)
 l=np.asarray(d['lam'],np.float32).repeat(3,axis=1)[:,:,None,None];w=lambda f:np.asarray(f['w'],np.float32)[:,None,None,None]
 p=(1-w(d))*((1-l)*a+l*b)+w(d)*h
 q=(1-w(f))*base+w(f)*h
 rp,rq=rank(p,d),rank(q,f)
 return y,z['g'],p,q,rp,rq,{'C0':base>.25,strong:apply(q,rq,f['cuts'])}
def phase1():
 assert not (P/'LOCK.json').exists()
 out={};val=[]
 for k in v.keys:
  y,_,p,q,rp,rq,refs=get(k,'valid');out[k]={}
  for mode in ('fp','fpair'):
   out[k][mode]={}
   for arm,ref,prob,r in [('original','C0',p,None),('asym',strong,p,None),('prior','C0',p,rp),('strong_plain','C0',q,None),('strong_prior','C0',q,rq),('prior_vs_fixed',strong,p,rp)]:
    t=cost(refs[ref],y,mode);tau=fit(prob,r,y,t,mode)
    if arm in ('original','asym'):np.testing.assert_array_equal(tau,cfg['thresholds'][k][ref][mode])
    slack=t-cost(apply(prob,r,tau),y,mode)
    val.append(dict(cell=k,mode=mode,arm=arm,exact=int((slack==0).sum()),shortfall=int(slack.sum()),max_shortfall=int(slack.max())))
    out[k][mode][arm]=tau.tolist()
  print(k,'validation ok')
 dump('thresholds.json',out);csvout('validation.csv',val)
 files=[Path(__file__).resolve(),P/'thresholds.json',Q/'LOCK.json',Q/'val_thresholds.json',O/'fair_configs.json',U/'stats.py',O/'verify.py']
 dump('LOCK.json',dict(time=time.time(),files={str(p):sha(p) for p in files},scope='Retrospective equal-budget diagnostics, shared C0 targets, seed 126'))
def weights(g,k):
 _,idx=np.unique(g,return_inverse=True);n=idx.max()+1;r=np.random.default_rng(126)
 if k==v.first:b=r.multinomial(n,np.full(n,1/n),size=2000)
 else:
  j=r.integers(n,size=(2000,n));b=np.bincount((j+np.arange(2000)[:,None]*n).ravel(),minlength=2000*n).reshape(2000,n)
 return idx,np.concatenate((np.ones((1,n)),b))
def boot(m,y,W):
 idx,w=W
 def agg(z):
  flat=z.reshape(len(idx),-1)
  t=np.zeros((w.shape[1],flat.shape[1]));np.add.at(t,idx,flat)
  return (w@t).reshape((len(w),)+z.shape[1:])
 x=m.reshape(-1,len(y),y.shape[1]).transpose(1,0,2);t=x*y[:,None,:]
 hits=t.sum(-1);n=x.sum(-1);yy=y.sum(-1);g=agg(y)[:,None,:];tp=agg(t);a=agg(x)
 true=agg(pair(hits));pred=agg(pair(n));d=a+g
 return dict(Micro=(200*tp.sum(-1)/d.sum(-1).clip(1)).mean(1),Macro=(200*tp/d.clip(1)).mean((1,2)),
 Multi=agg((yy[:,None]>=2)*200*hits/(n+yy[:,None]).clip(1)).mean(1)/agg(yy>=2).clip(1),
 FP=(a-tp).sum(-1).mean(1),FalsePairs=(pred-true).mean(1),TruePairs=true.mean(1),
 CoRec=100*true.mean(1)/agg(pair(yy)).clip(1),Labels=a.sum(-1).mean(1))
def phase2():
 for path,h in read(P/'LOCK.json')['files'].items():assert sha(Path(path))==h
 th=read(P/'thresholds.json');allrows=[];mx=0.;summary=read(Q/'summary.json')
 orig={(x['cell'],x['ref'],x['budget']):x for mode in ['fp','fpair'] for x in csv.DictReader(open(Q/f'equal_{mode}_results.csv'))}
 for k in v.keys:
  y,g,p,q,rp,rq,refs=get(k,'test');W=weights(g,k)
  cache={a:boot(m,y,W) for a,m in refs.items()}
  for mode in ['fp','fpair']:
   d=th[k][mode]
   methods={'original':(p,None),'asym':(p,None),'prior':(p,rp),'strong_plain':(q,None),'strong_prior':(q,rq),'prior_vs_fixed':(p,rp)}
   for name,(pr,r) in methods.items():cache[name]=boot(apply(pr,r,d[name]),y,W)
   for tag,m,b in [('vs_C0','original','C0'),('vs_strong','asym',strong),('prior_vs_C0','prior','C0'),('prior_vs_fixed','prior_vs_fixed',strong),('both_plain','original','strong_plain'),('both_prior','prior','strong_prior')]:
    row=dict(cell=k,mode=mode,contrast=tag)
    for metric,x in cache[m].items():
     z=cache[b][metric];delta=x-z;lo,hi=np.quantile(delta[1:],[.025,.975])
     for prefix,t in dict(ref=z[0],eq=x[0],d=delta[0],lo=lo,hi=hi,sig=bool(lo>0 or hi<0)).items():
      key=prefix+'_'+metric;row[key]=t
      if tag in ('vs_C0','vs_strong') and metric!='Labels':
       prev=orig[k,b,mode][key];js=summary[k][b][mode][key]
       if prefix=='sig':assert str(t)==prev and t==js,(k,tag,metric,t,prev)
       else:mx=max(mx,abs(float(prev)-t),abs(js-t))
    allrows.append(row)
  print(k,'max error',mx)
 csvout('test.csv',allrows);dump('error.json',dict(max_error=mx));assert mx<1e-8
if __name__=='__main__':
 if not (P/'LOCK.json').exists():phase1()
 phase2()
