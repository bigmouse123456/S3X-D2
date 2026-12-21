from pathlib import Path
import numpy as np,sys,json,csv,ctypes
from sklearn.metrics import average_precision_score as AP
U=Path(__file__).resolve().parent;R=U.parent; D=R/'s3x_all_matrix'; F=R/'s3x_donor_attn'; S=R/'slim_v2';T=R/'tailor_dual'; E=R.parent/'CARAT_experiments';M=E/'mmsa_bert768_u2_20261203_run1'
read=lambda p:json.loads(p.read_text())
conds='TA TV AV T A V'.split()
first='mosei768_unaligned_carat'
allkeys=[a+'_'+b for a in ['mosei768_unaligned','mosei768_aligned','m3ed','mosei300_unaligned','mosei300_aligned'] for b in ['carat','lddu','tailor']]
seeds=(1,2,3)
def logit(p):
 p=p.astype(float).clip(1e-7,1-1e-7);return np.log(p/(1-p))
def rank(p,k):
 a=np.argsort(-p,axis=-1,kind='stable');out=np.zeros_like(p,dtype=bool)
 np.put_along_axis(out,a,np.arange(p.shape[-1])<k[...,None],axis=-1)
 return out
def get(k,sp):
 path=S/'S3X' if k==first else F/'DA' if k=='donor' else D/k
 zs=[np.load(path/f's{i}_{sp}.npz') for i in seeds]
 a,b=[np.stack([z[t] for z in zs]) for t in ['core','prior']]
 assert np.array_equal(b,np.broadcast_to(b[:1],b.shape))
 h=np.zeros_like(a); tag='Clean_Causal'
 if k.startswith('mosei300_aligned'):return a,b,h
 if '300' in k:q=D/'mosei300_unaligned_m3'
 elif k.endswith('tailor'):
  q=T/('utt' if k.startswith('m3') else 'mo');tag='Causal'
 elif k.startswith('m3'):q=path/'m3'
 else:q=R/'final_clean'/('unaligned_carat' if k=='donor' else k[9:])
 h=np.stack([np.load(q/f'{tag}{i}_{sp}.npz')['p'][:6] for i in seeds])
 return a,b,h
def f1(b,y):
 t=(b*y).sum(-2);d=b.sum(-2)+y.sum(0)
 return (200*t.sum(-1)/d.sum(-1).clip(1)).mean(),(200*t/d.clip(1)).mean()
def fuse(data,lam,w):
 a,b,h=data
 l=np.repeat(np.asarray(lam,'f'),a.shape[1]//len(lam[0]),1)[:,:,None,None]
 w=np.array(w,'f')[:,None,None,None]
 x=(1-l)*a+l*b
 return x,(1-w)*x+w*h
def fit(data,y,tr,has=True):
 a,b,h=data;C=a.shape[1];L=y.shape[1];n=min(3,C)
 yy=np.tile(y,(n,1)); pr=logit(tr.astype(float).mean(0))
 lam=[]
 for ai,bi in zip(a,b):
  def search(j):
   def score(v):
    p=((1-v)*ai[j:j+n]+v*bi[j:j+n]).reshape(-1,L)
    return AP(yy,p,average='macro')+AP(yy.ravel(),p.ravel())
   return max([i/50 for i in range(19)],key=score)
  lam.append([search(j) for j in range(0,C,n)])
 base=fuse(data,lam,[0]*3)[0]
 ii,jj=np.triu_indices(L,k=1)
 def bce(z,y):
  z=z.astype(float).clip(1e-6,1-1e-6)
  return -(y*np.log(z)+(1-y)*np.log1p(-z)).mean()
 def risk(z):return bce(z,y)+bce(z[...,ii]*z[...,jj],y[:,ii]*y[:,jj])
 w=[min([i/20 for i in range(21)],key=lambda u:risk((1-u)*x+u*hh)) if has else 0. for x,hh in zip(base,h)]
 _,p=fuse(data,lam,w)
 def cut(x,z):
  count=(x>.25).sum();arr=np.partition(z.flatten().astype(float),[-count,-count-1])
  return arr[-count-1:-count+1 if count>1 else None].mean()
 cuts=np.array([[cut(x,z) for x,z in zip(xx,zz)] for xx,zz in zip(base,p)])
 mask=p>cuts[:,:,None,None];m0=f1(mask,y);k=mask.sum(-1)
 s=logit(p);best=m0[1];al=0
 for i in range(1,51):
  mi,ma=f1(rank(s-i/100*pr,k),y)
  if mi>=m0[0]-.1 and ma>best:al=i/100;best=ma
 return dict(lam=lam,w=w,cuts=cuts.tolist(),prior=pr.tolist(),alpha=al,valid_count_diff=int(np.abs((base>.25).sum((-1,-2))-mask.sum((-1,-2))).max()))
def decode(data,d):
 x,p=fuse(data,d['lam'],d['w']);b=p>np.array(d['cuts'])[:,:,None,None]
 score=logit(p)-d['alpha']*np.array(d['prior']);c=rank(score,b.sum(-1))
 assert np.array_equal(c.sum(-1),b.sum(-1))
 return {'A':(x>.25,x),'Q0B':(b,p),'Q0C':(c,p)}
def draw(g,mode=False):
 _,idx=np.unique(g,return_inverse=True);G=idx.max()+1
 r=np.random.default_rng(126)
 ws=r.multinomial(G,np.ones(G)/G,2000) if mode else np.stack([np.bincount(i,minlength=G) for i in r.integers(G,size=(2000,G))])
 return idx,np.vstack((np.ones(G),ws))
def ap(p,y,idx,w):
 m=p.shape[-1];n=len(y)
 x=p.swapaxes(-1,-2).reshape(-1,n)
 a=np.argsort(-x,axis=1)
 z=np.take_along_axis(x,a,axis=1)
 ends=np.c_[z[:,1:]!=z[:,:-1],np.ones(len(a))]
 truth=np.take_along_axis(np.broadcast_to(y.T,(len(x)//m,m,n)).reshape(-1,n),a,1)
 out=np.empty(len(w))
 arrs=[np.ascontiguousarray(t,dtype=np.int32) for t in [w,idx[a],truth,ends]]
 lib=ctypes.CDLL(str(U/'ap.so'))
 lib.ap(len(w),w.shape[1],n,len(x),*[ctypes.c_void_p(t.ctypes.data) for t in arrs+[out]])
 assert abs(out[0]-100*np.mean([AP(y,z) for z in p.reshape(-1,n,m)]))<1e-9
 return out
def boot(b,p,y,group,cache=None):
 idx,w=group
 def agg(x):
  r=np.zeros((w.shape[1],)+x.shape[1:]);np.add.at(r,idx,x)
  return (w@r.reshape(len(r),-1)).reshape((len(w),)+x.shape[1:])
 a=b.transpose(2,0,1,3);n=y.sum(1);t=(a*y[:,None,None,:]).sum(-1);k=a.sum(-1)
 tp=agg(a*y[:,None,None,:]);den=agg(a)+agg(y)[:,None,None]
 mean=lambda x:x.reshape(len(w),-1).mean(1)
 pairs=lambda x:x*(x-1)/2
 hits=agg(pairs(t));total=agg(pairs(n)).clip(1)
 multi=mean(agg(200*t/(k+n[:,None,None]).clip(1)*(n>=2)[:,None,None]))/agg(n>=2).clip(1)
 out=dict(Micro=mean(200*tp.sum(-1)/den.sum(-1).clip(1)),Macro=mean(200*tp/den.clip(1)),Multi=multi,FP=mean(agg(k-t)),FalsePairs=mean(agg(pairs(k)))-mean(hits),TruePairs=mean(hits),CoRec=100*mean(hits)/total,NT_Co=100*mean(hits[:,:,[2,4,5]] if b.shape[1]==6 else hits)/total)
 if p is not None:out['mAP']=ap(p,y,idx,w) if cache is None else cache
 return out
def delta(x,y):
 def row(d):
  lo,hi=np.percentile(d[1:],[2.5,97.5])
  return dict(delta=d[0],lo=lo,hi=hi,sig=bool(lo>0 or hi<0))
 return {k:row(x[k]-y[k]) for k in x if k in y}
def heavy(key,h):
 ps=[];bs=[]
 if key.endswith('tailor'):
  path=T/('mo' if key.startswith('mosei') else 'utt');r=read(path/'rules.json')
  prior=np.array(r['prior']);alpha=r['alpha']['Causal']
  for i in seeds:
   cfg=r['models'][str(i)];l=np.repeat(np.array(cfg['lams'],'f'),3)[:,None,None]
   x=(1-l)*np.load(path/f'M12{i}_test.npz')['p']+l*np.load(path/'knn_test.npz')['p']
   w=cfg['Causal']['w'];q=cfg['Causal']['q']
   p=(1-w)*x+w*h[i-1];ps.append(p);bs.append(p>np.asarray(q).reshape(6,1,1))
 else:
  path=R/'final_audit/macro';cfg=read(path/'budget_rules.json');arm='unaligned_ldduClean_Causal'
  prior=np.array(cfg['train_prior']);alpha=cfg['alpha'][arm]
  for i in seeds:
   z=np.load(M/f'unaligned/probs/lddu_m1m3_s{i}.npz')
   x=np.stack([z['test_'+c] for c in conds])
   w=read(R/'final_clean/unaligned_lddu/blend_valid.json')['Clean_Causal'+str(i)]['w']
   p=(1-w)*x+w*h[i-1];ps.append(p);bs.append(p>np.array(read(path/'thresholds.json')[arm+str(i)]['q']).reshape(6,1,1))
 ps=np.stack(ps);return rank(logit(ps)-alpha*logit(prior),np.stack(bs).sum(-1)),ps
def run(key):
 legacy=key==first or key=='donor';k=first if legacy else key
 dat=np.load(U/(k+'_data.npz'));y=dat['test'].astype(int)
 g=np.load(R/('utt_test.npz' if k.startswith('m3') else 'mo_test.npz'))['g']
 if '300' in k:g=np.load(D/'unaligned_300d_raw_meta.npz')['test_g']
 d=fit(get(key,'valid'),dat['valid'].astype(int),dat['train'],'300_aligned' not in k)
 if legacy:
  cfg=read(S/'S3X_config.json' if key==first else F/'config.json')['0'];cfg.update(cfg['plans']['Q0'])
 else:cfg=read(D/k/'config.json')
 errs={t:float(np.max(np.abs(np.array(d[t])-cfg[t]))) for t in ('lam','w','cuts','alpha','prior') if t in cfg}
 print(key,errs,flush=True)
 test=get(key,'test');arms=decode(test,d);arms['C0']=(dat['c0']>.25,dat['c0'])
 meta=dict(refit=d,errors=errs,count=arms['Q0C'][0].shape[:-1],K_diff=0)
 if key in ['mosei768_unaligned_lddu','mosei768_unaligned_tailor','m3ed_tailor']: arms['FullC']=heavy(key,test[2])
 if '300' in key:
  src={'unaligned_carat':'mosei_unaligned_u2_minimal_3seed_20261202_run1/probs/c0_unaligned_u2.npz','aligned_carat':'calib_check_mosei_20261130_run1/probs/c0.npz','aligned_tailor':'tailor_mosei_aligned_300d_20261207_run1/probs/tailor_u2_rm.npz','unaligned_lddu':'lddu_mosei_unaligned_300d_20261207_run1/probs/lddu_u2_rm.npz','aligned_lddu':'lddu_u2_m1m3_3seed_20261203_run1/probs/lddu_u2_rm.npz'}.get(key[9:])
  if src and (E/src).exists():
   z=np.load(E/src)
   if 'test_labels' in z:assert np.array_equal(y,z['test_labels'])
   x=np.stack([z['test_'+c] for c in conds])[None]
   arms['U2']=(x>.25,x);meta['U2']=src
 if key=='donor':
  ref=read(U/(first+'_stats.json'))['refit'];arms['S3X']=decode(get(first,'test'),ref)['Q0C'];arms['Fixed']=decode(test,ref)['Q0C']
  p=arms['Fixed'][1];arms['FixedK']=(rank(logit(p)-ref['alpha']*np.array(ref['prior']),arms['S3X'][0].sum(-1)),p)
 if key=='m3ed_lddu':
  x=np.load(R/'context_backbone_v2/m3_lddu/B0_native1_test.npz')['p'][:6][None];arms['B0']=(x>.25,x)
 meta['groups']=len(set(g))
 for tag in (['video','row'] if '300_aligned' in key else ['group']):
  sample=draw(np.arange(len(g)) if tag=='row' else g,legacy)
  vals={};cache={}
  for name,(b,p) in arms.items():
   vals[name]=boot(b,p,y,sample,cache.get(id(p)));cache[id(p)]=vals[name]['mAP']
  meta['values']={nm:{m:v[0] for m,v in st.items()} for nm,st in vals.items()}
  comps=[(x,'C0') for x in ('A','Q0B','Q0C')]+[('Q0C','Q0B')]+[('Q0C',x) for x in ['U2','FullC','S3X','B0'] if x in arms]
  if key=='donor':comps+=[('Fixed','S3X'),('FixedK','S3X')]
  meta[tag]={i+'_vs_'+j:delta(vals[i],vals[j]) for i,j in comps}
 print(key,meta['values']['Q0C'],flush=True)
 (U/(key+'_stats.json')).write_text(json.dumps(meta,indent=2))
if __name__=='__main__':
 import traceback
 for key in sys.argv[1:] or [*allkeys,'donor']:
  if not (U/((first if key=='donor' else key)+'_data.npz')).exists():continue
  try:run(key)
  except Exception:traceback.print_exc()
