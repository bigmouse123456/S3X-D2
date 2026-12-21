import sys, csv,json,hashlib
import numpy as np
from pathlib import Path
Z=Path(__file__).resolve().parent;R=Z.parent;S=R/'decoder_slim_nine'
U=R/'s3x_all_matrix_audit';X=U/'nine/supplement';C=U/'cross_review'
sys.path.insert(0,str(S))
import experiment as e
read=e.read
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for a in iter(lambda:f.read(2**20),b''):h.update(a)
 return h.hexdigest()
def load(p):return list(csv.DictReader(open(p)))
def save(n,t):
 with (Z/n).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(t[0]));w.writeheader();w.writerows(t)
for fn,h in read(S/'checks.json')['test_inputs'].items():assert sha(R/fn)==h
assert sha(S/'LOCK.json')==read(S/'checks.json')['sha256_lock']
for fn,h in read(S/'LOCK.json')['files'].items():assert sha(R/fn)==h
def names(n):return ('Happy Sad Anger Surprise Disgust Fear' if n==6 else 'Happy Neutral Sad Disgust Anger Fear Surprise').split()
cf=read(S/'config.json')
refs={(r['cell'],r['arm']):r for r in load(C/'stages.csv')}
cells=[];pairs=[];points=[];examples=[];curves=[];cases=[];drift=[]
for i,k in enumerate(e.keys):
 cfg=cf[k];base,p,y,g=e.data(k,'test',cfg);n,l=y.shape
 a=e.decode(p,cfg);b0=np.load(R/'paper_final_9cell'/k/'U2_test.npz')['p'][:6][None] if i==5 else np.load(U/(k+'_data.npz'))['c0']
 a['C0']=np.broadcast_to(b0>.25,p.shape)
 lab=names(l);ii,jj=np.triu_indices(l,1)
 true=y[:,ii]*y[:,jj]
 for arm in ('C0','D1','D2','D3'):
  b=a[arm];mi,ma=e.st.f1(b,y)
  pred=b[...,ii]&b[...,jj];tp=(pred*true).sum(2).mean((0,1));fp=(pred*(1-true)).sum(2).mean((0,1))
  if arm!='D3':
   ref=refs[k,dict(C0='C0',D1='Q0B',D2='Q0C')[arm]]
   for m,v in [('Micro',mi),('Macro',ma),('TruePairs',tp.sum()),('FalsePairs',fp.sum())]:assert abs(float(ref[m])-v)<1e-7,(k,m,v,ref[m])
  for h,(u,v) in enumerate(zip(ii,jj)):
   pairs.append(dict(cell=k,arm=arm,label1=lab[u],label2=lab[v],support=true[:,h].sum(),TP=tp[h],FP=fp[h],recall=100*tp[h]/true[:,h].sum() if true[:,h].sum() else ''))
  per=200*(b*y).sum(2)/(b.sum(2)+y.sum(0)).clip(1)
  for j,c in enumerate(e.st.conds):
   mi1,ma1=e.st.f1(b[:,j:j+1],y)
   for h,nam in enumerate(lab):cells.append(dict(cell=k,arm=arm,mask=c,label=nam,support=y[:,h].sum(),F1=per[:,j,h].mean(),Micro=mi1,Macro=ma1))
  points.append(dict(cell=k,arm=arm,Micro=mi,Macro=ma,TruePairs=tp.sum(),FalsePairs=fp.sum()))
 b=a['D1'];d=a['D2'];cnt=b.sum(-1);assert np.array_equal(cnt,d.sum(-1))
 delta=(d*y).sum(-1)-(b*y).sum(-1);ch=(d!=b).any(-1)
 drift.append(dict(cell=k,seen=cnt.size,changed=ch.sum(),helped=(delta>0).sum(),neutral=((delta==0)&ch).sum(),hurt=(delta<0).sum(),K_errors=(cnt!=d.sum(-1)).sum()))
 if i==0:
  rows=[r for r in load(R.parent/'LDDU/dataset/dataset1/label.csv') if r['mode']=='test']
  assert np.array_equal(g,[r['video_id'] for r in rows])
  j=2
  for sg in [1,-1]:
   # Choose single-swap examples with two true labels and K=2. Tie break by row.
   ids=np.where((cnt[0,j]==2)&(y.sum(-1)==2)&(delta[0,j]==sg)&((b[0,j]!=d[0,j]).sum(-1)==2))[0]
   assert len(ids)
   gaps=np.abs(((b[0,j,ids].astype(int)-d[0,j,ids])*p[0,j,ids]).sum(-1))
   h=ids[np.argmin(abs(gaps-np.median(gaps)))]
   rec=rows[h];print('case',h,len(ids),flush=True)
   cases.append(dict(id=int(h),pool=len(ids),direction=sg,p=p[0,j,h].tolist(),score=(e.st.logit(p[0,j,h])-cfg['alpha']*np.array(cfg['prior'])).tolist(),tau=cfg['cuts'][0][j],alpha=cfg['alpha'],truth=y[h].tolist(),d1=b[0,j,h].astype(int).tolist(),d2=d[0,j,h].astype(int).tolist()))
 # D2 validation sweep at fixed count
 _,pv,yv,_=e.data(k,'valid',cfg)
 m=pv>np.array(cfg['cuts'])[:,:,None,None];kv=m.sum(-1);pr=np.array(cfg['prior']);lv=e.st.logit(pv)
 mi0,ma0=e.st.f1(m,yv);eligible=[]
 for si in range(51):
  al=si/100;mi,ma=e.st.f1(e.st.rank(lv-al*pr,kv),yv)
  if mi>=mi0-.10:eligible.append((ma,-al))
  curves.append(dict(cell=k,alpha=al,dMicro=mi-mi0,dMacro=ma-ma0,selected=int(al==cfg['alpha'])))
 assert -max(eligible)[1]==cfg['alpha']
 print(k,drift[-1],flush=True)
(Z/'decoder_intervals.csv').write_bytes((S/'paired.csv').read_bytes())
save('by_label_mask.csv',cells);save('by_pair.csv',pairs);save('points.csv',points);save('alpha_valid.csv',curves);save('swaps.csv',drift)
(Z/'cases.json').write_text(json.dumps(cases,indent=2))
# Replay locked matched context arms from probabilities, recompute group paired Micro / Macro
hist=[]
for tag in ['A','M']:
 cfgs=read(X/f'{tag}_history_config.json')
 for k,cset in cfgs.items():
  z=np.load(R/('mo_test.npz' if tag=='A' else 'utt_test.npz'));y=z['y'].astype(int);g=z['g']
  group=e.st.draw(g)
  from importlib import import_module
  sys.path.insert(0,str(U/'nine'));dat=import_module('verify').dat
  f,r,h=dat(k,'test');v={}
  for mode in ['local','past','nearest']:
   hh=h if mode=='nearest' else np.stack([np.load(X/f'{tag}_{mode}'/f'Clean_Causal{j}_test.npz')['p'] for j in [1,2,3]])
   m=e.st.decode((f,r,hh),cset[mode])['Q0C'][0]
   v[mode]=e.st.boot(m,None,y,group)
  for aa,bb in [('nearest','local'),('past','local'),('nearest','past')]:
   contrast=aa+'-'+bb
   for met,d in e.st.delta(v[aa],v[bb]).items():
    rr=next(a for a in load(X/f'{tag}_history_paired.csv') if (a['cell'],a['contrast'],a['stage'],a['metric'])==(k,contrast,'Q0C',met))
    assert max(abs(d[t]-float(rr[t])) for t in ['delta','lo','hi'])<1e-7
    hist.append(dict(cell=k,contrast=contrast,metric=met,**d))
save('context.csv',hist)
print('done')
