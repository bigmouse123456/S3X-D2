"""CPU-only retrospective decoder comparison. Run fit before test."""
import numpy as np, sys, json, csv, hashlib, time
from pathlib import Path
Z=Path(__file__).resolve().parent; R=Z.parent; U=R/'s3x_all_matrix_audit'; O=U/'nine'; X=O/'supplement'; P=R/'paper_final_9cell'
sys.path.insert(0,str(U))
import stats as st
keys=st.allkeys[:9]; seeds=(1,2,3)
arms=['D0','D1','D2','D3','D4']
spec=dict(D0='fused > .25',D1='locked Q0B',D2='locked Q0C',D3='adjust logits, refit validation count cut per seed/condition at every alpha; export a single classwise probability threshold table',D4='adjust logits with fixed logit(.25) cut',selection='D3 vs D1; D4 vs D0. Max validation Macro, Micro drop <= 0.10 point relative to alpha=0; alpha=0,.01,...,.50 with lower alpha for ties; one per cell.',statistics='3 seeds x Fix6; paired 2000 group draws, seed 126; same draw mode as nine-cell review. No retuning on test. D1 primary simplification, D3 merged; D0,D4 diagnostics. No formal equivalence margin.')
def read(p):return json.loads(p.read_text())
def dump(p,v):
 with (Z/p).open('x') as f:json.dump(v,f,indent=2,allow_nan=False)
def emit(p,rs):
 with (Z/p).open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def paths(k,sp):
 ds='utt' if k.startswith('m3ed') else 'mo'
 b=R/'s3x_all_matrix'/k;tag='Clean_Causal'
 if k==st.first:b=X/'B_standard'
 if ds=='utt':h=P/'m3ed_strict_m3'
 elif k==keys[5]:b=P/k;h=b/'m3'
 elif k==keys[2]:h=R/'tailor_dual/mo';tag='Causal'
 else:h=R/'final_clean'/k[9:]
 return [R/f'{ds}_{sp}.npz']+[b/f's{i}_{sp}.npz' for i in seeds]+[h/f'{tag}{i}_{sp}.npz' for i in seeds]
def data(k,sp,c):
 ps=paths(k,sp)
 with np.load(ps[0]) as z:y=z['y'].astype(int);g=z['g'] if sp=='test' else None
 def stack(lst,name):
  out=[]
  for p in lst:
   with np.load(p) as z:out.append(z[name][:6])
  return np.stack(out)
 abc=stack(ps[1:4],'core'),stack(ps[1:4],'prior'),stack(ps[4:],'p')
 assert all(t.shape==(3,6,*y.shape) and np.isfinite(t).all() for t in abc)
 a,p=st.fuse(abc,c['lam'],c['w'])
 return a,p,y,g
def cuts(score,target):
 out=np.empty((3,6))
 for idx in np.ndindex(out.shape):
  n=int(target[idx]);v=score[idx].flatten().astype(float);assert 0<n<len(v)
  q=np.partition(v,[-n-1,-n]);out[idx]=(q[-n-1]+q[-n])/2
 return out
def folded(t,al,pr):
 return 1/(1+np.exp(-(np.asarray(t)[...,None]+al*pr)))
def decode(p,c):
 b=p>np.asarray(c['cuts'])[:,:,None,None]
 r=st.rank(st.logit(p)-c['alpha']*np.asarray(c['prior']),b.sum(-1))
 assert np.array_equal(b.sum(-1),r.sum(-1))
 out=dict(D0=p>.25,D1=b,D2=r)
 for arm in ['D3','D4']:
  d=c[arm];pr=np.array(c['prior']);table=np.array(d['table'])
  assert table.shape==(3,6,p.shape[-1])
  m=p>table[:,:,None,:]
  assert np.array_equal(m,st.logit(p)-d['alpha']*pr>np.array(d['cut'])[:,:,None,None])
  out[arm]=m
 return out
def fit():
 assert not (Z/'LOCK.json').exists()
 files={Path(__file__).resolve(),U/'stats.py'};cfgs={};sweep=[];vs=[]
 for k in keys:
  source=X/'B_bridge_config.json' if k==st.first else O/(k+'.json')
  f=read(source);ref=f[k]['standard'] if k==st.first else f['refit']
  c={z:ref[z] for z in ['lam','w','alpha','prior','cuts']}
  ps=paths(k,'valid');tr=R/('utt_train.npz' if k.startswith('m3') else 'mo_train.npz')
  files.update([*ps,tr,source]);pr=st.logit(np.load(tr)['y'].astype(float).mean(0))
  np.testing.assert_allclose(c['prior'],pr,rtol=0,atol=1.e-10)
  x,p,y,_=data(k,'valid',c);target=(x>.25).sum((-1,-2));log=st.logit(p)
  b=p>np.asarray(c['cuts'])[:,:,None,None]
  np.testing.assert_allclose(cuts(p,target),c['cuts'],rtol=0,atol=1.e-10)
  for arm,base in [('D3',b),('D4',p>.25)]:
   minmicro=st.f1(base,y)[0]-.10;best=-1.
   for i in range(51):
    al=i/100;z=log-al*pr
    t=cuts(z,target) if arm=='D3' else np.full((3,6),np.log(1/3))
    table=folded(t,al,pr);q=p>table[:,:,None,:]
    if not i:assert np.array_equal(q,base)
    mi,ma=st.f1(q,y);ok=mi>=minmicro
    sweep.append(dict(cell=k,arm=arm,alpha=al,Micro=mi,Macro=ma,minMicro=minmicro,eligible=ok))
    if ok and ma>best:
     best=ma;c[arm]=dict(alpha=al,cut=t.tolist(),table=table.tolist())
  out=decode(p,c)
  for a,m in out.items():
   mi,ma=st.f1(m,y)
   vs.append(dict(cell=k,arm=a,alpha=c[a]['alpha'] if a in c else c['alpha'] if a=='D2' else 0,Micro=mi,Macro=ma,max_abs_Q_gap=int(abs(m.sum((-1,-2))-target).max()),K_change_pct=100*np.mean(m.sum(-1)!=b.sum(-1))))
  cfgs[k]=c;print(k,[(v['arm'],v['alpha'],round(v['Micro'],3),round(v['Macro'],3)) for v in vs[-5:]],flush=True)
 dump('config.json',cfgs);emit('validation.csv',vs);emit('sweep.csv',sweep)
 files.update([Z/n for n in ['config.json','validation.csv','sweep.csv']])
 dump('LOCK.json',dict(spec=spec,files={str(f.relative_to(R)):sha(f) for f in sorted(files)},sealed=time.time()))
 print('LOCK',sha(Z/'LOCK.json'),flush=True)
def test():
 lock=read(Z/'LOCK.json')
 for file,h in lock['files'].items():assert sha(R/file)==h,file
 cfgs=read(Z/'config.json')
 with (U/'cross_review/stages.csv').open() as f:ref={(r['cell'],r['arm']):r for r in csv.DictReader(f)}
 rows=[];pairs=[];cls=[];inputs={};errors=[];condition=[]
 for k in keys:
  for file in paths(k,'test'):inputs[str(file.relative_to(R))]=sha(file)
  c=cfgs[k];x,p,y,g=data(k,'test',c);group=st.draw(g,k==st.first)
  out=decode(p,c);res={}
  for a,m in out.items():
   vals=st.boot(m,None,y,group);res[a]=vals
   q=m.sum(-1);qref=out['D2'].sum(-1)
   row=dict(cell=k,arm=a,groups=len(group[1][0]),N=len(y),**{t:v[0] for t,v in vals.items()},K_change_pct=100*np.mean(q!=qref),K_mean=q.mean(),K_var=q.var(axis=-1).mean(),K_delta=(q-qref).sum(-1).mean(),K_abs_delta=np.abs(q-qref).mean(),zero_pct=100*np.mean(q==0))
   rows.append(row)
   tp=(m*y).sum(-2);n=m.sum(-2);f=200*tp/(n+y.sum(0)).clip(1)
   for l in range(y.shape[1]):
    cls.append(dict(cell=k,arm=a,label=l,train_fraction=1/(1+np.exp(-c['prior'][l])),n_true=int(y[:,l].sum()),n_pred=n[...,l].mean(),F1=f[...,l].mean(),Recall=100*tp[...,l].mean()/max(y[:,l].sum(),1)))
   for j,name in enumerate(st.conds):
    mi,ma=st.f1(m[:,j:j+1],y);condition.append(dict(cell=k,arm=a,condition=name,Micro=mi,Macro=ma,delta_labels=(q[:,j]-qref[:,j]).sum(-1).mean()))
   if a in ['D1','D2']:
    r=ref[k,'Q0B' if a=='D1' else 'Q0C']
    errors.extend(abs(row[t]-float(r[t])) for t in ['Micro','Macro','FP','TruePairs','FalsePairs'])
  assert max(errors)<1e-7,max(errors)
  for a,b in [('D1','D2'),('D3','D2'),('D0','D2'),('D4','D2'),('D3','D1'),('D4','D0'),('D1','D0'),('D3','D4')]:
   for t,z in st.delta(res[a],res[b]).items():
    pairs.append(dict(cell=k,arm=a,ref=b,metric=t,**z))
  print(k,'D3-D2',*[round(res['D3'][t][0]-res['D2'][t][0],3) for t in ['Micro','Macro','Multi','TruePairs','FalsePairs']],flush=True)
 emit('test.csv',rows);emit('paired.csv',pairs);emit('labels.csv',cls);emit('conditions.csv',condition)
 dump('checks.json',dict(sha256_lock=sha(Z/'LOCK.json'),max_abs_reference_error=max(errors),test_inputs=inputs,D2_K_mismatch=0,folded_vs_direct_mismatch=0))
if __name__=='__main__':{'fit':fit,'test':test}[sys.argv[1]]()
