from experiment import *
from decoder import decode as compact
def choose():
 opt={}
 for k in keys:opt[k]={}
 for r in csv.DictReader((Z/'sweep.csv').open()):
  if r['arm']=='D3' and r['eligible']=='True':opt[r['cell']][float(r['alpha'])]=float(r['Macro'])
 eligible=sorted(set.intersection(*(set(o) for o in opt.values())))
 return max(eligible,key=lambda a:np.mean([o[a] for o in opt.values()])),eligible
def main():
 for path,h in read(Z/'LOCK.json')['files'].items():assert sha(R/path)==h
 cfg=read(Z/'config.json');alpha,grid=choose()
 print('eligible',grid,'selected',alpha,flush=True)
 ds={};val=[]
 for k in keys:
  c=cfg[k];x,p,y,_=data(k,'valid',c)
  score=st.logit(p)-alpha*np.asarray(c['prior']);target=(x>.25).sum((-1,-2))
  t=cuts(score,target);table=folded(t,alpha,np.array(c['prior']))
  d=compact(p,table=table);base=decode(p,c)
  assert np.array_equal(d,score>t[:,:,None,None])
  mi,ma=st.f1(d,y);m0=st.f1(base['D1'],y)[0];assert mi>=m0-.10
  val.append(dict(cell=k,Micro=mi,Macro=ma,dMicro=mi-m0,q_gap=int(abs(d.sum((-1,-2))-target).max())))
  ds[k]=table.tolist()
 dump('shared_config.json',dict(alpha=alpha,tables=ds))
 emit('shared_validation.csv',val)
 files=['shared.py','decoder.py','shared_config.json','shared_validation.csv','LOCK.json']
 dump('shared_LOCK.json',dict(files={f:sha(Z/f) for f in files},time=time.time(),rule='Exploratory follow-up after D0-D4 test. D5 uses a single D3 alpha selected across all nine by mean validation macro, subject to each validation Micro >= D1 - 0.10. Same grid, ascending first maximum.',eligible=grid))
 lock=read(Z/'shared_LOCK.json')
 for f,h in lock['files'].items():assert sha(Z/f)==h
 checks=read(Z/'checks.json')
 pts=[];pairs=[];counts={};n=0
 for k in keys:
  for path in paths(k,'test'):assert checks['test_inputs'][str(path.relative_to(R))]==sha(path)
  c=cfg[k];x,p,y,g=data(k,'test',c);group=st.draw(g,k==st.first)
  o=decode(p,c)
  b=compact(p,**{i:c[i] for i in ['cuts','alpha','prior']})
  assert np.array_equal(b,o['D2']) and np.array_equal(compact(p,table=c['D3']['table']),o['D3'])
  n+=b.size
  d=compact(p,table=ds[k])
  st5=st.boot(d,None,y,group)
  q=d.sum(-1);qref=b.sum(-1)
  pts.append(dict(cell=k,arm='D5',groups=group[1].shape[1],N=len(y),**{t:v[0] for t,v in st5.items()},K_change_pct=100*np.mean(q!=qref),K_mean=q.mean(),K_var=q.var(axis=-1).mean(),K_delta=(q-qref).sum(-1).mean(),K_abs_delta=np.abs(q-qref).mean(),zero_pct=100*np.mean(q==0)))
  for ref in ('D2','D1','D3'):
   new=st.delta(st5,st.boot(o[ref],None,y,group))
   for t,z in new.items():pairs.append(dict(cell=k,arm='D5',ref=ref,metric=t,**z))
   if ref=='D2':print(k,*[('%+.3f'%new[t]['delta'])+('*' if new[t]['sig'] else '') for t in ('Micro','Macro','Multi','TruePairs','FalsePairs')],flush=True)
 emit('shared_test.csv',pts);emit('shared_paired.csv',pairs);dump('compact_check.json',dict(test_bits_per_decoder=n,D2_mismatches=0,D3_mismatches=0))
if __name__=='__main__':main()
