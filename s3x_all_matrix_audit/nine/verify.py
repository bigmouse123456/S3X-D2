import sys,hashlib
from pathlib import Path
O=Path(__file__).resolve().parent;sys.path.insert(0,str(O.parent))
from stats import *
P=R/'paper_final_9cell';A=P/'mosei768_aligned_tailor'; keys=allkeys[:9];ak=keys[5]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def verify():
 for k in keys[5:]:
  path=A if k==ak else P/(k+'_strict')
  lock=path/'LOCK.json';files=read(lock)['files'];assert (path/'summary.json').stat().st_mtime_ns>lock.stat().st_mtime_ns
  for n,h in files.items():
   p=path/n
   if not p.exists():p=P/'m3ed_strict_m3'/n[3:] if n.startswith('m3_') else D/k/n
   assert sha(p)==h,(k,n)
  print(k,'lock ok',len(files))
 for k in keys[:6]:
  name=k[9:] if k.endswith('lddu') else k[9]+k[5:8]+'_'+k.split('_')[-1]
  lock=read(P/'tav_locked'/f'TAV_LOCK_{name}.json')
  p=A if k==ak else S/'S3X' if k==first else D/k
  assert sorted(lock['hashes'].values())==sorted(sha(p/f's{i}.pt') for i in seeds)
  print(k,'TAV weights ok')
def dat(k,s):
 if k not in keys[5:]:return get(k,s)
 p=A if k==ak else D/k;h=p/'m3' if k==ak else P/'m3ed_strict_m3'
 zs=[np.load(p/f's{i}_{s}.npz') for i in seeds]
 t=[np.stack([z[j] for z in zs]) for j in ('core','prior')]
 assert np.array_equal(t[1],np.broadcast_to(t[1][:1],t[1].shape))
 return (*t,np.stack([np.load(h/f'Clean_Causal{i}_{s}.npz')['p'] for i in seeds]))
def calc(k,row):
 path=A if k==ak else P/(k+'_strict') if k.startswith('m3') else D/k
 pref='utt' if k.startswith('m3') else 'mo'
 z={s:np.load(R/f'{pref}_{s}.npz') for s in ('train','valid','test')}
 v,tr,y=[z[s]['y'].astype(int) for s in ('valid','train','test')]
 if k==first:cfg=read(S/'S3X_config.json')['0'];cfg.update(cfg['plans']['Q0'])
 else:cfg=read(path/'config.json')
 valid=dat(k,'valid'); d=fit(valid,v,tr,True)
 assert all(np.array_equal(cfg[t],d[t]) for t in ['lam','w','alpha','cuts','prior'] if t in cfg)
 # Q0C without M3 at its own validation-optimal alpha
 alt=fit(valid,v,tr,False)
 a,b,h=dat(k,'test');group=draw(z['test']['g'],k==first)
 c0=np.load(A/'U2_test.npz')['p'][:6][None] if k==ak else np.load(U/f'{k}_data.npz')['c0']
 arms=decode((a,b,h),d);arms.update(C0=(c0>.25,c0),core=(a>.25,a),noM3=decode((a,b,h),alt)['Q0C'])
 vals={};maps={}
 for name,(mask,prob) in arms.items():
  need=name in ('C0','Q0B','Q0C','A')
  vals[name]=boot(mask,prob if need else None,y,group,maps.get(id(prob)))
  if need:maps[id(prob)]=vals[name]['mAP']
 stats={nm:{m:v[0] for m,v in res.items()} for nm,res in vals.items()}
 comps={'C0':['Q0C'],'core':['A'],'A':['Q0C','Q0B'],'Q0B':['Q0C'],'noM3':['Q0C']}
 cis={new+'-'+base:delta(vals[new],vals[base]) for base,news in comps.items() for new in news}
 err=max(abs(float(row[c])-stats[m][t]) for c,m,t in [(f'{f}_{t.lower()}',m,t) for f,m in zip(['c0','s3xa','q0b','q0c'],['C0','A','Q0B','Q0C']) for t in ('Micro','Macro')]+[('q0c_'+col,'Q0C',metric) for col,metric in zip(['multi','corec','ntco','fp_pair','map'],['Multi','CoRec','NT_Co','FalsePairs','mAP'])])
 assert err<.00051,err
 print(k,err,'Q0C',stats['Q0C']['Micro'],[(key,round(x['Micro']['delta'],3),x['Micro']['sig']) for key,x in cis.items()])
 res=dict(stats=stats,refit=d,alt=alt,ci=cis,err=err,count_checks=int(np.prod(a.shape[:-1])))
 if pref=='utt':
  groups=z['test']['g'];rem=[]
  for g in np.unique(groups):
   sel=groups!=g
   rem.append([float(i-j) for i,j in zip(f1(arms['Q0C'][0][:,:,sel],y[sel]),f1(arms['C0'][0][:,:,sel],y[sel]))])
  res.update(leave_one_show=rem)
 (O/(k+'.json')).write_text(json.dumps(res,indent=2))
def save(rows,file):
 with open(O/file,'w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':
 verify()
 rows=list(csv.DictReader(open(P/'final_9cell_summary.csv')))
 for k in keys[6:]+keys[5:6]+keys[:5]:
  if not (O/(k+'.json')).exists():calc(k,rows[keys.index(k)])
 out=[];pairs=[]
 for k in keys:
  res=read(O/(k+'.json'))
  for name,q in res['stats'].items():out.append(dict(cell=k,arm=name,**q))
  for name,q in res['ci'].items():
   for m,val in q.items():pairs.append(dict(cell=k,contrast=name,metric=m,**val))
 save(out,'results.csv');save(pairs,'paired.csv')
