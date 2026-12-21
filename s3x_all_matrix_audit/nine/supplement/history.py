import os as _os
from pathlib import Path as _Path
_WORKSPACE = _Path(_os.environ.get('S3X_WORKSPACE', _Path(__file__).resolve().parents[4])).expanduser().resolve()
from donor import *
import inspect,csv,pickle
# Retain the full training/validation loop. Delete all test handling.
s=inspect.getsource(c.train_clean_m3_3seed)
s=s[:s.index('        p_te = eval_split')].replace('    te = prep(te_raw)','').replace('and te_f.is_file():',':').replace("            te_all.append(np.load(te_f)['p'][:6])","").replace('                best_loss = vloss','                best_loss = vloss; best_ep = ep')
s+="        print(out_dir.name,seed,best_ep,best_loss,flush=True)\n"
exec(s,c.__dict__)
def base(tag,parts):
 meta={}
 if tag=='A':
  with open(str(_WORKSPACE / 'datasets/CMU-MOSEI/mmsa_bert/Processed/aligned_50.pkl'),'rb') as f:raw=pickle.load(f)
  rows=list(csv.DictReader(open(str(_WORKSPACE / 'LDDU/dataset/dataset1/label.csv'))))
 else:
  ann=json.loads(Path(str(_WORKSPACE / 'datasets/M3ED/official/annotation.json')).read_text())
  ts=lambda t:tuple(map(int,t.replace('.',':').split(':')))
  info={uid:((show,d),i,ts(x['StartTime']),ts(x['EndTime'])) for show,ds in ann.items() for d,data in ds.items() for i,(uid,x) in enumerate(data['Dialog'].items())}
 for sp in parts:
  z=np.load(R/f'{"utt" if tag=="M" else "mo"}_{sp}.npz')
  if tag=='A':
   items=[r for r in rows if r['mode']==sp]
   assert np.array_equal([r['video_id'] for r in items],z['g'])
   rec=[(r['video_id'],(float(r['start_time']),float(r['end_time']),i),float(r['start_time']),float(r['end_time'])) for i,r in enumerate(items)]
   def pool(v):
    a=np.nan_to_num(v.astype('f'),nan=0.,posinf=0.,neginf=0.)
    mask=(np.abs(a).sum(-1)>0).astype('f')
    return (a*mask[...,None]).sum(1)/mask.sum(1,keepdims=True).clip(1.)
   q={m:pool(raw[sp][key]) for m,key in zip('TAV',['text','audio','vision'])}
  else:
   rec=[info[u.split('_',1)[1]] for u in z['id']]
   assert np.array_equal([r[0][0] for r in rec],z['g'])
   q={m:z[m].astype('f') for m in 'TAV'}
  q['y']=z['y'].astype('f')
  by={};hist=[[] for _ in rec]
  for i in sorted(range(len(rec)),key=lambda i:rec[i][1]):
   group,order,t,end=rec[i]
   if end<t:continue
   seq=by.setdefault(group,[])
   hist[i]=[j for j in seq if rec[j][3]<=t and rec[j][1]<order]
   seq.append(i)
  assert len(rec)==len(q['y'])
  if tag=='A':
   ix,v=c.build_causal_neighbors(z['g'],[r[2] for r in rec],[r[3] for r in rec])
   assert all(list(ix[i,:int(v[i].sum())])==hist[i][-2:][::-1] for i in range(len(hist)))
  else:assert sum(min(2,len(h)) for h in hist)=={'train':32624,'valid':5208,'test':7825}[sp]
  meta[sp]=q,hist
 return meta
def prep(tag,sp,arm,seed,meta):
 q,hist=meta[sp];rng=np.random.default_rng(70102+seed*10+['train','valid','test'].index(sp))
 ix=np.zeros((len(hist),2),'int64');v=np.zeros_like(ix,'f');changed=0
 for i,h in enumerate(hist):
  n=min(2,len(h))
  if arm=='local' or not n:continue
  sel=sorted(rng.choice(len(h),size=n,replace=False),reverse=True) if len(h)>2 else list(range(n-1,-1,-1))
  ids=[h[j] for j in sel]
  ix[i,:n]=ids;v[i,:n]=1
  changed+=int(set(ids)!=set(h[-2:]))
 assert arm=='local' or all(v[i].sum()==min(len(h),2) for i,h in enumerate(hist))
 print(tag,sp,seed,arm,'edges',int(v.sum()),'choice',sum(len(h)>2 for h in hist),'changed',changed,flush=True)
 return dict(q,nb_idx=ix,nb_val=v)
def train_context(tag):
 data=base(tag,['train','valid'])
 for seed in [1,2,3]:
  for arm in ['local','past']:
   dest=X/(tag+'_'+arm)
   assert not (X/(tag+'_history_LOCK.json')).exists()
   tr,va=[prep(tag,sp,arm,seed,data) for sp in ('train','valid')]
   c.train_clean_m3_3seed(tr,va,None,dest,dev,seeds=[seed])
   print('peak MiB',torch.cuda.max_memory_reserved()/2**20,flush=True)
if __name__=='__main__':
 torch.cuda.set_per_process_memory_fraction(1760*2**20/torch.cuda.get_device_properties(0).total_memory)
 for tag in sys.argv[1:]:train_context(tag)
