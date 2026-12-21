from donor import X,dev,c,load
import donor,torch,inspect,time,os
import sys
sys.path.insert(0,str(X.parent))
from verify import *
cells={'U':[keys[2]],'A':[keys[5]],'M':keys[6:],'B':[keys[0]]}
arms={'donor':['mean','random','cca','full','baseline'],'history':['local','past','nearest'],'bridge':['standard','historical']}
def prefix(tag):return 'utt' if tag=='M' else 'mo'
def datasets(tag,kind):return cells[tag] if kind!='donor' else cells[tag][-1:]
def files(tag,kind):
 fs=[X/n for n in ['PLAN.md','donor.py','history.py','experiment.py','metrics.py']]+[D/'core.py',U/'stats.py',O/'verify.py']
 ds=prefix(tag)
 fs+=[R/f'{ds}_{s}.npz' for s in ('train','valid')]
 for k in datasets(tag,kind):
  folder=A if k==ak else S/'S3X' if k==first else D/k
  head,pr=(P/'m3ed_strict_m3','Clean_Causal') if tag=='M' else (A/'m3','Clean_Causal') if tag=='A' else (T/'mo','Causal') if tag=='U' else (R/'final_clean/unaligned_carat','Clean_Causal')
  for seed in seeds:
   for root,stem in [(folder,'s'),(head,pr)]:
    fs.extend(root/f'{stem}{seed}{suf}' for suf in ['.pt','_valid.npz'])
 if kind=='donor':
  donor.store(tag)
  fs.extend([T/'native.py',donor.folder/'base.pt',donor.folder/'U2_valid.npz']+[donor.folder/(donor.pref+s+'.pt') for s in ('train','valid')])
 if kind=='history':
  if tag=='M':fs+=[R.parent/'datasets/M3ED/official/annotation.json']
  else:fs+=[R.parent/'LDDU/dataset/dataset1/label.csv',R.parent/'datasets/CMU-MOSEI/mmsa_bert/Processed/aligned_50.pkl']
 if kind=='bridge':
  fs+=[X/'bridge.py',M/'unaligned/checkpoints/carat_c0_u2.pt',M/'unaligned/cache/carat_lsr.pt',D/'backbones.py']
 for arm in arms[kind][:1 if kind=='bridge' else 2]:
  stem='Clean_Causal' if kind=='history' else 's'
  fs.extend(X/f'{tag}_{arm}'/f'{stem}{seed}{suf}' for seed in seeds for suf in ['.pt','_valid.npz'])
 return sorted(set(fs))
def inputs(tag,kind,k,sp):
 a,b,h=dat(k,sp)
 folder=lambda arm:X/f'{tag}_{arm}'
 def arr(arm):
  head=kind=='history'
  return np.stack([np.load(folder(arm)/f'{"Clean_Causal" if head else "s"}{j}_{sp}.npz')['p' if head else 'core'] for j in seeds])
 if kind=='history':return dict(local=(a,b,arr('local')),past=(a,b,arr('past')),nearest=(a,b,h))
 if kind=='bridge':
  pri=np.stack([np.load(folder('standard')/f's{j}_{sp}.npz')['prior'] for j in seeds])
  return dict(standard=(arr('standard'),pri,h),historical=(a,b,h))
 folder0=A if tag=='A' else T/prefix(tag)
 c0=np.load(folder0/f'U2_{sp}.npz')['p'][:6]
 zero=np.zeros_like(a)
 return dict(mean=(arr('mean'),zero,h),random=(arr('random'),zero,h),cca=(a,zero,h),full=(a,b,h),baseline=(np.stack([c0]*3),zero,h))
def fitter():
 src=inspect.getsource(fit);ns=dict(globals())
 exec(src[:src.index(' lam=[]')]+' lam=[[0.,0.] for _ in a]\n'+src[src.index(' base=fuse'):],ns)
 return ns['fit']
def lock(tag,kind):
 file=X/f'{tag}_{kind}_LOCK.json'
 if not file.exists():
  ds=prefix(tag)
  tr,v=[np.load(R/f'{ds}_{s}.npz')['y'].astype(int) for s in ('train','valid')]
  cfg={};no=fitter()
  for k in datasets(tag,kind):
   cfg[k]={}
   for arm,abc in inputs(tag,kind,k,'valid').items():
    d=(no if kind=='donor' and arm!='full' else fit)(abc,v,tr)
    if arm in ['full','historical','nearest']:
     assert d==read(O/(k+'.json'))['refit']
    if arm=='baseline':assert d==read(O/'fair_configs.json')[k]['C0+M3+M4']
    print(k,arm,d['w'],d['alpha'],d['valid_count_diff'],flush=True)
    cfg[k][arm]=d
  config=X/f'{tag}_{kind}_config.json'
  c.write_json(config,cfg)
  entries={str(p):c.sha256(p) for p in files(tag,kind)+[config]}
  with file.open('x') as f:json.dump(dict(entries=entries,timestamp_ns=time.time_ns()),f,indent=2)
 verify_lock(tag,kind)
def verify_lock(tag,kind):
 file=X/f'{tag}_{kind}_LOCK.json'
 entries=read(file)['entries']
 for p,h in entries.items():assert c.sha256(p)==h,p
 print('verified',file.name,len(entries),flush=True)
def save_test(dest,seed,fn,**kw):
 path=dest/f'{fn}{seed}_test.npz'
 assert not path.exists()
 np.savez_compressed(path,**kw)
@torch.no_grad()
def hist_test(tag):
 import history as hh
 data=hh.base(tag,['train','valid','test']);tr=data['train'][0]
 for arm in ('local','past'):
  dest=X/f'{tag}_{arm}'
  for j in seeds:
   net=c.CleanCtxHead([tr[m].shape[1] for m in 'TAV'],tr['y'].shape[1]).to(dev).eval()
   net.load_state_dict(load(dest/f'Clean_Causal{j}.pt'))
   for s in ['valid','test']:
    d=hh.prep(tag,s,arm,j,data)
    x=[torch.tensor((d[m]-tr[m].mean(0))/tr[m].std(0).clip(1e-6),device=dev) for m in 'TAV']
    ids,val=[torch.tensor(d[m],device=dev) for m in ['nb_idx','nb_val']]
    def pred(arr,conds):
     return np.stack([torch.cat([net([t[ii] for t in arr],c.MODE_MASKS[q].to(dev).float().expand(len(ii),-1),[t[ids[ii]] for t in arr],val[ii]).sigmoid() for ii in torch.arange(len(ids),device=dev).split(512)]).cpu().numpy() for q in conds])
    pp=pred(x,c.FIX6)
    assert np.array_equal(pp[[2,4,5]],pred([torch.randn_like(x[0])*1000,*x[1:]],['AV','A','V']))
    if s=='valid':assert np.array_equal(pp,np.load(dest/f'Clean_Causal{j}_valid.npz')['p'])
    else:save_test(dest,j,'Clean_Causal',p=pp)
def donor_test(tag):
 donor.store(tag);mk=donor.factory();tr,g=donor.dataset('train')
 for s in ['valid','test']:
  d,gg=donor.dataset(s)
  for arm in ('mean','random'):
   dest=X/f'{tag}_{arm}'
   for j in seeds:
    net=mk().to(dev).eval();net.load_state_dict(load(dest/f's{j}.pt'))
    b=donor.bank(tr,g,d,gg,arm,j,s)
    pp=c.predict_s3x(net,None,b,d,b['va_lookup'],dev)
    if s=='valid':assert np.array_equal(pp,np.load(dest/f's{j}_valid.npz')['core'])
    else:save_test(dest,j,'s',core=pp)
    del b
if __name__=='__main__':
 tag,kind,stage=sys.argv[1:]
 if stage=='lock':lock(tag,kind)
 else:
  verify_lock(tag,kind)
  torch.cuda.set_per_process_memory_fraction(1760*2**20/torch.cuda.get_device_properties(0).total_memory)
  if kind=='history':hist_test(tag)
  elif kind=='donor':donor_test(tag)
  else:
   import bridge
   bridge.test()
  print('reserved MiB',torch.cuda.max_memory_reserved()/2**20)
