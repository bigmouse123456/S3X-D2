import sys,os,time,json
from pathlib import Path
import numpy as np, torch
X=Path(__file__).resolve().parent;R=X.parents[2];P=R/'paper_final_9cell';D=R/'s3x_all_matrix'
sys.path[:0]=[str(D),str(R/'tailor_dual')]
import core as c
dev='cuda:0'
def load(p):return torch.load(p,map_location='cpu',weights_only=True)
def store(tag):
 global ds,folder,pref
 ds='utt' if tag=='M' else 'mo'
 os.environ['DS']=ds
 folder=P/'mosei768_aligned_tailor' if tag=='A' else R/'tailor_dual'/ds
 pref='cache_' if tag=='A' else ''
def dataset(s):
 cache=load(folder/(pref+s+'.pt'));z=np.load(R/f'{ds}_{s}.npz')
 assert np.array_equal(cache['labels'].numpy(),z['y'])
 return cache,z['g']
def factory():
 import native
 m=native.build_tailor('cpu')
 state=load(folder/'base.pt')
 cls={k[len('cross_classifier.'):]:v for k,v in state.items() if k.startswith('cross_classifier.')}
 m.cross_classifier.load_state_dict(cls,strict=True)
 assert all(torch.equal(v,cls[k]) for k,v in m.cross_classifier.state_dict().items())
 m.eval().requires_grad_(False)
 return lambda:c.TailorS3X(m,labels=7 if ds=='utt' else 6)
def bank(tr,g,split,gg,arm,seed,sp):
 a=tr['features'].half();n=len(a);v=len(gg)
 assert set(g).isdisjoint(gg)
 _,inv=np.unique(g,return_inverse=True);ni=inv.max()+1
 def look(idx):
  ix=torch.tensor(idx,device=dev,dtype=torch.long)[None].expand(8,-1,-1)
  return ix,torch.full((1,1,idx.shape[1]),1./idx.shape[1],device=dev).expand_as(ix)
 if arm=='mean':
  vals=a.float().flatten(1)
  ix=torch.from_numpy(inv)
  agg=torch.zeros(ni,vals.shape[1]).index_add_(0,ix,vals)
  totals=vals.sum(0,keepdim=True)
  vals=torch.cat([(totals-agg)/(n-torch.bincount(ix))[:,None],totals/n]).reshape(-1,*a.shape[1:])
  ti=inv[:,None];vi=np.full((v,1),ni)
 else:
  def draw(groups,s):
   rng=np.random.default_rng(77771+seed*117+['train','valid','test'].index(s))
   arr=np.empty((len(groups),16),dtype=np.int64)
   for i,h in enumerate(groups):
    while True:
     q=rng.integers(n,size=16)
     if len(set(q))==16 and not np.any(g[q]==h):break
    arr[i]=q
   assert not (g[arr]==groups[:,None]).any()
   return arr
  ti=draw(g,'train');vi=draw(gg,sp);vals=a
 print(arm,seed,sp,'excluded same group',len(ti),len(vi),flush=True)
 return dict(own_features=vals.to(dev),base_rate=tr['labels'].float().mean(0).to(dev),tr_lookup=look(ti),va_lookup=look(vi),va_knn=np.zeros((6,v,split['labels'].shape[-1]),'f'))
def train(tag):
 store(tag);mk=factory();tr,g=dataset('train');va,gg=dataset('valid')
 for seed in [1,2,3]:
  for arm in ['mean','random']:
   dest=X/(tag+'_'+arm)
   if (dest/f's{seed}_valid.npz').exists():continue
   assert not (X/(tag+'_donor_LOCK.json')).exists()
   b=bank(tr,g,va,gg,arm,seed,'valid')
   c.train_s3x_3seed(mk,None,tr,va,b,dest,dev,seeds=[seed])
   del b;torch.cuda.empty_cache()
   print('reserved MiB',torch.cuda.max_memory_reserved()/2**20,flush=True)
if __name__=='__main__':
 torch.cuda.set_per_process_memory_fraction(1760*2**20/torch.cuda.get_device_properties(0).total_memory)
 train(sys.argv[1])
