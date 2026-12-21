import hashlib, numpy as np, torch, itertools, json,sys
from pathlib import Path
from torch import nn
from torch.nn import functional as F
conds=['TA','TV','AV','T','A','V','TAV']
nt=[2,4,5]
def source(n,protocol,split):
 raw=np.load(n+'_'+('train' if protocol=='group' and split=='test' else split)+'.npz')
 g=raw['g'];idx=np.ones(len(g),bool)
 if protocol=='group' and split!='valid':
  groups=sorted(set(g),key=lambda v:hashlib.sha256(('CARAT-20261213|'+v).encode()).digest())
  idx=np.isin(g,groups[:len(groups)//5])
  if split=='train':idx=~idx
 return [torch.from_numpy(raw[k][idx]).float() for k in 'TAV'],torch.from_numpy(raw['y'][idx]).float(),g[idx]
def load(n,protocol,split):
 x,y,g=source(n,protocol,'train');v,t,h=source(n,protocol,split)
 assert not set(g)&set(h)
 X=[];V=[]
 for a,b in zip(x,v):
  sd,mu=torch.std_mean(a,0);sd=sd.clamp_min(1e-5)
  X.append(((a-mu)/sd).clamp(-5,5).cuda())
  V.append(((b-mu)/sd).clamp(-5,5).cuda())
 return X,y.cuda(),g,V,t.cuda(),h
def matrices(L):
 S=torch.tensor(list(itertools.product([0.,1.],repeat=L)),device='cuda');ij=torch.triu_indices(L,L,offset=1,device='cuda')
 P=S[:,ij[0]]*S[:,ij[1]]
 return S,P,ij
def ids(y):
 return (y.long()*(2**torch.arange(y.shape[1]-1,-1,-1,device=y.device)).long()).sum(1)
def smooth(y):
 # Independent Bernoulli reference, add 5% to empirical set frequencies
 S,P,ij=matrices(y.shape[1]);m=y.mean(0)
 b=(S@m.log()+(1-S)@(1-m).log()).exp()
 freq=torch.bincount(ids(y),minlength=len(S))/len(y)
 return .95*freq+.05*b
def masks():
 return torch.tensor([[float(m in c) for m in 'TAV'] for c in conds],device='cuda')
def store(name,**d):
 np.savez(name,**{k:v.detach().cpu().numpy() if torch.is_tensor(v) else v for k,v in d.items()})
