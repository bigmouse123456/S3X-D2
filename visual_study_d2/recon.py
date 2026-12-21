import sys,json,csv
from pathlib import Path
import numpy as np,torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
Z=Path(__file__).resolve().parent;R=Z.parent
sys.path.insert(0,str(R/'s3x_all_matrix'))
import core as c
M=R.parent/'CARAT_experiments/mmsa_bert768_u2_20261203_run1/unaligned/cache/carat_lsr.pt'
B=R/'s3x_all_matrix_audit/nine/supplement/B_standard'
d=torch.load(M,map_location='cpu',weights_only=True)
x,t=[d[a]['features'].float() for a in ('train','test')]
for a in ('train','test'):assert np.array_equal(d[a]['labels'].numpy(),np.load(R/f'mo_{a}.npz')['y'])
g=np.load(R/'mo_test.npz')['g'];assert not set(np.load(R/'mo_train.npz')['g'])&set(g)
y=d['test']['labels'].numpy()
mu=x.mean(0,keepdim=True)
def flat(a):return [F.normalize((a[:,m]-mu[:,m]).flatten(1),dim=-1) for m in range(3)]
tr=flat(x);te=flat(t)
print('CCA',flush=True)
av,U=c.fit_cca_48(tr,dim=48,gamma=.1,device='cpu')
def embed(z):return [F.normalize((v-a)@u,dim=-1) for v,a,u in zip(z,av,U)]
trkey=embed(tr);tekey=embed(te)
N=len(t);rng=np.random.default_rng(126)
pick=np.sort(rng.choice(N,800,replace=False))
state=[torch.load(B/f's{j}.pt',weights_only=True,map_location='cpu') for j in [1,2,3]]
dct={};rows=[];summ=[];lab='TAV'
gi=np.unique(g,return_inverse=True)[1];ng=gi.max()+1
w=np.random.default_rng(126).multinomial(ng,np.ones(ng)/ng,2000)
full=x.half()
for m,cond in enumerate(['AV','TV','TA']):
 others=[j for j in range(3) if j!=m]
 def lookup(ids):
  v,ix=(sum(tekey[j][ids]@trkey[j].T for j in others)/2).topk(16,dim=1)
  return ix,(v/.08).softmax(1)
 ii,ww=map(torch.cat,zip(*[lookup(ids) for ids in torch.arange(N).split(128)]))
 vote=(d['train']['labels'][ii]*ww[...,None]).sum(1).numpy()
 ref=np.load(B/'s1_test.npz')['prior'][c.FIX6.index(cond)]
 err=abs(ref-vote)
 print(cond,'kNN check',err.max(),err.mean(),(err.max(1)>1.e-4).sum(),flush=True)
 def weighted(ix,w):
  return torch.cat([torch.einsum('bk,bkld->bld',w[a],full[ix[a],m].float()) for a in torch.arange(N).split(128)])
 donor=weighted(ii,ww)
 rand=torch.LongTensor(np.stack([rng.choice(len(x),16,replace=False) for _ in range(N)]))
 rnd=weighted(rand,ww)
 target=te[m]
 def centered(a):return F.normalize((a-mu[0,m]).flatten(1),dim=1)
 vec={'target':target,'random':centered(rnd),'donor':centered(donor)}
 obs=[t[:,a] if a!=m else donor for a in [0,2,1]]
 for j,st in enumerate(state):
  key=f'cross_base.{m}.'
  v=F.linear(torch.cat(obs,dim=-1),st[key+'weight'],st[key+'bias'])
  vec[f'recon{j+1}']=centered(v)
 # Diagnostic intervention only, keep each downstream head frozen.
 def prob(z):
  xx=torch.cat([t[:,aa] if aa!=m else z for aa in [0,2,1]],-1)
  def lin(h,k):return F.linear(h,st[k+'.weight'],st[k+'.bias'])
  vs=[lin(xx,f'beta.{r}.output') for r in range(3)]
  sm=torch.stack([(q*st[f'clf_weights.{r}']).sum(-1) for r,q in enumerate(vs)],-1)
  agg=lin(F.relu(lin(torch.stack(vs,1).flatten(2),'agg.linear.0')),'agg.output')
  return ((sm.max(-1).values.sigmoid()+agg.sigmoid().mean(1))*.5).numpy()
 zprob={'donor':[],'linear':[],'random':[]}
 for j,st in enumerate(state):
  key=f'cross_base.{m}.'
  for nm,sub in [('donor',donor),('linear',donor),('random',rnd)]:
   if nm!='donor':
    sub=F.linear(torch.cat([t[:,aa] if aa!=m else sub for aa in [0,2,1]],-1),st[key+'weight'],st[key+'bias'])
   zprob[nm].append(prob(sub))
 locked=np.stack([np.load(B/f's{j}_test.npz')['core'][c.FIX6.index(cond)] for j in (1,2,3)])
 pe=np.max(abs(locked-zprob['linear']))
 print('core check',cond,pe,flush=True);assert pe<1e-5
 def stats(pred):
  a=np.asarray(pred)>.25
  def gr(v):
   z=np.zeros((ng,len(a),6))
   np.add.at(z,gi,v.transpose(1,0,2))
   return (np.vstack([np.ones(ng),w])@z.reshape(ng,-1)).reshape(-1,len(a),6)
  tp=gr(a*y);den=gr(a+y)
  return np.stack([(200*tp.sum(-1)/den.sum(-1).clip(1)).mean(1),(200*tp/den.clip(1)).mean((1,2))])
 stats0={k:stats(v) for k,v in zprob.items()}
 for nm in ['random','donor','linear','linear-donor','linear-random']:
  a,*b=nm.split('-');q=stats0[a]-(stats0[b[0]] if b else 0)
  print(cond,nm,q[:,0],flush=True)
  for metric,res in zip(['Micro','Macro'],q):
   lo,hi=np.quantile(res[1:],[.025,.975])
   rows.append(dict(mask=cond,arm=nm,metric=metric,estimate=res[0],low=lo,high=hi,core_max_diff=pe))
 with (Z/'fixed_head.csv').open('w') as f:
  wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
 scores={k:(v*target).sum(1).numpy() for k,v in vec.items() if k!='target'}
 scores['recon']=np.mean([scores['recon'+str(i)] for i in [1,2,3]],0)
 def ci(v):
  val=(w@np.bincount(gi,weights=v))/(w@np.bincount(gi))
  return [v.mean(),*np.quantile(val,[.025,.975])]
 for k in ['random','donor','recon','donor-random','recon-donor','recon-random']:
  a,*b=k.split('-');v=scores[a]-(scores[b[0]] if b else 0)
  val,lo,hi=ci(v)
  summ.append(dict(mask=cond,target=lab[m],method=k,mean=val,low=lo,high=hi,max_vote_error=err.max(),mean_vote_error=err.mean(),mismatches_gt1e4=int((err.max(1)>1e-4).sum())))
  print(k,val,lo,hi,flush=True)
 dct.update({cond+'_'+k:s for k,s in scores.items()})
 if m==0:
  mats=np.concatenate([vec[a][pick].numpy() for a in ['target','donor','recon1']])
  np.savez_compressed(Z/'text_vectors.npz',features=mats,ids=pick,y=y[pick])
with (Z/'reconstruction.csv').open('w') as f:
 wr=csv.DictWriter(f,fieldnames=list(summ[0]));wr.writeheader();wr.writerows(summ)
np.savez_compressed(Z/'scores.npz',**dct)
print('joint TSNE',flush=True)
pc=PCA(n_components=50,svd_solver='randomized',random_state=126).fit_transform(mats)
coords=TSNE(perplexity=35,init='pca',learning_rate='auto',max_iter=1200,random_state=126,n_jobs=1).fit_transform(pc)
np.savez_compressed(Z/'tsne.npz',coords=coords.reshape(3,len(pick),2),ids=pick,y=y[pick])
print('done',flush=True)
