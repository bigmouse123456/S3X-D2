from common import *
def cca(X,V,k):
 # Truncated PCA, ridge SUMCOR. Same projection for external and in-bank queries.
 z=[];v=[];d=min(128,len(X[0])//6)
 for a,b in zip(X,V):
  e,U=torch.linalg.eigh(a.T@a/len(a));R=U[:,-d:]*(e[-d:].clamp_min(0)+.2*e[-d:].mean()).rsqrt()
  z.append(a@R);v.append(b@R)
 w=torch.cat(z,1);M=w.T@w/len(w)
 for j in range(3):M[j*d:(j+1)*d,j*d:(j+1)*d]=0
 e,U=torch.linalg.eigh(M)
 W=U[:,-k:].split(d)
 def project(xs):return torch.stack([F.normalize(a@r,dim=-1) for a,r in zip(xs,W)],0)
 return project(z),project(v)
def retrieval(K,Q,group,own):
 # source-disjoint candidates during training and no external data statistics
 ids_out=[];weights=[]
 for start in range(0,Q.shape[1],384):
  sim=Q[:,start:start+384]@K.transpose(1,2)
  if own:sim.masked_fill_(group[start:start+384,None]==group[None,:],-torch.inf)
  for j,m in enumerate(masks()):
   z=sim[m.bool()].mean(0)
   val,idx=z.topk(64,dim=1)
   assert torch.isfinite(val).all()
   ids_out.append(idx);weights.append((val/.12).softmax(1))
 return [torch.cat([torch.stack(a[i:i+7]) for i in range(0,len(a),7)],1) for a in (ids_out,weights)]
def residual(idx,w,y):
 S,P,ij=matrices(y.shape[1]);f=smooth(y);mu=f@S
 # empirical-Bayes shrinkage of first two moments, then residualized local interaction
 mat=torch.cat([S,P],1);glob=f@mat
 values=mat[ids(y)]
 loc=torch.cat([(values[i]*a[...,None]).sum(-2) for i,a in zip(idx.flatten(0,1).split(1024),w.flatten(0,1).split(1024))])
 loc=loc.reshape(*idx.shape[:2],-1)
 lam=1/(1+32*w.square().sum(-1,keepdim=True));loc=lam*loc+(1-lam)*glob
 L=y.shape[1];i,j=ij
 def logor(m):
  u=m[...,i];v=m[...,j];t=m[...,L:]
  return sum(s*p.clamp_min(.0001).log() for s,p in [(1,t),(1,1-u-v+t),(-1,u-t),(-1,v-t)])
 dt=(logor(loc)-logor(glob)).clamp(-2,2)
 A=S-mu
 return .5*dt@(A[:,i]*A[:,j]).T
def build(n,proto,split):
 if split=='test':assert Path('LOCK.json').is_file()
 root=Path(n+'_'+proto);root.mkdir(exist_ok=True)
 X,y,g,V,t,h=load(n,proto,split)
 K,Q=cca(X,V,32 if n=='mo' else 12);group=torch.tensor(np.unique(g,return_inverse=True)[1],device='cuda')
 entries={}
 if split=='valid':
  i,w=retrieval(K,K,group,True);assert not (group[i]==group[None,:,None]).any()
  tr=residual(i,w,y);entries['tr']=tr
 i,w=retrieval(K,Q,group,False);v=residual(i,w,y)
 print('kernel',n,split,i.shape,v.std().item())
 store(root/('kernel_'+split+'.npz'),val=v,idx=i,weights=w,**entries)
if __name__=='__main__':build(*sys.argv[1:])
