from donor import X,R,c,load,dev
import numpy as np,torch,sys,inspect
from pathlib import Path
M=R.parent/'CARAT_experiments/mmsa_bert768_u2_20261203_run1'
dest=X/'B_standard'
assert (X/'bridge_plan.md').is_file()
# Reuse prior audited CCA tensor lifetime change, preserve FP64 math.
src=inspect.getsource(c.fit_cca_48)
src=src[:src.index('    views =')]+'''    n=len(train_flat_list[0])
    dims=[v.shape[1] for v in train_flat_list]
    d_tot=sum(dims)
    X=torch.empty((n,d_tot),device=device,dtype=torch.float64)
    means=[]
    k=0
    for v,d in zip(train_flat_list,dims):
        a=v.to(device=device,dtype=torch.float64)
        means.append(a.mean(0,keepdim=True))
        X[:,k:k+d]=a-means[-1]
        k+=d
        del a
    cov_all=(X.T @ X)/n
    del X
    torch.cuda.empty_cache()
'''+src[src.index('    cov_blk ='):]
src=src.replace('    M = Linv','    del L,cov_blk,blk\n    M = Linv').replace('    eigvals,','    del cov_all\n    torch.cuda.empty_cache()\n    eigvals,')
exec(src,c.__dict__)
def initialize(evaluate=False):
 sys.path.insert(0,str(M))
 from backbones import build_carat_768
 from models.alpha_es_neighbors import FrozenAlphaReplay
 model,_=build_carat_768(aligned=False,device=dev)
 st=load(M/'unaligned/checkpoints/carat_c0_u2.pt')
 model.load_state_dict(st,strict=True)
 model.eval().requires_grad_(False)
 backend=FrozenAlphaReplay(model)
 cache=load(M/'unaligned/cache/carat_lsr.pt')
 tr,va=cache['train'],cache['valid']
 target=cache['test'] if evaluate else va
 for d,sp in [(tr,'train'),(va,'valid'),(target,'test' if evaluate else 'valid')]:
  assert np.array_equal(d['labels'].numpy(),np.load(R/f'mo_{sp}.npz')['y'])
 g=np.load(R/'mo_train.npz')['g']
 bank=c.build_m1_bank_and_donors(tr,va,target,dev,train_gids=g)
 torch.cuda.empty_cache()
 print('C0 load and CCA ok',torch.cuda.max_memory_reserved()/2**20,flush=True)
 return lambda:c.CaratS3X(backend,256,6),backend,tr,va,target,bank
def test():
 mk,be,tr,va,te,bank=initialize(True)
 for j in (1,2,3):
  net=mk().to(dev).eval()
  net.load_state_dict(load(dest/f's{j}.pt'))
  p=c.predict_s3x(net,be,bank,va,bank['va_lookup'],dev)
  val=np.load(dest/f's{j}_valid.npz')
  assert np.array_equal(p,val['core']) and np.array_equal(bank['va_knn'],val['prior'])
  p=c.predict_s3x(net,be,bank,te,bank['te_lookup'],dev)
  f=dest/f's{j}_test.npz';assert not f.exists()
  np.savez_compressed(f,core=p,prior=bank['te_knn'])
if __name__=='__main__':
 j=int(sys.argv[1]);sys.argv=sys.argv[:1]
 assert not (X/'B_bridge_LOCK.json').exists()
 torch.cuda.set_per_process_memory_fraction(1792*2**20/torch.cuda.get_device_properties(0).total_memory)
 c.set_seed(126)
 mk,be,tr,va,_,bank=initialize()
 c.train_s3x_3seed(mk,be,tr,va,bank,dest,dev,seeds=[j])
 print('reserved MiB',torch.cuda.max_memory_reserved()/2**20)
