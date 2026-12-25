"""Speed up independent class updates. Preserve the exact sequential sample order and multiply/add rounding."""
from folds import *
import torch,time
import backbone

@torch.no_grad()
def update(self,pos_protos,neg_protos,feats,gt_labels,observed=None):
    if observed is not None:
        feats,gt_labels=feats[observed],gt_labels[observed]
    mask=gt_labels.eq(1).unsqueeze(-1)
    contrib=(1-self.proto_m)*feats
    for gate,inc in zip(mask.unbind(),contrib.unbind()):
        prev=torch.where(gate,pos_protos,neg_protos)
        nxt=prev*self.proto_m+inc
        pos_protos.copy_(torch.where(gate,nxt,pos_protos))
        neg_protos.copy_(torch.where(gate,neg_protos,nxt))

def prepare():
    api,dev=setup(D)
    from models.models import CARAT
    cls=CARAT
    old=cls.update_protos
    from types import SimpleNamespace
    ob=SimpleNamespace(proto_m=.99)
    torch.manual_seed(781)
    diffs=[]
    for mode in range(5):
        x=torch.randn(64,6,128,device=dev)
        y=torch.randint(0,2,(64,6),device=dev).float()
        if mode==0:y.zero_()
        if mode==1:y.fill_(1)
        obs=None if mode<3 else torch.rand(64,device=dev)>.45
        a,b=torch.randn_like(x[0]),torch.randn_like(x[0])
        u,v=a.clone(),b.clone()
        old(ob,a,b,x,y,obs)
        update(ob,u,v,x,y,obs)
        assert torch.equal(a,u) and torch.equal(b,v)
        diffs.append(float(max((a-u).abs().max(),(b-v).abs().max())))
    print('prototype parity',diffs,flush=True)
    cls.update_protos=update
    return diffs
if __name__=='__main__':
    g,ids,parts=protocol()
    diffs=prepare()
    for k in map(int,sys.argv[1:]):
        d=directory(k)
        if (d/'BASE.json').exists():continue
        mark=d/'runtime.json'
        if not mark.exists():
            start=1
            if (d/'resume.pt').exists():start+=len(torch.load(d/'resume.pt',map_location='cpu',weights_only=False)['hist'])
            frozen(mark,dict(first_vectorized_epoch=start,parity=diffs,sha256=sha(__file__)))
        assert json.loads(mark.read_text())['sha256']==sha(__file__)
        backbone.train(k,g,parts)
