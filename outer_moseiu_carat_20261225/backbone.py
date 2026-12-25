from folds import *
import torch,time,random
from sklearn.metrics import f1_score
def save(p,obj):
    tmp=p.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(p)
def train(k,g,parts):
    d=directory(k)
    handle=guard(d/'train.guard')
    if (d/'BASE.json').exists():return
    api,device=setup(d)
    tr,va,_=parts[k]
    print(time.ctime(),'start fold',k+1,len(tr),len(va),flush=True)
    mask=api.sample_gated_availability(len(va),api.U2_CFG,np.random.default_rng(4119),'cpu')
    api.set_seed(1)
    net,_=api.build_carat_768(False,device)
    x=tensors(tr)
    xv=tensors(va)
    train_loader=torch.utils.data.DataLoader(x,batch_size=64,shuffle=True,drop_last=True,num_workers=0,pin_memory=True)
    val_loader=torch.utils.data.DataLoader(xv,batch_size=128,shuffle=False,num_workers=0,pin_memory=True)
    opt=torch.optim.AdamW(net.parameters(),lr=5e-5,weight_decay=.01)
    ids=torch.arange(6,device=device)
    ones=torch.ones_like(ids)
    best=-1.
    history=[]
    resume=d/'resume.pt'
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=False)
        assert state['plan']==sha(D/'PROTOCOL.json') and state['k']==k
        net.load_state_dict(state['net'])
        opt.load_state_dict(state['opt'])
        history=state['hist']
        best=max(r['val_score'] for r in history)
        torch.set_rng_state(state['rng'])
        torch.cuda.set_rng_state(state['cuda'])
        np.random.set_state(state['np'])
        random.setstate(state['random'])
        del state
    def forward(data,avail=None,training=False):
        t,tm,v,vm,a,am,y=[z.to(device,non_blocking=True) for z in data]
        if avail is not None:
            mt,ma,mv=avail.to(device).T
            t=t.masked_fill(~mt[:,None,None],0.)
            v=v.masked_fill(~mv[:,None,None],0.)
            a=a.masked_fill(~ma[:,None,None],0.)
        if training:return net(t,tm,v,vm,a,am,ids,ones,groundTruth_labels=y,training=True)[0]
        return net(t,tm,v,vm,a,am,ids,ones,training=False)[2]
    for epoch in range(len(history)+1,21):
        t0=time.monotonic()
        net.train()
        rng=np.random.default_rng(np.random.SeedSequence([2000001,epoch-1]))
        losses=[]
        for i,data in enumerate(train_loader):
            avail=api.sample_gated_availability(len(data[0]),api.U2_CFG,rng,'cpu')
            loss=forward(data,avail,True)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            losses.append(loss.detach())
            if epoch==1 and i in [1,20,100]: print('batch',i,'seconds',round(time.monotonic()-t0,2),'memory',torch.cuda.max_memory_reserved()/2**20,flush=True)
        net.eval()
        with torch.no_grad():
            p=torch.cat([forward(b) for b in val_loader]).cpu().numpy()
            mix=torch.cat([forward(b,mask[i*128:(i+1)*128]) for i,b in enumerate(val_loader)]).cpu().numpy()
        y=xv.tensors[-1].numpy()
        mm=~mask.numpy().all(1)
        tav=float(f1_score(y,p>.25,average='micro',zero_division=0))
        missing=float(f1_score(y[mm],mix[mm]>.25,average='micro',zero_division=0))
        val=.7*missing+.3*tav
        loss=float(torch.stack(losses).mean())
        assert np.isfinite(loss) and np.isfinite(mix).all() and np.isfinite(p).all()
        if val>best:
            best=val
            save(d/'base.pt',net.state_dict())
        row=dict(epoch=epoch,loss=loss,val_score=val,tav=tav,mix=missing,sec=round(time.monotonic()-t0,2),MiB=int(torch.cuda.max_memory_reserved()/2**20))
        history.append(row)
        save(resume,dict(net=net.state_dict(),opt=opt.state_dict(),hist=history,rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),np=np.random.get_state(),random=random.getstate(),plan=sha(D/'PROTOCOL.json'),k=k))
        print(time.ctime(),row,flush=True)
    frozen(d/'base_training.json',dict(history=history,best_epoch=int(np.argmax([r['val_score'] for r in history]))+1,seed=1,best=best))
    frozen(d/'BASE.json',{f:sha(d/f) for f in ('base.pt','base_training.json')})
    print(time.ctime(),'done',k+1,flush=True)
if __name__=='__main__':
    g,ids,parts=protocol()
    print('Protocol',sha(D/'PROTOCOL.json'),[[len(q) for q in sp] for sp in parts],flush=True)
    for k in map(int,sys.argv[1:]):train(k,g,parts)
