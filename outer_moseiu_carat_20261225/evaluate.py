"""Seal five training runs, generate all held-out predictions with dummy targets."""
from adapters import *
import platform
def lock():
    protocol()
    paths=[D/f for f in ('PROTOCOL.json','HISTORY_CHECK.json','env.sh','folds.py','backbone.py','context_cv.py','adapters.py','evaluate.py','summary.py','run_adapters.sh')]
    paths += [R/'m3_c4_final_confirmation/stageA_cv_and_lock.py',R/'serial_m1_m2_phase2/data_loader.py',R/'m2_sharedraw_phase2/raw_data_audit.py',R/'m2_sharedraw_phase2/stage1_train_valid_screen.py',D/'vectorized.py',D/'independent_check.py',EXP/'mosei_unaligned_u2_minimal_3seed_20261202_run1/run_unaligned_3seed.py']
    for filename,info in json.loads((D/'raw.json').read_text())['files'].items():
        assert (D/filename).stat().st_size==info['size']
        if not (D/'LOCK.json').exists():assert sha(D/filename)==info['sha256']
    for k in range(5):
        d=directory(k)
        assert json.loads((d/'runtime.json').read_text())['sha256']==sha(D/'vectorized.py')
        for f in ('BASE.json','b10/READY.json','M1.json','READY.json'):
            verify(d/f)
            paths.append(d/f)
    frozen(D/'LOCK.json',{str(p):sha(p) for p in paths})
    verify(D/'LOCK.json')
    print(time.ctime(),'All folds sealed',sha(D/'LOCK.json'),flush=True)
@torch.no_grad()
def predict(k,dev,g,parts,idx,v):
    d=directory(k)
    if (d/'OOF.json').exists():
        verify(d/'OOF.json')
        return
    fit,cal,outer=parts[k]
    assert not set(g[outer]) & set(g[np.r_[fit,cal]])
    cfg=json.loads((d/'cfg.json').read_text())
    c.set_seed(1)
    model=load_backend(d,dev)
    tr=features(model,tensors(fit),dev)
    # Check CCA projection and retrieval against inner validation cache.
    valid=features(model,tensors(cal),dev)
    bank,lookup,votes=query(tr,valid,dev,d)
    err=[np.max(np.abs(rawbase(model,valid,dev)[0]-np.load(d/'c0_valid.npz')['p']))]
    for s in seeds:
        net=c.CaratS3X(model,hidden=256,labels=6).to(dev)
        net.load_state_dict(torch.load(d/f's{s}.pt',map_location=dev,weights_only=True))
        p=c.predict_s3x(net,model,bank,valid,lookup,dev)
        z=np.load(d/f's{s}_valid.npz')
        err.extend([np.max(abs(p-z['core'])),np.max(abs(votes-z['prior']))])
    ctx=infer(d/'b10',dev,cal,idx,v)
    for s in seeds:
        err.append(np.max(abs(ctx[s-1]-np.load(d/f'b10/B10_s{s}_valid.npz')['p'])))
    replay=float(max(err))
    assert replay<1e-5,replay
    x=tensors(outer,blind=True)
    ev=features(model,x,dev)
    assert torch.count_nonzero(ev['labels'])==0
    c0=rawbase(model,ev,dev)
    bank,lookup,votes=query(tr,ev,dev,d)
    sel=lookup[0][1:7].cpu().numpy()
    assert (sel>=0).all() and (sel<len(fit)).all()
    assert (g[fit[sel]]!=g[outer][None,:,None]).all()
    core=[]
    for s in seeds:
        net=c.CaratS3X(model,hidden=256,labels=6).to(dev)
        net.load_state_dict(torch.load(d/f's{s}.pt',map_location=dev,weights_only=True))
        core.append(c.predict_s3x(net,model,bank,ev,lookup,dev))
    core=np.stack(core)
    ctx=infer(d/'b10',dev,outer,idx,v)
    pp=full_probs(c0,core,rep(votes),ctx,cfg)
    for p in pp:assert np.isfinite(p).all() and p.shape==(3,6,len(outer),6)
    bb=decode(pp,cfg)
    assert np.array_equal(bb['N2'].sum(-1),bb['A3'].sum(-1))
    tmp=d/'oof.tmp.npz'
    np.savez_compressed(tmp,ix=outer,cores=core,knn=votes,b10=ctx,donor=fit[sel].astype('i'),**{'p'+str(j):p for j,p in enumerate(pp)},**bb)
    tmp.replace(d/'oof.npz')
    frozen(d/'replay.json',dict(n_held=len(outer),videos=len(set(g[outer])),cal_max_abs=replay,outer_target_input='all zeros',donor_edges=sel.size,overlap=0))
    frozen(d/'OOF.json',{f:sha(d/f) for f in ('oof.npz','replay.json','../LOCK.json')})
    print(time.ctime(),'held-out predictions archived',k+1,len(outer),'replay error',replay,flush=True)
if __name__=='__main__':
    handle=guard(D/'eval.guard')
    idx,v,parts=audit()
    g=join('g')
    lock()
    for k in range(5):
        _,dev=setup(directory(k))
        predict(k,dev,g,parts,idx,v)
    frozen(D/'OUTPUTS.json',{f'fold{k+1}/OOF.json':sha(directory(k)/'OOF.json') for k in range(5)})
