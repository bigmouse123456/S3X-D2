from pathlib import Path
P=Path('../outer_m3ed_tailor_20261225')
q=(P/'adapters.py').read_text().replace('import base\nimport native\n','')
q=q[:q.index('def rawbase')]+'''def load_backend(d,dev):
    base,_=setup(d)
    mod,_=base.build_carat_768(False,dev)
    mod.load_state_dict(torch.load(d/'base.pt',map_location=dev,weights_only=True),strict=True)
    return base.FrozenAlphaReplay(mod)
@torch.no_grad()
def rawbase(backend,data,dev):
    base,_=setup(D)
    arr=[]
    for flag in c.FIX6:
        pred=[]
        m=c.MODE_MASKS[flag].to(dev)
        for ix in torch.arange(len(data['labels'])).split(256):
            z=torch.where(m[None,:,None,None],data['features'][ix].to(dev),data['zero'][ix].to(dev))
            pred.append(base.c0_predict_probs(backend,z).cpu().numpy())
        arr.append(np.concatenate(pred))
    return rep(np.stack(arr))
@torch.no_grad()
def features(backend,x,dev):
    api,_=setup(D)
    loader=api.DataLoader
    def local_loader(*a,**kw):
        kw['num_workers']=0
        return loader(*a,**kw)
    api.DataLoader=local_loader
    try: data=api.extract_carat_lsr(backend.model,x,False,dev)
    finally: api.DataLoader=loader
    assert torch.isfinite(data['features']).all()
    return data
@torch.no_grad()
def check_native(be,x,c0,dev):
    t,tm,v,vm,a,am,y=[q[:64].to(dev) for q in x.tensors]
    labels=torch.arange(6,device=dev)
    errors=[]
    for i,key in enumerate(c.FIX6):
        mt,ma,mv=c.MODE_MASKS[key].float().to(dev)
        prob=be.model(t*mt,tm,v*mv,vm,a*ma,am,labels,torch.ones_like(labels),training=False)[2]
        errors.append(float(np.max(np.abs(prob.cpu().numpy()-c0[0,i,:len(t)]))))
    assert max(errors)<2e-5,errors
    return errors

'''+q[q.index('def make_bank'):]
q=q.replace('(6,n,7)','(6,n,6)').replace('model=base.load_model(dev)','model=load_backend(d,dev)').replace('c0=rawbase(model,x,dev)','''c0=rawbase(model,va,dev)
    errors=check_native(model,x,c0,dev)
    print("C0 replay",errors,flush=True)
    frozen(d/'c0_parity.json',dict(validation=errors))
    del x
    torch.cuda.empty_cache()''').replace('c.TailorS3X(model,hidden=256,labels=7)','c.CaratS3X(model,hidden=256,labels=6)').replace('make,None,tr','make,model,tr').replace('npar==854017','npar==1580806').replace("'BASE.json','b10/READY.json'","'BASE.json','runtime.json','c0_parity.json','b10/READY.json'")
Path('adapters.py').write_text(q)
q=(P/'evaluate.py').read_text().replace("R/'utter.py'","D/'vectorized.py',D/'independent_check.py',EXP/'mosei_unaligned_u2_minimal_3seed_20261202_run1/run_unaligned_3seed.py'").replace("    for k in range(5):\n        d=directory(k)","""    for filename,info in json.loads((D/'raw.json').read_text())['files'].items():
        assert (D/filename).stat().st_size==info['size']
        if not (D/'LOCK.json').exists():assert sha(D/filename)==info['sha256']
    for k in range(5):
        d=directory(k)
        assert json.loads((d/'runtime.json').read_text())['sha256']==sha(D/'vectorized.py')""")
q=q.replace('model=base.load_model(dev)','model=load_backend(d,dev)').replace('c.TailorS3X(model,hidden=256,labels=7)','c.CaratS3X(model,hidden=256,labels=6)').replace('predict_s3x(net,None','predict_s3x(net,model').replace('c0=rawbase(model,x,dev)','c0=rawbase(model,ev,dev)').replace('len(outer),7','len(outer),6').replace('dramas','videos')
q=q.replace('    err=[]',"""    err=[np.max(np.abs(rawbase(model,valid,dev)[0]-np.load(d/'c0_valid.npz')['p']))]""")
Path('evaluate.py').write_text(q)
q=(P/'summary.py').read_text().replace('K,7','K,6').replace('drama','video').replace('minlength=45','minlength=2549').replace('integers(45,size=(20000,45))','integers(2549,size=(20000,2549))').replace('np.ones(45)','np.ones(2549)')
Path('summary.py').write_text(q)
q=(P/'independent_check.py').read_text().replace('dramas','videos')
Path('independent_check.py').write_text(q)
