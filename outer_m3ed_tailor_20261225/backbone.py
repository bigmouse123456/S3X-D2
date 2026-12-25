from folds import *
import time
g,ids,parts=protocol()
print('Protocol',sha(D/'PROTOCOL.json'),[[len(q) for q in sp] for sp in parts],flush=True)
for k in map(int,sys.argv[1:]):
    d=directory(k)
    try: handle=guard(d/'train.guard')
    except BlockingIOError:continue
    if (d/'BASE.json').exists():continue
    base,device=setup(d)
    print(time.ctime(),'start',d,flush=True)
    x={sp:tensors(ix) for sp,ix in zip(('train','valid'),parts[k][:2])}
    base.train_base(x,device)
    assert json.loads((d/'base_training.json').read_text())['best_sha256']==sha(d/'base.pt')
    frozen(d/'BASE.json',{f:sha(d/f) for f in ['base.pt','base_training.json']})
    print(time.ctime(),'finished',d,flush=True)
    handle.close()
