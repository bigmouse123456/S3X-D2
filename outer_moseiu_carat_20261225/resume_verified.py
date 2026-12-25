from folds import *
import signal,time,torch
for k,pid in enumerate((861215,861355,861356)):
    proc=Path(f'/proc/{pid}')
    cmd=(proc/'cmdline').read_bytes().split(b'\0')
    assert (proc/'cwd').resolve()==D and cmd[-3:-1]==[b'backbone.py',str(k).encode()]
    d=directory(k)
    state=torch.load(d/'resume.pt',map_location='cpu',weights_only=False)
    assert state['k']==k and state['plan']==sha(D/'PROTOCOL.json') and len(state['hist'])>0
    assert (d/'base.pt').is_file()
    print('Resume from own last complete checkpoint',pid,k,len(state['hist']))
    os.kill(pid,signal.SIGTERM)
