"""Move only the designated worker after an atomic epoch checkpoint."""
from folds import *
import time,signal,torch,subprocess
pid=861949
d=directory(3)
proc=Path(f'/proc/{pid}')
def check():
    assert (proc/'cwd').resolve()==D
    assert (proc/'cmdline').read_bytes().split(b'\0')[-3:-1]==[b'vectorized.py',b'3']
    assert not (d/'BASE.json').exists()
check()
p=d/'resume.pt'
before=p.stat().st_ino
while before==p.stat().st_ino:
    time.sleep(.2)
    check()
assert int(subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=memory.free','--format=csv,noheader,nounits']))>13500
x=torch.load(p,map_location='cpu',weights_only=False)
assert x['plan']==sha(D/'PROTOCOL.json') and x['k']==3 and 0<len(x['hist'])<20
check()
frozen(d/'move.json',dict(epoch=len(x['hist']),state=sha(p),before_gpu=2,after_gpu=0))
print(time.ctime(),'Move fold 4 after epoch',len(x['hist']),flush=True)
os.kill(pid,signal.SIGTERM)
