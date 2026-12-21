from pathlib import Path
import sys
Z=Path(__file__).resolve().parent
sys.path.insert(0,str(Z.parent/'nine/supplement'))
from metrics import *
def emit(name,rows):
 with (Z/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def seal(name,obj,paths):
 data=dict(params=obj,hashes={str(p):c.sha256(p) for p in paths})
 path=Z/name
 if path.exists():assert read(path)==data
 else:
  with path.open('x') as f:json.dump(data,f,indent=2)
 print(name,c.sha256(path),flush=True)
