import numpy as np, csv,ast,pickle,json,time,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
R=D.parent
p=Path('/home/lyz/datasets/CMU-MOSEI/mmsa_bert/Processed/unaligned_50.pkl')
label=Path('/home/lyz/LDDU/dataset/dataset1/label.csv')
assert not (D/'raw.json').exists()
print('Reading MMSA archive',time.ctime(),flush=True)
with p.open('rb') as f:data=pickle.load(f)
data={sp:data[sp] for sp in ['train','valid']}
with label.open() as f:rows=[r for r in csv.DictReader(f) if r['mode'] in data]
names=[]; audit={}
for sp,x in data.items():
    y=np.load(R/f'mo_{sp}.npz')
    ids=[s.decode() if isinstance(s,bytes) else str(s) for s in x['id']]
    rr=[r for r in rows if r['mode']==sp]
    assert ids==[r['key_id'] for r in rr]
    assert np.array_equal(y['g'],[r['video_id'] for r in rr])
    labels=np.zeros_like(y['y'])
    for i,r in enumerate(rr):
        indices=[j-4 for j in ast.literal_eval(r['tgt'])[1:-1]]
        assert all(0<=a<6 for a in indices)
        labels[i,indices]=1
    assert np.array_equal(labels,y['y'])
    names+=ids
    pooled=np.load(R/f'm2_sharedraw_phase2/cache_tv/MOSEI_U_{sp}.npz')
    assert np.array_equal(pooled['g'],y['g']) and np.array_equal(pooled['y'],labels)
    for m,field in zip('TAV',('text','audio','vision')):
        a=x[field]
        fp=D/f'{sp}_{m}.npy'
        dest=np.lib.format.open_memmap(fp,mode='w+',dtype='f',shape=a.shape)
        ref=pooled[m]
        for start in range(0,len(a),128):
            sl=slice(start,start+128)
            z=np.nan_to_num(a[sl].astype('f'),nan=0,posinf=0,neginf=0)
            dest[sl]=z
            mask=(np.abs(z).sum(-1)>0).astype('f')
            mu=(z*mask[...,None]).sum(1)/mask.sum(1,keepdims=True).clip(1)
            assert np.array_equal(mu,ref[sl]),(sp,field,start)
        dest.flush()
        del dest
        h=hashlib.sha256()
        with fp.open('rb') as f:
            for chunk in iter(lambda:f.read(1<<22),b''):h.update(chunk)
        audit[fp.name]=dict(shape=a.shape,sha256=h.hexdigest(),size=fp.stat().st_size)
        print(sp,m,a.shape,'alignment and pooling verified',flush=True)
assert len(set(names))==len(names)==18197
np.save(D/'ids.npy',np.array(names))
(D/'raw.json').write_text(json.dumps(dict(mmsa=str(p),files=audit,rows=len(names),splits=list(data),note='Combined source pickle deserialized. Only train and valid retained. No official test scoring, feature selection or label fitting.'),indent=2))
