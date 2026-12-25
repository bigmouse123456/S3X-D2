from pathlib import Path
P=Path('../outer_m3ed_tailor_20261225')
q=(P/'context_cv.py').read_text()
q=q[:q.index('ann_path=')]+'''import csv
ann_path=R.parent/'LDDU/dataset/dataset1/label.csv'

def graph():
    g,ids,_=split()
    with ann_path.open() as f:rows={r['key_id']:r for r in csv.DictReader(f) if r['mode'] in ('train','valid')}
    st=np.array([float(rows[k]['start_time']) for k in ids])
    en=np.array([float(rows[k]['end_time']) for k in ids])
    assert np.isfinite(st).all() and np.isfinite(en).all() and np.all(en>=st)
    past={}
    re=np.zeros((len(ids),2),int)
    vv=np.zeros_like(re,dtype='f')
    for j,name in enumerate(g):
        assert rows[ids[j]]['video_id']==name
        past.setdefault(name,[]).append(j)
    for hist in past.values():
        hist.sort(key=lambda i:(st[i],en[i],i))
        for pos,i in enumerate(hist):
            prev=[j for j in hist[:pos] if en[j]<=st[i]][-2:]
            re[i,2-len(prev):]=prev
            vv[i,2-len(prev):]=1
'''+q[q.index('    start=0'):]
q=q.replace('M3ED','MOSEI_U').replace('==45','==2549').replace('dramas','videos').replace(',7,torch.full((7,)',',6,torch.full((6,)').replace('L=7','L=6')
Path('context_cv.py').write_text(q)
