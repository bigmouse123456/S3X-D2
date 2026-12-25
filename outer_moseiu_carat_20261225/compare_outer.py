"""Read completed aggregate tables only. No tuning or selection."""
import csv,json,hashlib
from pathlib import Path
here=Path(__file__).resolve().parent
def rows(d,f):
    with (d/f).open() as h:
        return list(csv.DictReader(h))
def calc(d,ds):
    checks=json.loads((d/'CHECKS.json').read_text())
    for f,code in checks['files'].items():
        assert hashlib.sha256((d/f).read_bytes()).hexdigest()==code
    data=rows(d,'scores.csv')
    tests=rows(d,'paired_primary.csv')
    order=sorted(tests,key=lambda x:float(x['p_raw']))
    largest=0
    for j,test in enumerate(order):
        largest=max(largest,min(1,(6-j)*float(test['p_raw'])))
        assert abs(float(test['p_holm'])-largest)<1e-10
    for name,b in [('Overall','A0_C0'),('M1','A6_C0_B10_C4'),('M2','A5_M1_C4'),('M3','A3_N0'),('vsN2','N2')]:
        def get(arm,k):
            return next(r for r in data if r['fold']==str(k) and r['arm']==arm)
        def delta(m,k='pooled'):
            return float(get('A7_Full',k)[m])-float(get(b,k)[m])
        r=dict(dataset=ds,comparison=name,reference=b)
        for m in ['Micro','Macro','mAP','Multi','TruePairs_per_1000','FalsePairs_per_1000']:
            r[m]=round(delta(m),6)
            r[m+'_n_positive']=sum(delta(m,i)>0 for i in range(1,6))
            if m in ['Micro','Macro']:
                test=[t for t in tests if t['metric']==m and t['contrast']=='Full minus '+b]
                if test:assert abs(delta(m)-float(test[0]['delta']))<1e-8
                r[m+'_p_holm']=test[0]['p_holm'] if test else ''
        for m in ['TruePairs','FalsePairs']:
            r[m+'_relative_pct']=round(100*delta(m)/float(get(b,'pooled')[m]),4)
        r['both_positive']=sum(delta('Micro',i)>0 and delta('Macro',i)>0 for i in range(1,6))
        yield r
if __name__=='__main__':
    output=list(calc(here,'MOSEI-U CARAT'))+list(calc(here.parent/'outer_m3ed_tailor_20261225','M3ED TAILOR'))
    with (here/'cross_protocol.csv').open('x') as f:
        w=csv.DictWriter(f,fieldnames=output[0])
        w.writeheader()
        w.writerows(output)
