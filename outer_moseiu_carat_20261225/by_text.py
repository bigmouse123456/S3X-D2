from compare_outer import *
import statistics
r=rows(here,'per_condition.csv')
arr=[]
for k,ref in [('M1','A6'),('M2','A5'),('M3','A3')]:
 for text in [False,True]:
    z={(x['arm'].split('_')[0],x['condition']):x for x in r if ('T' in x['condition'])==text}
    conditions=sorted(set(y for x,y in z))
    assert len(conditions)==3
    entry=dict(module=k,conditions=' '.join(conditions))
    for m in ('Micro','Macro','mAP','Multi','TruePairs','FalsePairs'):
        entry[m]=statistics.mean(float(z['A7',c][m])-float(z[ref,c][m]) for c in conditions)
    arr.append(entry)
with (here/'by_text.csv').open('x') as f:
 w=csv.DictWriter(f,fieldnames=arr[0])
 w.writeheader()
 w.writerows(arr)
