from pathlib import Path
import numpy as np,sys,csv,json
Z=Path(__file__).resolve().parent;R=Z.parent;S=R/'decoder_slim_nine'
sys.path.insert(0,str(S));import experiment as e
cf=e.read(S/'config.json');rows=[]
for i,k in enumerate(e.keys):
 tag=k[9:] if i<6 else 'm3'
 cfg=cf[k];x,p,y,g=e.data(k,'test',cfg)
 off=np.load(R/'s3x_all_matrix_audit/nine'/f'{tag}_off_test.npy')
 w=np.array(cfg['w'],'f')[:,None,None,None]
 assert off.shape==p.shape
 q=(1-w)*x+w*off
 b,d=[e.decode(v,cfg)['D2'] for v in (q,p)]
 group=e.st.draw(g,i==0)
 m0=e.st.boot(b,None,y,group);m1=e.st.boot(d,None,y,group)
 diff=e.st.delta(m1,m0)
 for j,c in enumerate(e.st.conds):
  u,v=[np.array(e.st.f1(r[:,j:j+1],y)) for r in (b,d)]
  rows.append(dict(cell=k,mask=c,Micro=(v-u)[0],Macro=(v-u)[1],change=100*(b[:,j]!=d[:,j]).any(-1).mean(),**{m+'_'+t:diff[m][t] for m in ['Micro','Macro'] for t in ['delta','lo','hi']}))
 print(k,[(m,round(diff[m]['delta'],3),diff[m]['sig']) for m in ['Micro','Macro']])
for metric in ['Micro','Macro']:print(metric,min(r[metric] for r in rows),max(r[metric] for r in rows),sum(r[metric]>0 for r in rows))
with open(Z/'history_masks.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
