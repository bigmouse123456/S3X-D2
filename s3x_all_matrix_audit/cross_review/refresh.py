from common_review import *
from details import stats_per
from sklearn.metrics import average_precision_score
def mapmean(p,y):
 return 100*np.mean([average_precision_score(y,v,average='macro') for v in p.reshape(-1,len(y),y.shape[1])])
pts=[];co=[];cl=[];ds=[];pairs=[];cirows=list(csv.DictReader(open(X/'unified_nine.csv')))
for k,ci in zip(keys,cirows):
 assert k==ci['cell']
 dsname='utt' if k.startswith('m3') else 'mo'
 z=np.load(R/f'{dsname}_test.npz')
 y=z['y'].astype(int);tr=np.load(R/f'{dsname}_train.npz')['y'].astype(int)
 sample=draw(z['g'],k==first)
 if k==first:
  cfg=read(X/'B_bridge_config.json')[first]['standard'];abc=inputs('B','bridge',first,'test')['standard']
 else:cfg=read(O/(k+'.json'))['refit'];abc=dat(k,'test')
 ref=reference(k)
 arms=dict(C0=(ref>.25,ref),core=(abc[0]>.25,abc[0]),**decode(abc,cfg));st={};ms={}
 for arm,(b,p) in arms.items():
  breakdown(k,arm,b,y,tr,cl,co)
  st[arm]=stats_per(b,y,sample)
  t=(b*y).sum(-1);n=b.sum(-1);hits=t*(t-1)/2
  mi,ma=f1(b,y);ap=mapmean(p,y);ms[arm]=dict(Micro=mi,Macro=ma,mAP=ap)
  pts.append(dict(cell=k,arm=arm,**ms[arm],FP=(n-t).sum(-1).mean(),FalsePairs=(n*(n-1)/2-hits).sum(-1).mean(),TruePairs=hits.sum(-1).mean()))
  if arm=='Q0C':
   for name,val in ms[arm].items():assert abs(float(ci[name])-val)<1e-7
 for a in ('C0','Q0B','A'):
  for (which,n,m),stat in delta(st['Q0C'],st[a]).items():
   pairs.append(dict(cell=k,contrast='Q0C-'+a,subset=which,name=n,metric=m,main=st['Q0C'][which,n,m][0],reference=st[a][which,n,m][0],**stat))
 print(k,ms['A']['mAP'],ms['Q0C']['Micro'],flush=True)
emit('stages.csv',pts);emit('classes.csv',cl);emit('conditions.csv',co);emit('details.csv',pairs);emit('unified_nine.csv',cirows)
