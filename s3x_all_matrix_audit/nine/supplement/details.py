from metrics import *
import ast
def labelcheck():
 csvs=list(csv.DictReader(open(R.parent/'LDDU/dataset/dataset1/label.csv')))
 for s in ('train','valid','test'):
  rows=[a for a in csvs if a['mode']==s]
  y=np.load(R/f'mo_{s}.npz')['y']
  tgt=np.array([[k in ast.literal_eval(a['tgt']) for k in range(4,10)] for a in rows])
  assert np.array_equal(y,tgt)
  r=np.array([[float(a[c]) for c in 'happy sad anger surprise disgust fear'.split()] for a in rows])
  print(s,'tgt equal',len(y),'intensity >0 diff',np.sum(y!=(r>0)))
def stats_per(mask,y,sample):
 idx,w=sample
 def grouped(v):
  q=np.zeros((w.shape[1],)+v.shape[1:]);np.add.at(q,idx,v)
  return (w@q.reshape(len(q),-1)).reshape((len(w),)+v.shape[1:])
 b=mask.transpose(2,0,1,3);tp=grouped(b*y[:,None,None,:]);den=grouped(b)+grouped(y)[:,None,None,:]
 cls=200*tp/den.clip(1)
 mi=200*tp.sum(-1)/den.sum(-1).clip(1)
 labels=('Happy Sad Anger Surprise Disgust Fear' if y.shape[1]==6 else 'Happy Neutral Sad Disgust Anger Fear Surprise').split()
 out={('label',lab,'F1'):cls[...,i].mean((1,2)) for i,lab in enumerate(labels)}
 for j,cond in enumerate(conds):
  out['condition',cond,'Micro']=mi[:,:,j].mean(1)
  out['condition',cond,'Macro']=cls[:,:,j].mean((1,2))
 for lab,j in [('NoText',[2,4,5]),('WithText',[0,1,3])]:
  out['subset',lab,'Micro']=mi[:,:,j].mean((1,2))
  out['subset',lab,'Macro']=cls[:,:,j].mean((1,2,3))
 return out
def run(tag=None,kind=None):
 rr=[]
 for k in (datasets(tag,kind) if tag else keys):
  ds='utt' if k.startswith('m3ed') else 'mo';z=np.load(R/f'{ds}_test.npz')
  y=z['y'].astype(int);sample=draw(z['g'],k==first)
  if tag:
   cfg=read(X/f'{tag}_{kind}_config.json')[k]
   arms={a:decode(data,cfg[a])['Q0C'][0] for a,data in inputs(tag,kind,k,'test').items()}
   pairs=comparisons[kind]
  else:
   d=decode(dat(k,'test'),read(O/(k+'.json'))['refit'])
   arms={'C0':reference(k)>.25,**{a:t[0] for a,t in d.items()}}
   pairs=[('Q0C','C0'),('Q0C','Q0B'),('Q0C','A')]
  stats={a:stats_per(m,y,sample) for a,m in arms.items()}
  for i,j in pairs:
   for (which,name,m),ci in delta(stats[i],stats[j]).items():
    rr.append(dict(cell=k,contrast=i+'-'+j,subset=which,name=name,metric=m,main=stats[i][which,name,m][0],reference=stats[j][which,name,m][0],**ci))
 write((f'{tag}_{kind}' if tag else 'nine')+'_details.csv',rr)
if __name__=='__main__':
 if len(sys.argv)==1:labelcheck()
 run(*sys.argv[1:])
