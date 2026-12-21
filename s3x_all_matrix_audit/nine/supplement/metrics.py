from experiment import *
comparisons={'donor':[('cca','mean'),('cca','random'),('random','mean'),('full','cca'),('full','baseline'),('mean','baseline'),('random','baseline')],'history':[('nearest','local'),('past','local'),('nearest','past')],'bridge':[('standard','historical')]}
def write(p,rs):
 with open(X/p,'w') as f:
  wr=csv.DictWriter(f,fieldnames=rs[0].keys());wr.writeheader();wr.writerows(rs)
def breakdown(cell,arm,mask,y,tr,classes,conditions):
 names=('Happy Sad Anger Surprise Disgust Fear' if y.shape[1]==6 else 'Happy Neutral Sad Disgust Anger Fear Surprise').split()
 tp=(mask*y).sum(2);n=mask.sum(2);g=y.sum(0)
 for j,lab in enumerate(names):
  classes.append(dict(cell=cell,arm=arm,label=lab,train_support=tr[:,j].sum(),test_support=g[j],predicted=n[:,:,j].mean(),tp=tp[:,:,j].mean(),precision=100*(tp/n.clip(1))[:,:,j].mean(),recall=100*(tp/g.clip(1))[:,:,j].mean(),F1=(200*tp/(n+g).clip(1))[:,:,j].mean()))
 for i,cond in enumerate(conds):
  b=mask[:,i];t=(b*y).sum(-1);k=b.sum(-1)
  mi,ma=f1(b,y)
  conditions.append(dict(cell=cell,arm=arm,condition=cond,Micro=mi,Macro=ma,FP=(k-t).sum(1).mean(),FalsePairs=((k*(k-1)-t*(t-1))/2).sum(1).mean(),meanK=k.mean()))
def reference(k):
 return np.load(A/'U2_test.npz')['p'][:6][None] if k==ak else np.load(U/f'{k}_data.npz')['c0']
def main(tag,kind):
 verify_lock(tag,kind)
 lockfile=X/f'{tag}_{kind}_LOCK.json'
 config=read(X/f'{tag}_{kind}_config.json')
 ds=prefix(tag)
 z=np.load(R/f'{ds}_test.npz');tr=np.load(R/f'{ds}_train.npz')['y'].astype(int);y=z['y'].astype(int)
 points=[];pairs=[];classes=[];conditions=[];seedrows=[]
 for k in datasets(tag,kind):
  group=draw(z['g'],k==first);armsdata=inputs(tag,kind,k,'test')
  bbase=reference(k)>.25
  vals={}
  for arm,(a,b,h) in armsdata.items():
   d=config[k][arm]
   decoded=decode((a,b,h),d);mask,prob=decoded['Q0C']
   fixed=rank(logit(prob)-d['alpha']*np.array(d['prior']),bbase.sum(-1))
   assert np.all(fixed.sum(-1)==bbase.sum(-1))
   breakdown(k,arm,mask,y,tr,classes,conditions)
   for i in range(3):
    mic,mac=f1(mask[i],y)
    seedrows.append(dict(cell=k,arm=arm,seed=i+1,Micro=mic,Macro=mac))
   for stage,bi,pr in [('Q0C',mask,prob),('Q0B',decoded['Q0B'][0],None),('FixedK',fixed,None)]+([] if kind=='history' else [('core',a>.25,None)]):
    val=boot(bi,pr,y,group);vals[(arm,stage)]=val
    points.append(dict(cell=k,arm=arm,stage=stage,meanK=bi.sum(-1).mean(),**{m:v[0] for m,v in val.items()}))
    if stage=='Q0C':
     print(k,arm,f1(bi,y),flush=True)
     if arm in ('nearest','full','historical'):
      for m,v in val.items():assert abs(v[0]-read(O/(k+'.json'))['stats']['Q0C'][m])<1.e-7
  vals['C0','Q0C']=boot(bbase,None,y,group)
  for i,j in comparisons[kind]+[(a,'C0') for a in armsdata]:
   for stage in ('Q0C','Q0B','FixedK','core'):
    if (j,stage) not in vals:continue
    for m,ci in delta(vals[i,stage],vals[j,stage]).items():
     pairs.append(dict(cell=k,contrast=i+'-'+j,stage=stage,metric=m,**ci))
 for label,rr in zip(('points','paired','classes','conditions','seeds'),(points,pairs,classes,conditions,seedrows)):
  write(f'{tag}_{kind}_{label}.csv',rr)
 data=[p for arm in arms[kind][:1 if kind=='bridge' else 2] for p in (X/f'{tag}_{arm}').glob('*_test.npz')]
 assert len(data)==(3 if kind=='bridge' else 6)
 assert all(p.stat().st_mtime_ns>lockfile.stat().st_mtime_ns for p in data)
 print('test files after lock',len(data),flush=True)
def original():
 cl=[];co=[]
 for i,k in enumerate(keys):
  ds='utt' if i>=6 else 'mo'
  tr,y=[np.load(R/f'{ds}_{s}.npz')['y'].astype(int) for s in ('train','test')]
  d=decode(dat(k,'test'),read(O/(k+'.json'))['refit'])
  for arm,bi in [('C0',reference(k)>.25)]+[(a,b[0]) for a,b in d.items()]:
   breakdown(k,arm,bi,y,tr,cl,co)
 write('nine_classes.csv',cl);write('nine_conditions.csv',co)
if __name__=='__main__':
 if sys.argv[1]=='original':original()
 else:main(*sys.argv[1:3])
