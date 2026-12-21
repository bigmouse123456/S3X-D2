from verify import *
import time
def run():
 cfgs={};results=[]
 for i,k in enumerate(keys):
  ds='utt' if i>=6 else 'mo'
  g=np.load(R/f'{ds}_test.npz')['g'];sample=draw(g,k==first)
  tr,v,y=[np.load(R/f'{ds}_{s}.npz')['y'].astype(int) for s in ('train','valid','test')]
  va=dat(k,'valid');te=dat(k,'test')
  d=read(O/(k+'.json'))['refit']
  c,p=decode(te,d)['Q0C']; main=boot(c,None,y,sample)
  def compare(tag,bb):
   control=boot(bb,None,y,sample); res=delta(main,control)
   for m,ci in res.items():results.append(dict(cell=k,contrast=tag,metric=m,main=main[m][0],reference=control[m][0],**ci))
   print(k,tag,'Micro',res['Micro'],'Macro',res['Macro'])
  c0=np.load(A/'U2_test.npz')['p'][:6][None] if k==ak else np.load(U/f'{k}_data.npz')['c0']
  masked=rank(logit(p)-np.array(d['prior'])*d['alpha'],(c0>.25).sum(-1))
  for m,r in delta(boot(masked,None,y,sample),boot(c0>.25,None,y,sample)).items():results.append(dict(cell=k,contrast='fixedK-C0',metric=m,main=r['delta']+read(O/(k+'.json'))['stats']['C0'][m],reference=read(O/(k+'.json'))['stats']['C0'][m],**r))
  if i<5:
   folder=[R/'c1_context',R/'c1_context_lddu',T/'mo',R/'aligned_context/carat',R/'aligned_context/lddu'][i]
   def loc(s):return np.stack([np.load(folder/f'Local{j}_{s}.npz')['p'][:6] for j in seeds])
   dl=fit((*va[:2],loc('valid')),v,tr)
   cfgs[k+'local']=dl
   compare('local',decode((*te[:2],loc('test')),dl)['Q0C'][0])
  tag='m3' if i>=6 else k[9:]
  def off(s):return np.load(O/f'{tag}_off_{s}.npy')
  compare('history_off_frozen',decode((*te[:2],off('test')),d)['Q0C'][0])
  dr=fit((*va[:2],off('valid')),v,tr)
  cfgs[k+'off']=dr
  compare('history_off_refit',decode((*te[:2],off('test')),dr)['Q0C'][0])
  (O/'control_configs.json').write_text(json.dumps(cfgs,indent=2))
  save(results,'context.csv')
if __name__=='__main__':run()
