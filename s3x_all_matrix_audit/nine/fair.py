from verify import *
import inspect
# use the same fit procedure with kNN disabled, bypass its grid entirely
src=inspect.getsource(fit)
exec(src[:src.index(' lam=[]')]+' lam=[[0.,0.] for _ in a]\n'+src[src.index(' base=fuse'):])
rows=[];configs={}
for i,k in enumerate(keys):
 ds='utt' if i>=6 else 'mo'
 tr,v,y=[np.load(R/f'{ds}_{s}.npz')['y'].astype(int) for s in ('train','valid','test')]
 g=np.load(R/f'{ds}_test.npz')['g'];group=draw(g,k==first)
 def data(s):
  if k.endswith('tailor'):p=np.load((A if k==ak else T/ds)/f'U2_{s}.npz')['p'][:6][None]
  elif i<6:
   split,bb=k[9:].split('_')
   z=np.load(M/split/'probs'/('carat_c0_u2.npz' if bb=='carat' else 'lddu_u2_rm.npz'))
   p=np.stack([z[s+'_'+c] for c in conds])[None]
   assert np.array_equal(z[s+'_labels'],v if s=='valid' else y)
  else:p=np.load(O/(k+'_c0_valid.npy')) if s=='valid' else np.load(U/(k+'_data.npz'))['c0']
  if s=='test' and k!=ak:assert np.allclose(p,np.load(U/(k+'_data.npz'))['c0'],rtol=0,atol=1e-6)
  return (np.repeat(p,3,axis=0),np.zeros_like(p).repeat(3,axis=0),dat(k,s)[2])
 va=data('valid')
 configs[k]={tag:fit(va,v,tr,on) for tag,on in [('C0+M4',False),('C0+M3+M4',True)]}
 (O/'fair_configs.json').write_text(json.dumps(configs,indent=2))
 te=data('test')
 main=boot(decode(dat(k,'test'),read(O/(k+'.json'))['refit'])['Q0C'][0],None,y,group)
 for tag,d in configs[k].items():
  comp=boot(decode(te,d)['Q0C'][0],None,y,group)
  out=delta(main,comp)
  print(k,tag,out['Micro'],out['Macro'])
  for m,ci in out.items():rows.append(dict(cell=k,contrast=tag,metric=m,main=main[m][0],reference=comp[m][0],**ci))
 save(rows,'fair.csv')
