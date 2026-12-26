from verify import *
def inputs(k,sp,borrow=False):
 a=np.load(O/'aligned_core.npz' if k==ak else U/(k+'_tav.npz'))
 if borrow:h=np.load(U/('ctx_'+k[9:].split('_')[0]+'_carat_tav.npz'))
 else:h=np.load(O/'aligned_head.npz' if k==ak else U/('ctx_'+('mo' if k.endswith('tailor') else k[9:])+'_tav.npz'))
 return tuple(np.stack([v[sp+(str(i) if name=='' else name)] for i in seeds])[:,None] for v,name in [(a,''),(a,'knn'),(h,'')])
def go():
 yv=np.load(R/'mo_valid.npz')['y'].astype(int);yt=np.load(R/'mo_train.npz')['y'].astype(int)
 cfg={k:fit(inputs(k,'valid'),yv,yt) for k in keys[:6]}
 file=O/'own_tav_config.json'
 if file.exists():assert read(file)==cfg
 else:file.write_text(json.dumps(cfg,indent=2))
 print('validation config sha',sha(file))
 y=np.load(R/'mo_test.npz')['y'].astype(int);grp=draw(np.load(R/'mo_test.npz')['g'])
 out=[]
 for k in keys[:6]:
  d=decode(inputs(k,'test'),cfg[k]);ds,bb=k[9:].split('_')
  if bb=='tailor':
   p=(np.load(A/'U2_test.npz')['p'][6] if k==ak else np.load(U/'utailor.npz')['test'])[None,None];d['C0']=(p>.25,p)
   d['CARAT_head']=decode(inputs(k,'test',True),fit(inputs(k,'valid',True),yv,yt))['Q0C']
  else:
   for nm,tag in [('C0','carat_c0_u2' if bb=='carat' else 'lddu_u2_rm'),('Orig',bb+'_orig')]:
    z=np.load(M/ds/'probs'/(tag+'.npz'));assert np.array_equal(z['test_labels'],y)
    p=z['test_TAV'][None,None];d[nm]=(p>.25,p)
  vals={name:boot(b,p,y,grp) for name,(b,p) in d.items()}
  for name,t in vals.items():
   out.append({'cell':k,'arm':name,**{m:arr[0] for m,arr in t.items() if m!='NT_Co'},**{m+'_'+s:v for m,st in delta(vals['Q0C'],t).items() if m in ('Micro','Macro','CoRec') for s,v in st.items()}})
  print(k,[(name,round(t['Micro'][0],3)) for name,t in vals.items()])
 save(out,'own_tav.csv')
if __name__=='__main__':go()
