import os,csv,json,sys
from pathlib import Path
Z=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(Z/'mpl')
import numpy as np,matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,colors as mc
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from matplotlib import font_manager
def read(p):return list(csv.DictReader(open(Z/p)))
def js(p):return json.loads((Z/p).read_text())
def select(t,**kw):return [r for r in t if all(r[k]==v for k,v in kw.items())]
def one(t,**kw):
 r=select(t,**kw);assert len(r)==1,kw
 return r[0]
data=read('by_label_mask.csv');pair=read('by_pair.csv');history=read('context.csv')
keys=[r['cell'] for r in read('swaps.csv')]
labels=['Happy Sad Anger Surprise Disgust Fear'.split(),'Happy Neutral Sad Disgust Anger Fear Surprise'.split()]
cns=dict(zip('Happy Neutral Sad Disgust Anger Fear Surprise'.split(),'高兴 中性 悲伤 厌恶 愤怒 恐惧 惊讶'.split()))
short=dict(zip(cns,'Hap Neu Sad Dis Ang Fea Sur'.split()))
def L(a,b):return a if zh else b
def names(i,s=False):return [cns[t] if zh else short[t] if s else t for t in labels[int(i)]]
bb=['CARAT','LDDU','TAILOR']
lab=[a+'  /  '+b for a in ['U','A','M³ED'] for b in bb]
ms=['TA','TV','AV','T','A','V']
navy='#122944';teal='#007e78';coral='#c8472d';blue='#3462b2';gold='#d98928';grey='#50657b';line='#dce5ed';bg='#f1f5f8'
cmap=mc.LinearSegmentedColormap.from_list('diff',['#ad361b','#ef9b72','#f8fbfd','#80cfc6','#006560'])
def txt(x,y,a,fs=11,col=navy,w='normal',align='left',**kw):fig.text(x,y,a,va='center',ha=align,fontsize=fs,color=col,fontweight=w,**kw)
def rule(y,x1=.042,x2=.958,c=line):fig.add_artist(Line2D([x1,x2],[y,y],transform=fig.transFigure,lw=.95,color=c))
def start(num,tag,title,sub):
 global fig,number
 number=num;fig=plt.figure(figsize=(12,6.85),facecolor='white')
 txt(.043,.949,f'{num:02}   /   '+tag,10,teal,'bold')
 txt(.957,.949,'S3-X   +   Q0C     /     D2',10,grey,'bold','right')
 txt(.042,.882,title,20,navy,'bold')
 txt(.043,.818,sub,10.6,grey)
 rule(.777)
def end(tag,note):
 rule(.1);txt(.043,.055,note,9.5,grey)
 path=dest/(f'{number:02}_'+tag)
 fig.savefig(path.with_suffix('.pdf'));fig.savefig(path.with_suffix('.png'),dpi=220)
 fig.savefig(path.with_suffix('.svg'))
 pdf.savefig(fig);plt.close(fig)
def axis(box):
 a=fig.add_axes(box);a.tick_params(length=0,labelcolor=grey,pad=5);a.set_axisbelow(True)
 for s in a.spines.values():s.set_visible(False)
 return a
def hm(ax,v,yl,xl,lim,fs=10,dig=1):
 nr,nc=v.shape
 norm=mc.TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim)
 ax.imshow(v,aspect='auto',cmap=cmap,norm=norm,interpolation='none')
 ax.set_xticks(range(nc),xl,fontsize=10);ax.set_yticks(range(nr),yl,fontsize=10)
 ax.set_xticks(np.arange(nc+1)-.5,minor=True);ax.set_yticks(np.arange(nr+1)-.5,minor=True)
 ax.tick_params(which='minor',length=0);ax.grid(which='minor',color='white',lw=1.6)
 for (i,j),n in np.ndenumerate(v):
  if np.isnan(n):continue
  s=f'{n:+.{dig}f}' if abs(n)>=.5*10**-dig else f'{0:.{dig}f}'
  ax.text(j,i,s,ha='center',va='center',fontsize=fs,color='white' if abs(n)>=.68*lim else coral if n<=-.5*10**-dig else navy,fontweight='bold' if abs(n)>.55*lim else 'normal')
def forest(ax,values,rows,xlim,colors=teal,fs=9,show=True):
 ax.set_ylim(len(rows)-.5,-.5);ax.set_xlim(*xlim);ax.grid(axis='x',color=line,lw=.7)
 ax.axvline(0,color=grey,lw=1,ls='--')
 ax.set_yticks(range(len(rows)),rows if show else ['']*len(rows),fontsize=fs)
 for j,(v,lo,hi) in enumerate(values):
  co=colors if type(colors)==str else colors[j]
  ax.plot([lo,hi],[j,j],color=co,lw=1.9);ax.plot(v,j,'o',mec=co,mfc=co if lo*hi>0 else 'white',mew=1.6,ms=6)
 ax.tick_params(axis='x',labelsize=9)
def overview():
 start(1,L('缺失条件','MISSING MODALITIES'),L('增益集中在哪些缺失条件？','Which input conditions benefit most?'),L('完整系统减去同底座 C0 的 F1 变化（百分点）  ·  列名表示可用模态  ·  每格平均 3 个种子','F1 change in points, full system minus matched C0. Columns list available modalities. Each cell averages three seeds.'))
 for j,metric in enumerate(['Micro','Macro']):
  val=np.array([[float(select(data,cell=k,mask=m,arm='D2')[0][metric])-float(select(data,cell=k,mask=m,arm='C0')[0][metric]) for m in ms] for k in keys])
  x=.18+.404*j;txt(x,.726,'Δ'+metric+'-F1',12,navy,'bold')
  txt(x+.368,.726,L('正增益 ','Gains  ')+f'{(val>0).sum()} / 54',10,teal,'bold','right')
  ax=axis([x,.178,.368,.505]);hm(ax,val,lab if not j else ['']*9,ms,[7,19][j],9.8,2)
  for h in [2.5,5.5]:ax.axhline(h,color='#93a8b5',lw=1.2)
 end('masks',L('U / A 行分别为 MOSEI 未对齐 / 对齐。T 文本，A 音频，V 视觉。两图色阶独立，红字表示下降。','U / A rows denote unaligned / aligned MOSEI. T text, A audio, V vision. Panels use separate scales. Red indicates a decline.'))
def classmap():
 start(2,L('标签与可用模态','LABELS BY INPUT'),L('同一种情绪在不同模态下的恢复幅度','Emotion recovery depends on the available inputs'),L('逐类 F1 的变化（完整系统 − C0，百分点）  ·  三个底座和三个种子等权平均  ·  三图共用色阶','Class F1 change in points, full system minus C0. Equal weight across three backbones and three seeds. Shared scale.'))
 for j in range(3):
  x=.101+.307*j
  txt(x,.718,['MOSEI  /  U','MOSEI  /  A','M³ED'][j],12,navy,'bold')
  def mat(arm):return np.mean([np.array([float(r['F1']) for r in select(data,cell=k,arm=arm)]).reshape(6,-1).T for k in keys[j*3:j*3+3]],axis=0)
  a=axis([x,.202,.247,.475]);hm(a,mat('D2')-mat('C0'),names(j==2,True),ms,41,8.5)
 end('labels',L('颜色表示实测 F1 差值。M³ED 包含中性类，标签顺序与 MOSEI 不同。各列用可见模态命名。','Cells show observed differences in F1. M³ED includes Neutral and uses a different label order. Columns denote visible inputs.'))
def ctx():
 start(3,L('上下文对照','CONTEXT CONTROLS'),L('最近历史、随机历史与仅当前句的对照','Recent history, random history or no history?'),L('同构上下文头  ·  每句最多两条合法历史  ·  各臂在验证集独立校准  ·  横线为分组配对 95% 区间','Matched heads, up to two eligible past utterances and separate validation fits. Lines show paired 95% group intervals.'))
 ks=keys[5:];rr=lab[5:]
 for j,m in enumerate(['Micro','Macro']):
  x=.336+.316*j;txt(x,.716,'Δ'+m+'-F1',12,navy,'bold')
  vals=[];co=[];yy=[]
  for i,k in enumerate(ks):
   for a,c in zip(['nearest-local','past-local','nearest-past'],[teal,blue,gold]):
    r=one(history,cell=k,metric=m,contrast=a);vals.append([float(r[h]) for h in ['delta','lo','hi']]);co.append(c);yy.append('')
  ax=axis([x,.18,.288,.49])
  forest(ax,vals,yy,(-.55,1.08) if not j else (-.7,1.63),co)
  for h in [2.5,5.5,8.5]:ax.axhline(h,color=line,lw=1)
  if not j:
   for i,s in enumerate(rr):
    txt(.04,.67-(3*i+1.5)*.49/12,s,10,navy,'bold')
    for t,text in enumerate(L(['最近 − 当前','随机 − 当前','最近 − 随机'],['Recent − Local','Random − Local','Recent − Random'])):
     txt(.308,.67-(3*i+t+.5)*.49/12,text,9,co[t],'normal','right')
 end('context',L('实心点表示区间不跨零。仅列出同构对照齐备的四组。M³ED 三个底座共享 11 个测试剧集。','Filled markers exclude zero. Four matched comparisons are available. All M³ED backbones share 11 test dramas.'))
def decodefig():
 start(4,L('保数量解码','FIXED CARDINALITY'),L('保持每句标签数，重排改变了什么？','What changes when the number of labels stays fixed?'),L('D2 先验重排减去 D1 仅校准  ·  2,000 次分组配对重采样  ·  实心点表示 95% 区间不跨零','D2 prior re-ranking minus D1 calibration. Paired group bootstrap, 2,000 draws. Filled markers exclude zero at 95%.'))
 rows=read('decoder_intervals.csv')
 for j,m in enumerate(['Micro','Macro','TruePairs']):
  x=.18+.267*j
  txt(x,.72,['ΔMicro-F1','ΔMacro-F1',L('净恢复真对','ΔTrue pairs')][j],12,navy,'bold')
  v=[]
  for k in keys:
   r=one(rows,cell=k,arm='D1',ref='D2',metric=m)
   v.append([-float(r[t]) for t in ['delta','hi','lo']])
  ax=axis([x,.18,.236,.49]);forest(ax,v,lab,[(-.25,.12),(-.04,1.15),(-3,18.5)][j],[blue]*3+[teal]*3+[gold]*3,10,j==0)
  for h in [2.5,5.5]:ax.axhline(h,color=line,lw=1)
 end('decoder',L('每句 K 相同，故净增真对数等于净减少的假对数。M³ED 的三组 Micro-F1 均下降。','At fixed K, each net true pair gained replaces one false pair. Micro-F1 falls in all three M³ED settings.'))
def comap():
 start(5,L('情绪共现','PAIR RECOVERY'),L('哪些情绪对被找回，哪些被替换？','Which true emotion pairs are gained or lost?'),L('D2 相对 D1 的正确共现对数量变化  ·  按底座、协议、种子和条件等权平均  ·  每对只显示一次','D2 minus D1 in correctly predicted pairs, averaged over backbones, protocols, seeds and conditions. Each pair appears once.'))
 for j,ks in enumerate([keys[:6],keys[6:]]):
  x=.117+j*.466;nl=6+j;a=axis([x,.194,.357,.471])
  def mat(arm):return np.array([[float(r['TP']) for r in select(pair,cell=k,arm=arm)] for k in ks]).mean(0)
  diff=mat('D2')-mat('D1');v=np.full((nl,nl),np.nan);v[np.tril_indices(nl,-1)]=0
  v[np.triu_indices(nl,1)]=diff;v[np.tril_indices(nl,-1)]=np.nan
  labs=names(j,True);hm(a,v[:-1,1:],labs[:-1],labs[1:],6.1 if not j else 1,10.2,2)
  txt(x,.714,['MOSEI','M³ED'][j],12,navy,'bold')
  txt(x+.355,.714,L('净变化  ','Net  ')+f'{diff.sum():+.2f}',11,teal,'bold','right')
 end('pairs',L('青色为净增、橙色为净减，两面板独立色阶。数值是正确共现计数差，不代表注意力或标签间的因果作用。','Teal marks gains and orange marks losses. Panels use separate scales. These are count changes, not attention weights.'))
def casesfig():
 start(6,L('真实样本','PAIRED EXAMPLES'),L('同样的标签替换，一次纠正，一次误判','One label swap, two opposite outcomes'),L('MOSEI 未对齐 CARAT  ·  仅音频与视觉  ·  种子 1  ·  阈值 0.2708  ·  α = 0.17  ·  两例均保持 K = 2','MOSEI unaligned CARAT, audio and vision only. Seed 1, threshold 0.2708, α = 0.17. Both predictions keep K = 2.'))
 for j,d in enumerate(js('cases.json')):
  x=.043+.475*j;cl=[teal,coral][j];w=.437
  txt(x,.714,L(['纠正','误判'][j],['Correction','Regression'][j]),13,cl,'bold')
  txt(x+w,.714,f"Example {j+1}",10,grey,'normal','right')
  for i,h in enumerate(L(['类别','融合概率','修正分数','D1','D2','真值'],['Label','Prob.','Score','D1','D2','Gold'])):
   txt(x+[0,.123,.217,.295,.35,.406][i],.636,h,9.2,grey,'bold','center' if i else 'left')
  rule(.603,x,x+w)
  for i,label in enumerate(names(0)):
   yc=.566-.063*i
   if d['d1'][i]!=d['d2'][i]:
    fig.add_artist(Rectangle((x-.005,yc-.03),w+.009,.060,transform=fig.transFigure,color=bg,zorder=-1))
   txt(x,yc,label,10,navy,'bold' if d['d1'][i]!=d['d2'][i] else 'normal')
   txt(x+.123,yc,f"{d['p'][i]:.3f}",10,navy,'normal','center')
   txt(x+.217,yc,f"{d['score'][i]:+.3f}",10,navy,'normal','center')
   for pos,col in zip([.295,.35,.406],['d1','d2','truth']):
    fill=[grey,cl,navy][['d1','d2','truth'].index(col)]
    fig.add_artist(Line2D([x+pos],[yc],marker='o',ms=8.5,markeredgecolor=fill if d[col][i] else '#c2cfda',markerfacecolor=fill if d[col][i] else 'white',transform=fig.transFigure))
  txt(x,.16,L('高兴 → 愤怒','Happy → Anger')+'     '+L('正确情绪对','correct pairs')+'  '+['0 → 1','1 → 0'][j],11,cl,'bold')
 end('cases',L('实心圆表示选中。各从六个符合条件的案例中按概率差中位数选取。','Filled dots indicate inclusion. One median-gap case from each pool of six.'))
def sweep():
 start(7,L('验证集敏感性','VALIDATION SENSITIVITY'),L('先验修正强度如何影响两种 F1？','How does prior strength affect validation F1?'),L('每个点都保持逐句标签数。两行均为相对 α = 0 的变化。圆点为验证集选定值，虚线为 Micro 下限。','All settings keep per-utterance counts. Differences from α = 0. Dots mark validation selections. Dashed line shows the Micro floor.'))
 curves=read('alpha_valid.csv')
 for j in range(3):
  x=.091+.302*j;txt(x,.72,['MOSEI  /  U','MOSEI  /  A','M³ED'][j],11,navy,'bold')
  for row,met in enumerate(['dMacro','dMicro']):
   ax=axis([x,[.473,.18][row],.257,.205])
   ax.grid(axis='y',color=line);ax.axhline(0,lw=1,c=grey)
   if row:ax.axhline(-.1,color=coral,ls='--',lw=1.)
   ax.set_ylim(*([-.24,3.65] if not row else [-1.8,.18]))
   ax.set_xlim(-.01,.51);ax.set_xticks(np.arange(0,.51,.1));ax.tick_params(labelsize=8.7)
   if not row:ax.set_xticklabels([])
   if j==0:ax.set_ylabel('Δ'+met[1:]+'-F1',fontsize=10)
   for i,k in enumerate(keys[3*j:3*j+3]):
    rr=select(curves,cell=k);xx=[float(r['alpha']) for r in rr];yy=[float(r[met]) for r in rr];a=next(t for t,r in enumerate(rr) if int(r['selected']))
    co=[teal,blue,gold][i]
    ax.plot(xx,yy,color=co,lw=1.7,ls=['-','--','-.'][i])
    ax.plot(xx[a],yy[a],marker='o',ms=7,mfc=co,mec='white',mew=.75)
  for i,b in enumerate(bb):txt(x+j*0+.26-.061*(2-i),.717,b,8.3,[teal,blue,gold][i],'bold','right')
 end('alpha',L('横轴为 α，取值 0 至 0.50，步长 0.01。以验证集 Micro-F1 下降不超过 0.10 点为约束，最大化 Macro-F1。','Horizontal axis is α (0–0.50 in steps of 0.01). Maximize validation Macro-F1 with a Micro-F1 drop of at most 0.10 points.'))
def embed():
 start(8,L('表征空间','FEATURE SPACE'),L('缺失文本的检索与重建表征','Retrieval and reconstruction of missing text'),L('未对齐 CARAT  ·  AV 条件  ·  固定抽取 800 句，三组 1,536 维特征共同降维  ·  线性重建采用种子 1','Unaligned CARAT, audio and vision only. Joint t-SNE on three sets of 800 matched 1,536-dimensional text vectors. Seed 1.'))
 z=np.load(Z/'tsne.npz');q=z['coords'];y=z['y'][:,0]>0
 for j in range(3):
  x=.043+j*.31;txt(x,.716,L(['真实文本特征','CCA 供体均值','线性层输出'][j],['Observed text','CCA donor mean','Linear output'][j]),12,navy,'bold')
  ax=axis([x,.22,.29,.45]);ax.set_xticks([]);ax.set_yticks([]);ax.set_facecolor('#f4f7f9')
  for mask,co in [(~y,blue),(y,coral)]:ax.scatter(*q[j,mask].T,c=co,s=9,alpha=.65,edgecolor='none')
  ax.set_xlim(-57,65);ax.set_ylim(q[:,:,1].min()-3,q[:,:,1].max()+3);ax.set_aspect('equal',adjustable='box')
 txt(.045,.159,L('蓝色   无高兴标签','Blue   Happy absent'),10,blue,'bold');txt(.26,.159,L('橙色   含高兴标签','Orange   Happy present'),10,coral,'bold')
 txt(.957,.159,L('训练集均值中心化  /  PCA 50  /  t-SNE 困惑度 35','Train centering  /  PCA 50  /  perplexity 35'),10,grey,'normal','right')
 end('embedding',L('三个面板共用同一坐标。真实文本只作评估参照，未输入检索和重建。二维投影仅供观察，高维定量结果见下一页。','Shared axes. Observed text is a reference only. This projection is descriptive. See the next page for high-dimensional results.'))
def probe():
 start(9,L('推理干预','INFERENCE INTERVENTIONS'),L('与真实特征的相似度和分类收益分开看','Feature similarity and classification gains'),L('MOSEI 未对齐 CARAT  ·  4,659 条测试语句  ·  三种子  ·  固定下游分类头  ·  视频分组配对 95% 区间','MOSEI unaligned CARAT. 4,659 utterances, three seeds, fixed downstream heads and paired 95% video intervals.'))
 m=read('reconstruction.csv');t=read('fixed_head.csv')
 txt(.119,.706,L('高维余弦相似度','Centered cosine similarity'),12,navy,'bold')
 txt(.606,.706,L('单独分类的 Macro-F1 变化','Change in core Macro-F1'),12,navy,'bold')
 xx=['AV','TV','TA']
 for j in [0,1]:
  vals=[];co=[];labs=[]
  for i,cond in enumerate(xx):
   for h,nm in enumerate([['random','donor','recon'],['linear-random','linear-donor']][j]):
    rr=one(t,mask=cond,arm=nm,metric='Macro') if j else one(m,mask=cond,method=nm)
    vals.append([float(rr[s]) for s in [['mean','low','high'],['estimate','low','high']][j]])
    co.append([[grey,blue,teal],[blue,teal]][j][h])
    labs.append(cond+'   '+(L(['换随机供体','跳过线性层'],['Random','Bypass'])[h] if j else L(['随机','供体','重建'],['Random','Donor','Linear'])[h]))
  ax=axis([[.131,.618][j],.259,[.331,.33][j],.389])
  forest(ax,vals,labs,[(-.05,.402),(-4.5,10.6)][j],co,9)
  for h in ([2.5,5.5] if not j else [1.5,3.5]):ax.axhline(h,color=line)
 txt(.043,.158,L('右图为原始路径减去干预路径。随机对照沿用检索权重，跳过线性层时直接填入 CCA 供体。','Right panel shows original minus intervention. Random keeps donor weights. Bypass inserts the CCA donor directly.'),10)
 end('probe',L('仅测试时替换输入，分类阈值 0.25，未接 kNN 投票、上下文和 D2。不代表重新训练后移除线性层的效果。','Test-time interventions only, threshold 0.25, no kNN votes, context or D2. No model was retrained for this comparison.'))
def histmap():
 start(10,L('关闭历史输入','HISTORY INTERVENTION'),L('只切换历史输入，哪些条件受益？','Where does the history input help?'),L('D2 预测开启历史减去关闭历史的 F1 变化（百分点）  ·  两臂共享权重、融合配置与解码参数','Change in F1 points with history enabled versus disabled. Model weights, fusion settings and D2 parameters are held fixed.'))
 his=read('history_masks.csv')
 for j,metric in enumerate(['Micro','Macro']):
  val=np.array([[float(one(his,cell=k,mask=m)[metric]) for m in ms] for k in keys])
  x=.18+.404*j;txt(x,.726,'Δ'+metric+'-F1',12,navy,'bold')
  txt(x+.368,.726,L('正增益 ','Gains  ')+f'{(val>0).sum()} / 54',10,teal,'bold','right')
  ax=axis([x,.178,.368,.505]);hm(ax,val,lab if not j else ['']*9,ms,[1.1,5.1][j],9.8,2)
  for h in [2.5,5.5]:ax.axhline(h,color='#93a8b5',lw=1.2)
 end('history_masks',L('这是同一模型的推理干预。第 3 页另列重新训练的同构对照。两图独立色阶，红字表示下降。','Inference intervention on the same model. See page 3 for retrained controls. Red marks declines. Separate color scales.'))

for lang in ['zh','en']:
 zh=lang=='zh';dest=Z/lang;dest.mkdir(exist_ok=True)
 plt.rcParams.update({'font.family':'Noto Sans CJK JP' if zh else 'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'path','font.size':10,'text.color':navy,'axes.labelcolor':navy,'axes.unicode_minus':True})
 with PdfPages(Z/('D2_'+lang+'.pdf')) as pdf:
  for func in [overview,classmap,ctx,decodefig,comap,casesfig,sweep,embed,probe,histmap]:
   print(lang,func.__name__,flush=True);func()
