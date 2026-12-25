"""Generate markdown tables on stdout from saved scores."""
from compare_outer import *
def table(header,data):
    def row(x):return '| '+' | '.join(map(str,x))+' |'
    print(row(header))
    print(row(['---']+['---:']*(len(header)-1)))
    for r in data:print(row(r))
    print()
a=rows(here,'scores.csv')
b=rows(here,'paired_primary.csv')
c=rows(here,'cross_protocol.csv')
met=['Micro','Macro','mAP','Multi']
arms={'A0_C0':'A0 CARAT U2','A1_M1':'A1 M1','A2_C0_B10':'A2 CARAT + B10','A3_N0':'A3 无 M3','A4_C0_C4':'A4 CARAT + M3','A5_M1_C4':'A5 无 B10','A6_C0_B10_C4':'A6 无 M1','A7_Full':'A7 完整模型','N2':'N2 保基数重排'}
def line(r):return [arms[r['arm']]]+[format(float(r[m]),'.3f') for m in met]+[format(float(r[m+'_per_1000']),'.2f') for m in ('TruePairs','FalsePairs')]
table(['方案']+met+['真对/千条','假对/千条'],[line(r) for r in a if r['fold']=='pooled'])
print('## 六项主要检验\n')
def test(r):
    return ['A7 − '+arms[r['contrast'].split()[-1]],r['metric'],'%+.3f'%float(r['delta']),'[%+.3f, %+.3f]'%(float(r['lo']),float(r['hi'])),'%.5f'%float(r['p_raw']),'%.5f'%float(r['p_holm'])]
table(['比较','指标','差值','逐项 95% 区间','原始 p','Holm p'],map(test,b))
print('## 两组分组验证对照\n')
print('各行均为完整模型减去对应对照。M1、M2、M3 为逐一移除的贡献，依次对应 A7−A6、A7−A5 和 A7−A3。情绪对两列为相对变化，双升按每折两个 F1 点估计同时为正计数。\n')
def line2(r):
    return [r['dataset'],dict(Overall='相对底座',vsN2='相对 N2').get(r['comparison'],r['comparison'])]+[format(float(r[m]),'+.3f') for m in met]+[format(float(r[m+'_relative_pct']),'+.2f')+'%' for m in ('TruePairs','FalsePairs')]+[r['both_positive']+'/5']
table(['数据与底座','比较']+met+['真对','假对','双升'],map(line2,c))
print('## MOSEI-U 每折差值\n')
ds=rows(here,'deltas.csv')
def fold(k):
    return [k]+['%+.3f / %+.3f'%(float(r['Micro']),float(r['Macro'])) for ref in ('A0','A6','A5','A3','N2') for r in ds if r['fold']==str(k) and r['contrast'].split()[-1].split('_')[0]==ref]
table(['折号','相对底座 Mi / Ma','M1 Mi / Ma','M2 Mi / Ma','M3 Mi / Ma','相对 N2 Mi / Ma'],[fold(i) for i in range(1,6)])
