import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
import pandas as pd
from common import *
plt.rcParams.update({'font.family':next((f for f in ('Microsoft YaHei','Noto Sans CJK SC','SimHei') if f in {x.name for x in fontManager.ttflist}),'DejaVu Sans'),
 'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#a7bdc4',
 'axes.titleweight':'bold','text.color':'#183546','font.size':11})
teal='#007a72'
orange='#df8b33'
red='#b44542'
blue='#356796'
gray='#aab8c0'
def save(fig,k):
    fig.savefig(OUT/'figures'/f'{k}.png',dpi=145,bbox_inches='tight')
    plt.close(fig)
def plot():
    a=pd.read_csv(OUT/'results/summary.csv')
    q=pd.read_csv(OUT/'logs/validation.csv')
    z=a[a.label=='ID'].set_index('method').loc[['Reactive','Risk-Greedy','Resource-Greedy','MPC','MaskablePPO','Clairvoyant']]
    fig,(x,y)=plt.subplots(1,2,figsize=(13,5),sharey=True,layout='constrained')
    h=np.arange(6)
    x.barh(h,z.total,color=[teal,blue,blue,blue,red,gray],height=.57,xerr=[z.total-z.lo,z.hi-z.total],capsize=3)
    x.set(yticks=h,yticklabels=z.index,xlim=(0,z.hi.max()*1.21),xlabel='平均回合总成本 ↓')
    x.invert_yaxis()
    for i,row in enumerate(z.itertuples()):x.text(row.hi+14,i,f'{row.total:.2f}',va='center',fontsize=10)
    x.set_title('正常工况   /   200 条轨迹及 95% 区间',loc='left')
    start=np.zeros(6)
    for k,c,title in [('weighted',blue,'加权失败'),('resource',orange,'资源占用'),('start_cost',red,'服务启动')]:
        y.barh(h,z[k],left=start,color=c,height=.57,label=title)
        start+=z[k].to_numpy()
    y.legend(loc='upper center',bbox_to_anchor=(.5,-.08),ncol=3,frameon=False)
    y.set_title('成本分解   /   末行为未来信息诊断',loc='left')
    save(fig,'cost')
    fig,(x,y)=plt.subplots(2,1,figsize=(10,6.2),sharex=True,layout='constrained')
    steps=q.step/1000
    x.plot(steps,q['mean'],'o-',color=blue,lw=2)
    i=q['mean'].idxmin()
    x.scatter(steps[i],q['mean'][i],s=120,color=teal,zorder=4,label='入选检查点')
    x.set_title('单次训练   /   固定 50 条验证轨迹的原始均值',loc='left')
    x.set_ylabel('回合成本 ↓')
    x.legend(frameon=False)
    y.plot(steps,q.pre/50,'o-',color=red,label='主动启动')
    y.plot(steps,q.released/50,'s--',color=teal,label='主动释放')
    y.set(xlabel='累计环境步数（千）',ylabel='每回合动作次数',xticks=steps)
    y.legend(frameon=False,ncol=2)
    save(fig,'training')
    p=pd.read_csv(OUT/'results/pairs.csv')
    p=p[p.strongest]
    fig,(x,y)=plt.subplots(1,2,figsize=(13,4.7),layout='constrained')
    names=['主测试','噪声','冲击','负载','启动']
    idx=np.arange(5)
    model=a[a.method=='MaskablePPO']
    base=[a[(a.method==v.baseline)&(a.label==v.label)].total.item() for v in p.itertuples()]
    x.bar(idx-.19,base,width=.38,color=teal,label='该组最低成本在线基线')
    x.bar(idx+.19,model.total,width=.38,color=red,label='MaskablePPO')
    x.set(xticks=idx,xticklabels=names,ylabel='平均总成本 ↓',ylim=(0,max(model.total)*1.28))
    x.legend(frameon=False,ncol=2,fontsize=10)
    x.set_title('五组配对测试   /   同一模型，无再训练',loc='left')
    y.axhline(0,color=gray,lw=1)
    y.errorbar(idx,100*p.improvement,yerr=[100*(p.improvement-p.lo),100*(p.hi-p.improvement)],fmt='o',capsize=5,color=red)
    y.set(xticks=idx,xticklabels=names,ylabel='相对改善率（%）')
    y.set_title('与各组最强在线基线比较   /   负值为劣势',loc='left')
    save(fig,'transfer')
if __name__=='__main__':plot()
