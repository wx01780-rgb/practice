import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from . import OUT,read
from .scenarios import scenario

plt.rcParams.update({'font.family':next((x for x in ['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if x in {f.name for f in fontManager.ttflist}),'DejaVu Sans'),
                     'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#bdc9ce',
                     'axes.titleweight':'bold','text.color':'#133745','axes.labelcolor':'#133745','axes.unicode_minus':False})
teal='#087e77'
red='#b64635'
blue='#325e96'
ochre='#d19434'
modes=['空','启动中','热备','切换中','已接管']
colors=['#edf2f6',ochre,'#56b6b3',red,blue]
def finish(fig,name):
    fig.savefig(OUT/'figures'/f'{name}.png',bbox_inches='tight',dpi=155)
    plt.close(fig)

def training():
    q=pd.read_csv(OUT/'logs/quick.csv')
    val=pd.read_csv(OUT/'results/audit.csv')
    fig,(ax,b)=plt.subplots(2,1,figsize=(11,7),height_ratios=[2,1],sharex=True,layout='constrained')
    x=q.steps/1000
    ax.set_title('固定 10 条验证轨迹   /   原始检查点均值与场景范围',loc='left')
    ax.fill_between(x,q.minimum,q.maximum,color=teal,alpha=.10,label='10 条场景范围')
    ax.plot(x,q.mean_loss,'o-',color=teal,lw=2.5,label='RecurrentPPO · seed 11')
    for k,c in zip(['Reactive','Threshold','History-Greedy','Predictive-Rollout'],['#65717a',ochre,blue,red]):
        ax.axhline(val[(val['index']<10)&(val.method==k)].loss.mean(),color=c,linestyle='--',label=k)
    ax.set_ylabel('每回合总损失 ↓')
    ax.legend(bbox_to_anchor=(1.01,1),loc='upper left',frameon=False)
    b.plot(x,q.invalid/30,'o-',color=red,label='无效动作')
    b.plot(x,q.hold/30,'o-',color=blue,label='主动保持')
    b.plot(x,q.proactive/30,'o-',color=teal,label='有效预部署')
    b.set(xticks=x,ylim=(-2,103),xlabel='累计环境交互步数（千）',ylabel='决策占比（%）')
    b.legend(bbox_to_anchor=(1.01,1),loc='upper left',frameon=False)
    finish(fig,'training')

def compare():
    data=pd.read_csv(OUT/'results/summary.csv')
    a=data[data.label=='ID'].copy().reset_index(drop=True)
    a['method']=a.method.replace({'RP11':'RecurrentPPO','Clairvoyant':'Clairvoyant  *'})
    y=np.arange(len(a))
    fig,(ax,b)=plt.subplots(1,2,figsize=(13,5.8),sharey=True,layout='constrained')
    ax.set_title('主测试 200 条轨迹    /    均值与 95% 区间',loc='left')
    ax.barh(y,a.loss,color=[teal if k=='RecurrentPPO' else '#a6acb6' if '*' in k else blue for k in a.method],height=.58,
            xerr=[a.loss-a.lo,a.hi-a.loss],capsize=3)
    for i,row in a.iterrows():ax.text(row.hi+35,i,f'{row.loss:.1f}',va='center',fontsize=10)
    ax.set(yticks=y,yticklabels=a.method,xlim=(0,a.hi.max()*1.22),xlabel='总损失 ↓     * 可见未来，仅作诊断')
    ax.invert_yaxis()
    left=np.zeros(len(a))
    b.set_title('同一批轨迹的损失构成',loc='left')
    for col,label,c in [('weighted','加权失败',blue),('ordinary_loss','占槽成本',ochre),('starts','启动成本',red)]:
        b.barh(y,a[col],left=left,label=label,color=c,height=.58)
        left+=a[col].values
    b.legend(loc='upper center',bbox_to_anchor=(.5,-.08),ncol=3,frameon=False)
    finish(fig,'comparison')
    p=pd.read_csv(OUT/'results/pairs.csv')
    fig,ax=plt.subplots(figsize=(10,4.8),layout='constrained')
    for i,(k,c) in enumerate(zip(['Reactive','History-Greedy','Predictive-Rollout'],[teal,blue,red])):
        a=p[p.baseline==k]
        ax.errorbar(np.arange(5)+.17*(i-1),a.gain,yerr=[a.gain-a.lo,a.hi-a.gain],fmt='o',color=c,capsize=4,label=k)
    ax.axhline(0,c='#99a7af',lw=1)
    ax.set(xticks=range(5),xticklabels=['主测试','高噪声','多虚警','高频重叠','全突发'],ylabel='基线损失 − RecurrentPPO 损失')
    ax.set_title('轨迹配对差   /   正值表示 RecurrentPPO 更好',loc='left')
    ax.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.10))
    finish(fig,'shift')

def timeline():
    meta=read('manifests/replay.json')
    tr=scenario(3000,0)
    fig,axes=plt.subplots(7,1,figsize=(15,11),height_ratios=[1,1,1,1,1.5,1.5,1.5],sharex=True,layout='constrained')
    axes[0].set_title('主测试首条轨迹    /    阴影为真实失效，竖线为维修，上方标记来自 '+meta['strongest'],loc='left')
    a=np.load(OUT/'raw'/'3000'/meta['strongest']/'0.npz')['steps'].astype(int)
    for j,ax in enumerate(axes[:4]):
        for node,k,_,due,end in tr.events:
            if j==node and k!=1 and due<300:
                ax.axvspan(due,min(end,300),color=red,alpha=.13)
                if end<300:ax.axvline(end,color=teal,lw=.8)
        for h,c,n in zip(range(3),[blue,ochre,teal],['温度','错误率','响应时延']):
            ax.plot(tr.z[:,j,h],lw=1,color=c,label=n)
        marks=[(np.isin(a[:,9],[2*j+1,2*j+2]),'预部署','^',blue),
               (np.isin(a[:,10],[2*j,2*j+1]),'冷启动','v',red),
               ((a[:,2*j:2*j+2]==3).any(1),'热切换','D',teal)]
        done=np.zeros(300,bool)
        done[4:]=marks[0][0][:-4]
        marks.append((done,'预部署完成','s',ochre))
        for h,(m,n,marker,c) in enumerate(marks):
            ax.scatter(np.flatnonzero(m),np.full(m.sum(),1.08+.12*h),marker=marker,color=c,s=18,label=n)
        ax.set(ylabel=f'节点 {j}',ylim=(0,1.58),xlim=(0,300),yticks=[0,1])
    axes[0].legend(ncol=7,loc='lower center',bbox_to_anchor=(.5,1.32),frameon=False)
    for ax,k in zip(axes[4:],['Reactive','RP11',meta['strongest']]):
        s=np.load(OUT/'raw'/'3000'/k/'0.npz')['steps'][:,:8].astype(int)
        ax.imshow(s.T,aspect='auto',extent=(0,300,7.5,-.5),interpolation='none',vmin=0,vmax=4,cmap=ListedColormap(colors))
        x,y=np.where((s==0)&tr.down.repeat(2,1))
        ax.scatter(x+.5,y,s=3,color=red)
        ax.set(yticks=range(8),ylabel=k.replace('RP11','RecurrentPPO')+'\n服务 ID')
        ax.tick_params(axis='y',labelsize=8)
    axes[-1].set(xticks=np.arange(0,301,20),xlabel='回合时间（秒）   ·   红点表示失效后等待冷启动')
    axes[-1].legend(handles=[Patch(color=c,label=n) for c,n in zip(colors,modes)],loc='upper center',bbox_to_anchor=(.5,-.34),ncol=5,frameon=False)
    finish(fig,'timeline')
if __name__=='__main__':
    training()
    compare()
    timeline()
