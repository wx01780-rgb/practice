"""Descriptive diagnostics from locked logs. No additional policy runs."""
from common import *
from world import world
from figures import plt,save,red,teal,orange,blue

def behavior():
    e=np.load(OUT/'logs/ID.npz')['events']
    L=spec(8300)[1]
    rows=[]
    for index,acts in enumerate(e[:,5,:,0].astype(int)):
        z=world(8300,index)
        pre=np.flatnonzero((acts>0)&(acts<=64))
        counts=dict(pre=len(pre),S15_B2=0,normal_posterior=0,not_complete=0,immediate_release=0,same_rebuild=0)
        for t in pre:
            i,k=divmod(acts[t]-1,4)
            counts['S15_B2']+=int((i,k)==(15,1))
            counts['normal_posterior']+=int(z.beliefs[t,0]>.99)
            end=t+L[i%4,k]
            if end>=300:counts['not_complete']+=1
            elif acts[end]==65+i:
                counts['immediate_release']+=1
                counts['same_rebuild']+=int(end<299 and acts[end+1]==acts[t])
        rows.append(dict(index=index,no_fault=not z.down.any(),cost=e[index,5,:,7:].sum(),**counts))
    table('results/behavior.csv',rows)
    print({k:sum(r[k] for r in rows) for k in counts})
    print('No outage',sum(r['no_fault'] for r in rows))
    t=np.arange(90)
    a=e[0,5,:90,0].astype(int)
    fig,(x,y)=plt.subplots(2,1,figsize=(11,5.5),layout='constrained',sharex=True,height_ratios=[1,2])
    x.set_title('主测试索引 0   /   前 90 秒的真实仿真记录',loc='left')
    x.scatter(t[a==62],np.ones((a==62).sum()),marker='^',color=blue,s=65)
    x.scatter(t[a==80],np.zeros((a==80).sum()),marker='v',color=red,s=65)
    x.set(ylim=(-.35,1.4),yticks=[0,1],yticklabels=['释放 S15','启动 S15 → B2'])
    for k,c,l in [(0,teal,'被动恢复'),(5,red,'MaskablePPO')]:
        y.step(t,e[0,k,:90,7:].sum(1).cumsum(),where='post',label=l,color=c,lw=2.5)
    y.set(xlabel='决策秒',ylabel='累计成本',xticks=range(0,91,10),xlim=(-1,90))
    y.legend(frameon=False)
    save(fig,'behavior')
if __name__=='__main__':behavior()
