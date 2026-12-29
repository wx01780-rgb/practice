import numpy as np
import pandas as pd
from . import C,OUT,read,table,dump
from .evaluate import METHODS

def distributions(column):
    return np.array([float(v) for s in column.dropna() for v in str(s).split()])

def stats():
    rows=[]
    pairs=[]
    details=[]
    for label in read('manifests/lock.json')['test']:
        df=pd.read_csv(OUT/f'results/paired_{label}.csv')
        assert df.groupby('index')['hash'].nunique().max()==1
        loss=df.pivot(index='index',columns='method',values='loss')
        assert loss.shape==(C['roots'][label][1],8) and loss.notna().all().all()
        idx=np.random.default_rng(C['bootstrap_seed']).integers(len(loss),size=(C['bootstrap'],len(loss)))
        def ci(x):return np.percentile(x[idx].mean(1),[2.5,97.5])
        strongest=loss[METHODS[:-1]].mean().idxmin()
        for method in METHODS+['RP11']:
            group=df[df.method==method]
            low,high=ci(loss[method].to_numpy())
            m=group.mean(numeric_only=True)
            delays=distributions(group.delays)
            release=distributions(group.false_delays)
            def ratio(a,b):return a/b if b else None
            rows.append(dict(label=label,method=method,n=len(group),loss=m.loss,lo=low,hi=high,
                **{k:m[k] for k in 'weighted ordinary_loss starts success high ordinary slot_seconds downtime unrecovered truncated_outages proactive completed hits right_censored unfinished cold switch invalid hold released false_exposures'.split()},
                recovery_mean=np.mean(delays),recovery_p95=np.percentile(delays,95),
                release_mean=release.mean() if len(release) else None,
                hit_rate=ratio(group.hits.sum(),group.completed.sum()),median_us=group.decision_us.median(),
                mean_episode_p95_us=group.decision_p95_us.mean()))
            if method=='RP11':continue
            delta=(loss[method]-loss.RP11).to_numpy()
            low,high=ci(delta)
            pairs.append(dict(label=label,baseline=method,strongest=method==strongest,n=len(loss),gain=delta.mean(),
                              lo=low,hi=high,relative=ratio(delta.mean(),m.loss),wins=sum(delta>0),ties=sum(delta==0),losses=sum(delta<0)))
        for i,x in loss.iterrows():
            details.append(dict(label=label,index=i,baseline=strongest,baseline_loss=x[strongest],rl=x.RP11,regret=x.RP11-x[strongest]))
        if label=='ID':
            ids=sorted(range(len(loss)),key=lambda k:(loss.RP11[k]-loss[strongest][k],k))
            dump('manifests/replay.json',dict(strongest=strongest,first=0,median=ids[(len(ids)-1)//2],worst=ids[-1]))
    table('results/summary.csv',rows)
    table('results/pairs.csv',pairs)
    table('results/differences.csv',details)
if __name__=='__main__':stats()
