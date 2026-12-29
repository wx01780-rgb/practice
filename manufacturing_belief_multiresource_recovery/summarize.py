from common import *
import pandas as pd
from evaluation import NAMES,MODEL
from world import world

def statistics():
    models=read('manifest/models.json')
    for m in models:assert sha(m['file'])==m['sha256']
    seal=read('manifest/lock.json')
    assert all(sha(p)==h for p,h in seal['hashes'].items())
    summary=[]
    paired=[]
    checks=[]
    failure=[]
    with (OUT/'manifest/test.csv').open() as f:manifest=list(csv.DictReader(f))
    assert len(manifest)==600 and len(set(r['hash'] for r in manifest))==600
    roots={}
    for key in ['smoke_seeds','formal_seeds','test']:
        with (OUT/f'manifest/{key}.csv').open() as f:roots[key]={r['hash'] for r in csv.DictReader(f)}
    v=pd.read_csv(OUT/'logs/validation_episodes.csv')
    roots['val']=set(v['hash'])
    assert len(roots['val'])==50 and len(v)==500 and len(set.union(*roots.values()))==sum(map(len,roots.values()))
    for label in seal['sets']:
        root,n=C['sets'][label]
        df=pd.read_csv(OUT/f'results/{label}.csv')
        assert len(df)==n*6 and (df.root==root).all()
        assert not df.duplicated(['index','method']).any() and not df.illegal.sum()
        assert df.groupby('index')['hash'].nunique().max()==1
        src=np.load(OUT/f'logs/{label}.npz')['events']
        assert src.shape==(n,6,300,10)
        assert np.all((src[:,:,:,0]>=0)&(src[:,:,:,0]<=80))
        for i,row in enumerate(r for r in manifest if r['label']==label):
            assert world(root,i).digest==row['hash']==df.loc[df['index']==i,'hash'].iloc[0]
        loss=df.pivot(index='index',columns='method',values='total')
        strongest=loss[NAMES[:4]].mean().idxmin()
        rng=np.random.default_rng(C['bootstrap_seed'])
        ix=rng.integers(n,size=(C['bootstrap'],n))
        model=loss[MODEL].to_numpy()
        for j,k in enumerate(NAMES+[MODEL]):
            d=df[df.method==k].sort_values('index')
            e=src[:,j]
            totals=e[:,:,7:10].sum(1)
            np.testing.assert_allclose(totals,d[['weighted','resource','start_cost']].values,atol=1e-7)
            np.testing.assert_allclose(totals.sum(1),d.total.values,atol=1e-7)
            starts=(e[:,:,1]>0).astype(int)+((e[:,:,0]>=1)&(e[:,:,0]<=64))
            np.testing.assert_array_equal(e[:,:,9],2*starts)
            assert starts.max()<=1
            if k=='MPC':
                plans=e[:,:,5]>0
                assert np.all(e[:,:,5][plans]==16)
                h=np.minimum(20,300-np.arange(300))
                assert np.array_equal(e[:,:,4][plans],np.broadcast_to(h,plans.shape)[plans])
                checks.append(dict(label=label,planned=plans.sum(),forced_hold=(~plans).sum(),
                    window20=(e[:,:,4]==20).sum(),truncated=((e[:,:,4]<20)&plans).sum(),
                    trajectories=int(e[:,:,5].sum()),candidates=e[:,:,6][plans].mean(),
                    mean_planning_us=e[:,:,3][plans].mean(),p95_planning_us=np.percentile(e[:,:,3][plans],95),
                    seconds=e[:,:,3].sum()/1e6,failed=d.solver_failures.sum()))
            def ratio(a,b):return float(a/b) if b else None
            def delay(c):return ratio((d[c].fillna(0)*d.recovered).sum(),d.recovered.sum())
            values=loss[k].to_numpy()
            means=values[ix].mean(1)
            lo,hi=np.percentile(means,[2.5,97.5])
            summary.append(dict(label=label,method=k,n=n,total=values.mean(),lo=lo,hi=hi,
                 **{field:d[field].mean() for field in ['weighted','resource','start_cost','cpu','memory','bandwidth','pre','hits','cold','recovered','starts','evictions','releases','switches','busy','waiting_busy','waiting_capacity','cpu_limit','memory_limit','bandwidth_limit']},
                 success=1-d.failed.sum()/d.jobs.sum(),high_success=1-d.high_failed.sum()/d.high_jobs.sum(),
                 hit_rate=ratio(d.hits.sum(),d.pre.sum()),cold_delay=delay('cold_delay'),from_failure=delay('cold_from_failure'),
                 mean_us=e[:,:,3].mean(),p95_us=np.percentile(e[:,:,3],95),illegal=d.illegal.sum()))
            if k==MODEL:continue
            gain=values-model
            sampled=gain[ix].mean(1)
            delta=np.percentile(sampled,[2.5,97.5])
            ci=np.percentile(sampled[means>0]/means[means>0],[2.5,97.5])
            paired.append(dict(label=label,baseline=k,strongest=k==strongest,n=n,difference=gain.mean(),
                       low=delta[0],high=delta[1],improvement=gain.mean()/values.mean(),lo=ci[0],hi=ci[1],
                       wins=(gain>1e-8).sum(),ties=(abs(gain)<=1e-8).sum(),losses=(gain< -1e-8).sum()))
        for i in range(n):
            failure.append(dict(label=label,index=i,mp=model[i],best=strongest,baseline=loss[strongest][i],difference=loss[strongest][i]-model[i]))
    table('results/summary.csv',summary)
    table('results/pairs.csv',paired)
    table('results/mpc.csv',checks)
    table('results/paired_episodes.csv',failure)
    print('Verified 600 scenarios, 3600 episode records and 1080000 steps')
    print(pd.DataFrame(summary).pivot(index='label',columns='method',values='total').to_string())
    print(pd.DataFrame([p for p in paired if p['strongest']]).to_string(index=False))
if __name__=='__main__':statistics()
