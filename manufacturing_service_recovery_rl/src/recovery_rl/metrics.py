"""Append-only step records and an independent event accounting pass."""
import numpy as np
from . import OUT

def record(info,submitted,microseconds,reward):
    return [*info['modes'],submitted,info['action'],info['auto'],info['evicted'],
            *info['losses'],round(microseconds,2),int(info['invalid']),reward]

def metrics(tr,rows,name):
    log=np.asarray(rows)
    a=log[:,:15].astype(int)
    assert a.shape==(300,15)
    s=a[:,:8]
    down=tr.down.repeat(2,1)
    failed=np.where(down,np.choose(s,[5,5,5,1,0]),0)
    occ=(s>0).sum(1)
    cold=(a[:,10]>=0)
    pre=(a[:,9]>0)&(a[:,9]<=8)
    loss=np.column_stack((failed@np.tile([3,1],4),2*occ,cold.astype(int)+pre))
    np.testing.assert_array_equal(loss,a[:,12:15])
    np.testing.assert_allclose(-88*log[:,17],loss.sum(1),atol=1e-6)
    assert np.all((a[:,8]!=a[:,9])==log[:,16])
    # A repair coincident with completion can release and immediately
    # rebuild the same service. Adjacent mode snapshots then both say BUILDING.
    starts=np.zeros((300,8),dtype=int)
    starts[cold,a[cold,10]]=1
    starts[pre,a[pre,9]-1]=1
    building=starts.copy()
    for lag in (1,2,3):building[lag:]+=starts[:-lag]
    np.testing.assert_array_equal(building,(s==1).astype(int))
    np.testing.assert_array_equal(starts.sum(1),loss[:,2])
    hits=censor=complete=not_recovered=short=0
    durations=[]
    release=[]
    leads=[]
    for t in np.flatnonzero(pre):
        j=a[t,9]-1
        if t+4>=300:continue
        complete+=1
        end=t+4
        while end<300 and s[end,j] in (2,3,4):end+=1
        censor+=int(end==300)
        idx=np.flatnonzero(s[t+4:end,j]>=3)
        if len(idx):
            hits+=1
            leads.append(int(4+idx[0]))
    for j,k,first,due,end in tr.events:
        if due>=300:continue
        for i in (2*j,2*j+1):
            if k==1:
                if s[due-1,i] in (1,2):
                    t=due
                    while t<300 and s[t,i]:t+=1
                    release.append(t-due)
            else:
                durations.append(float(failed[due:end,i].sum()/5))
                if not (s[due:end,i]>=3).any():
                    if end>300:short+=1
                    else:not_recovered+=1
    assert abs(sum(durations)-failed.sum()/5)<1e-6
    return dict(root=tr.root,index=tr.index,hash=tr.digest,method=name,train_seed=11 if name.startswith('RP') else '',
        loss=int(loss.sum()),weighted=int(loss[:,0].sum()),ordinary_loss=int(loss[:,1].sum()),starts=int(loss[:,2].sum()),
        success=1-failed.sum()/12000,high=1-failed[:,::2].sum()/6000,ordinary=1-occ.sum()/1200,
        slot_seconds=occ.sum(),downtime=failed.sum()/5,delay=np.mean(durations) if durations else None,
        p95=np.percentile(durations,95) if durations else None,unrecovered=not_recovered,truncated_outages=short,
        proactive=int(pre.sum()),completed=complete,hits=hits,hit_rate=hits/complete if complete else None,
        right_censored=censor,unfinished=int(pre.sum())-complete,cold=int(cold.sum()),switch=int((s==3).sum()),
        release_delay=np.mean(release) if release else None,false_exposures=len(release),
        invalid=int(log[:,16].sum()),hold=int((a[:,8]==0).sum()),released=int((a[:,9]>8).sum()),
        decision_us=np.median(log[:,15]),decision_p95_us=np.percentile(log[:,15],95),
        delays=' '.join(map(str,durations)),false_delays=' '.join(map(str,release)),lead_to_takeover=' '.join(map(str,leads)))

def save(tr,name,rows):
    p=OUT/'raw'/str(tr.root)/name
    p.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(p/f'{tr.index}.npz',steps=np.asarray(rows))
    return metrics(tr,np.load(p/f'{tr.index}.npz')['steps'],name)
