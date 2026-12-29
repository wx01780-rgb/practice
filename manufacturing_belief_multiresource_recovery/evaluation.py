"""Evaluate public-state policies. Oracle and exogenous-trace access stay here."""
from time import perf_counter_ns
from policies import *
from world import world
import sys, itertools
EVENTS={}
NAMES=['Reactive','Risk-Greedy','Resource-Greedy','MPC','Clairvoyant']
MODEL='MaskablePPO'

@njit(cache=True)
def pressure(x):
    blocked=0
    by=np.zeros(3,np.int32)
    for i in range(16):
        if x[i]<0:
            if x[18]&(1<<(i//2)):blocked+=1
            for k in range(4):
                for r in range(3):
                    if x[19+3*k+r]+D[i%4,r]>CAP[k,r]:by[r]+=1
    return blocked,by

def replay(z,name,acts,us,steps,save=False):
    rates,L,_=z.spec
    x=initial()
    modes=np.empty((300,16),np.int8)
    pos=np.empty_like(modes)
    loss=np.empty((300,3))
    switches=np.empty_like(modes)
    auto=np.zeros(300,int)
    eviction=np.zeros(300,int)
    wait=busy=stall=full=0
    limits=np.zeros(3,int)
    for t,a in enumerate(acts):
        auto[t],eviction[t]=prepare(x,z.down[t],z.stage[t],z.gain[t],rates,L)
        assert eligible(x,a)
        w,by=pressure(x)
        wait+=w
        busy+=int(x[16]>=0)
        stall+=int(w>0 and x[16]>=0)
        full+=int(w>0 and x[16]<0)
        limits+=by>0
        apply(x,a,L)
        loss[t]=cost(x,z.stage[t],z.jobs[t],z.early[t],auto[t],a)
        pos[t]=x[:16]
        modes[t]=[mode(x,j) for j in range(16)]
        switches[t]=[(x[31]>>(j//2))&1 for j in range(16)]
    # Independent reconstruction of resource use, starts, losses and rates.
    req=np.tile(D,(4,1))
    used=np.stack([(pos==k).astype(int)@req for k in range(4)],1)
    assert (used<=CAP).all() and (used>=0).all() and ((modes==1).sum(1)<=1).all()
    down=(z.down[:,None]&(1<<np.arange(8)))!=0
    down=down.repeat(2,1)
    hot=(modes==3)&switches.astype(bool)
    missed=np.where(hot,z.early,np.where(down&(modes!=3),z.jobs,0))
    weights=W[z.stage][:,np.arange(16)%4]
    high=weights>=3
    pre=(acts>=1)&(acts<=64)
    nstart=(auto>0).astype(int)+pre
    assert nstart.max()<=1
    rebuilt=np.column_stack(((missed*weights).sum(1),1.5*(used/CAP).sum((1,2)),2*nstart))
    np.testing.assert_allclose(loss,rebuilt,rtol=1e-12,atol=1e-10)
    util=(used/CAP).mean((0,1))
    hits=0
    durations=[]
    outages=[]
    for t in np.flatnonzero(nstart):
        a=int(acts[t] if pre[t] else auto[t])
        j,k=divmod(a-1,4)
        finish=t+L[j%4,k]
        assert np.all(modes[t:finish,j]==1)
        if pre[t]:
            end=finish
            while end<300 and modes[end,j] in (2,3):
                if modes[end,j]==3:
                    hits+=1
                    break
                end+=1
        elif finish<300 and modes[finish,j]==3:
            durations.append(int(finish-t))
            origin=t
            while origin>0 and down[origin-1,j]:origin-=1
            outages.append(int(finish-origin))
    path=OUT/'logs'/f'{z.root}_{name}_{z.index}.npz'
    if save:
        path.parent.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(path,action=acts,auto=auto,eviction=eviction,mode=modes,position=pos,
             jobs=z.jobs,down=z.down,early=z.early,cost=loss,us=us,plan=steps)
    if z.root>=8300:
        EVENTS[z.root,z.index,name]=np.column_stack((acts,auto,eviction,us,steps,loss))
    planned=steps[:,1]>0
    return dict(root=z.root,index=z.index,hash=z.digest,method=name,training_seed=11 if name==MODEL else '',
        total=loss.sum(),weighted=loss[:,0].sum(),resource=loss[:,1].sum(),start_cost=loss[:,2].sum(),
        jobs=z.jobs.sum(),failed=missed.sum(),success=1-missed.sum()/z.jobs.sum(),high_jobs=z.jobs[high].sum(),
        high_failed=missed[high].sum(),high_success=1-missed[high].sum()/z.jobs[high].sum(),
        cpu=util[0],memory=util[1],bandwidth=util[2],pre=int(pre.sum()),hits=hits,hit_rate=hits/pre.sum() if pre.any() else None,
        cold=int((auto>0).sum()),recovered=len(durations),cold_delay=np.mean(durations) if durations else None,
        cold_from_failure=np.mean(outages) if outages else None,starts=nstart.sum(),evictions=sum(int(v).bit_count() for v in eviction),
        releases=int((acts>=65).sum()),switches=int(hot.sum()),busy=busy,waiting_service_seconds=wait,
        waiting_busy=stall,waiting_capacity=full,cpu_limit=limits[0],memory_limit=limits[1],bandwidth_limit=limits[2],
        mean_us=us.mean(),p95_us=np.percentile(us,95),plan_calls=planned.sum(),paths=steps[:,1].max(),
        min_horizon=int(steps[planned,0].min()) if planned.any() else 0,max_horizon=steps[:,0].max(),
        avg_candidates=steps[planned,2].mean() if planned.any() else 0,solver_failures=0,illegal=0)

def baseline(z,name,param,keys,save=False):
    x=initial()
    rates,L,fast=z.spec
    counts=rates[:,np.arange(16)%4].copy()
    early=.2*counts
    times=np.empty(300)
    actions=np.empty(300,np.int32)
    stats=np.zeros((300,3),np.int32)
    actual=0.
    for t in range(300):
        p=z.stage[t]
        g=z.gain[t]
        auto,ev=prepare(x,z.down[t],p,g,rates,L)
        horizon=min(20,300-t)
        before=perf_counter_ns()
        if name=='Reactive':a=reactive(x)
        elif name in ('Risk-Greedy','Resource-Greedy'):
            a=greedy(x,g,L,param[0],param[1],name=='Resource-Greedy')
        elif name=='MPC':
            a,n=mpc(x,p,z.beliefs[t],g,rates,L,fast,param,horizon,int(keys[t]),counts,early)
            if n>1:stats[t]=(horizon,16,n)
        else:
            assert name=='Clairvoyant'
            s=slice(t,t+horizon)
            a,n=oracle_search(x,z.stage[s],z.down[s],z.gain[s],rates,L,param,z.jobs[s],z.early[s])
            stats[t]=(horizon,1,n)
        times[t]=(perf_counter_ns()-before)/1000
        actions[t]=a
        apply(x,a,L)
        actual+=sum(cost(x,p,z.jobs[t],z.early[t],auto,a))
    row=replay(z,name,actions,times,stats,save)
    assert abs(row['total']-actual)<1e-7
    if name=='MPC':
        # Preserve actual planning time, number of candidates and horizon per step.
        folder=Path('local/timing')
        folder.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(folder/f'{z.root}_{z.index}.npz',stats=stats,us=times)
    return row

def methods(z,params,save=False):
    keys=np.random.default_rng([C['forecast_seed'],z.index]).integers(0,2**31,300)
    return [baseline(z,k,np.array(params.get(k,params['Resource-Greedy'])),keys,save) for k in NAMES]

def audit():
    from tune import warmup
    warmup()
    params=read('manifest/greedy.json')
    methods(world(8100,501),params)
    rows=[]
    for i in range(50):
        results=methods(world(8100,i),params)
        rows+=results
        if i%5==0:print(i,[round(r['total']) for r in results],round(results[3]['mean_us']),flush=True)
    table('results/audit.csv',rows)
    out={k:{f:float(np.mean([r[f] for r in rows if r['method']==k])) for f in
       ['total','weighted','resource','busy','waiting_busy','waiting_capacity','cpu_limit','memory_limit','bandwidth_limit','evictions','pre','mean_us']} for k in NAMES}
    dump('manifest/audit.json',out)
    print(out,flush=True)
if __name__=='__main__':audit()
