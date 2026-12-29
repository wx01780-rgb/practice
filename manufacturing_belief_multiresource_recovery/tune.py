from policies import *
from world import world
import itertools

def tune():
    grid=np.array(list(itertools.product(C['hold_cost_seconds'],C['release_threshold'])),float)
    vals=np.zeros((2,len(grid)))
    rows=[]
    for i in range(50):
        tr=world(8200,i)
        rates,L,fast=tr.spec
        for j in range(2):
            v=score_grid(tr.down,tr.stage,tr.gain,rates,L,grid,bool(j),tr.jobs,tr.early)
            vals[j]+=v/50
            for idx,y in enumerate(v):
                rows.append(dict(index=i,hash=tr.digest,resource=j,h=grid[idx,0],release=grid[idx,1],cost=y))
    table('results/greedy_validation.csv',rows)
    selected={name:grid[vals[j].argmin()].tolist() for j,name in enumerate(['Risk-Greedy','Resource-Greedy'])}
    dump('manifest/greedy.json',selected)
    print(vals,selected,flush=True)

def warmup():
    z=world(8100,0)
    rates,L,f=z.spec
    counts=rates[:,np.arange(16)%4].copy()
    param=np.array([1.,0.])
    x=initial()
    a,n=mpc(x,z.stage[0],z.beliefs[0],z.gain[0],rates,L,f,param,20,937,counts,.2*counts)
    print('warmup MPC',a,n,flush=True)
    print('warmup oracle',oracle_search(x,z.stage[:20],z.down[:20],z.gain[:20],rates,L,param,z.jobs[:20],z.early[:20]),flush=True)
if __name__=='__main__':
    tune()
    warmup()
