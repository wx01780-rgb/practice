"""All decision functions take current public state only.
s includes a warm residence counter derived from observed transitions.
"""
from numba import njit
import numpy as np
from .simulator import prepare,legal,apply,initial

@njit(cache=True)
def greedy(s,risk,param):
    on,off,stay=param
    candidate=release=lowest=0
    top=0.
    low=lo=10.
    n=0
    busy=False
    for i in range(8):
        j=i//2
        w=3-2*(i%2)
        val=risk[j]*w
        if s[i]:
            n+=1
            if s[i]==1:busy=True
        if s[i]==0 and s[16+j]<0 and risk[j]>=on and val>top:
            candidate=i+1
            top=val
        if s[i]==2 and s[20+i]>=stay:
            if val<lo:
                lowest=9+i
                lo=val
            if val<low and risk[j]<off:
                release=9+i
                low=val
    if candidate and not busy:
        if n<4:return candidate
        if lowest and top>lo and on>0:return lowest
    return release

@njit(cache=True)
def score_grid(down,risk,grid):
    loss=np.zeros(len(grid))
    for k in range(len(grid)):
        s=initial()
        for t in range(len(down)):
            auto,_=prepare(s,down[t])
            a=greedy(s,risk[t],grid[k])
            f,o,c=apply(s,a,auto)
            loss[k]+=f+o+c
    return loss

@njit(cache=True)
def search(s,paths,probs,param):
    ok=legal(s)
    best=1e12
    pick=0
    for a in range(17):
        if not ok[a]:continue
        v=0
        # Current automatic cost has already been incurred for every action.
        for k in range(len(paths)):
            b=s.copy()
            f,o,c=apply(b,a,-1)
            v+=f+o+c
            for h in range(1,paths.shape[1]):
                auto,_=prepare(b,paths[k,h])
                act=greedy(b,probs[h],param)
                f,o,c=apply(b,act,auto)
                v+=f+o+c
        if v<best:
            best=v
            pick=a
    return pick

@njit(cache=True)
def sample_search(s,p,u,param,horizon):
    # Column zero = no onset within 12 seconds. Recovered nodes have
    # zero recurrence probability inside this short nominal horizon.
    paths=np.zeros((len(u),horizon,4),np.bool_)
    cond=np.zeros((horizon,4))
    for j in range(4):
        age=s[16+j]
        if age<0:
            for h in range(horizon):
                surv=p[j,0]+p[j,1+h:].sum()
                cond[h,j]=p[j,h+1:min(h+9,13)].sum()/max(1e-12,surv)
        for k in range(len(u)):
            if age>=0:
                lo=max(15,age+1)
                start=0
                stop=lo+int((31-lo)*u[k,j,1])-age
            else:
                start=13
                r=u[k,j,0]
                for x in range(1,13):
                    r-=p[j,x]
                    if r<=0:
                        start=x
                        break
                stop=start+15+int(16*u[k,j,1])
            for h in range(start,min(horizon,stop)):paths[k,h,j]=True
    return search(s,paths,cond,param)

@njit(cache=True)
def oracle(s,future,param):
    n=len(future)
    probs=np.zeros((n,4))
    for h in range(n):
        for j in range(4):
            probs[h,j]=future[h+1:min(n,h+9),j].any()
    return search(s,future.reshape((1,n,4)),probs,param)

def grids(C):
    tg=np.array([(a,a-b,0) for a in C['threshold_on'] for b in C['threshold_margin']])
    hg=np.array([(a,b,d) for a in C['greedy_on'] for b in C['greedy_off'] if b<a for d in C['residence']])
    return tg,hg
