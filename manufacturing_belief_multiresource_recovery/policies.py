"""Online controllers and a separate counterfactual future-information diagnostic."""
from engine import *
from world import update,risk,load

@njit(cache=True)
def greedy(x,g,L,h,threshold,resource,force=False):
    best=-1e10 if force else 0.
    remove=0
    low=threshold
    action=0
    for i in range(16):
        r=i%4
        if mode(x,i)==2:
            value=g[r]-h*PRICE[r,x[i]]
            if value<low:
                remove=i+65
                low=value
        if x[16]>=0 or x[i]>=0 or x[18]&(1<<(i//2)):continue
        value=g[r]-h*MINPRICE[r]-2
        if value<=best:continue
        for k in range(4):
            if not fits(x,i,k):continue
            if resource:
                # Penalize bottleneck saturation after placing the new replica.
                peak=0.
                for c in range(3):peak=max(peak,(x[19+k*3+c]+D[r,c])/CAP[k,c])
                score=g[r]-h*PRICE[r,k]-2-.5*peak*peak
            else:score=value-.000001*L[r,k]
            if score>best:action,best=1+4*i+k,score
    return action if action else remove

@njit(cache=True)
def reactive(x):
    for i in range(16):
        if mode(x,i)==2:return 65+i
    return 0

@njit(cache=True)
def score_grid(down,stage,g,rates,L,grid,resource,jobs,early):
    v=np.zeros(len(grid))
    for n in range(len(grid)):
        x=initial()
        for t in range(300):
            auto,_=prepare(x,down[t],stage[t],g[t],rates,L)
            a=greedy(x,g[t],L,grid[n,0],grid[n,1],resource)
            apply(x,a,L)
            f,u,b=cost(x,stage[t],jobs[t],early[t],auto,a)
            v[n]+=f+u+b
    return v

@njit(cache=True)
def candidate(x,g,L,param,extras):
    actions=np.zeros(8,np.int32)
    actions[1]=greedy(x,g,L,param[0],param[1],True)
    actions[2]=greedy(x,g,L,param[0],param[1],True,True)
    actions[3]=greedy(x,g,L,param[0],param[1],False,True)
    worst=1e12
    for i in range(16):
        if mode(x,i)==2:
            u=g[i%4]-3*PRICE[i%4,x[i]]
            if u<worst:
                actions[4]=65+i
                worst=u
    for i in range(len(extras)):actions[5+i]=extras[i]
    return actions

@njit(cache=True)
def draw(p):
    u=np.random.random()
    for j in range(len(p)-1):
        u-=p[j]
        if u<0:return j
    return len(p)-1

@njit(cache=True)
def search(x,actions,rates,L,stage,down,g,param,counts,early,oracle):
    # Same paths and continuation across all candidates. Demand is integrated
    # analytically conditional on phase for MPC (no queues, linear failure cost).
    best=1e18
    pick=0
    tried=0
    for c in range(len(actions)):
        a=actions[c]
        dup=False
        for j in range(c):
            if a==actions[j]:dup=True
        if dup:continue
        tried+=1
        score=0.
        for s in range(len(stage)):
            y=x.copy()
            for t in range(stage.shape[1]):
                p=stage[s,t]
                if t==0:
                    auto=0
                    choice=a
                else:
                    auto,_=prepare(y,down[s,t],p,g[s,t],rates,L)
                    choice=greedy(y,g[s,t],L,param[0],param[1],True)
                apply(y,choice,L)
                j=t if oracle else p
                f,u,b=cost(y,p,counts[j],early[j],auto,choice)
                score+=f+u+b
        if score<best-1e-8:
            best=score
            pick=a
    return pick,tried

@njit(cache=True)
def mpc(x,phase,belief,g0,rates,L,fast,param,length,key,counts,early):
    actions=candidate(x,g0,L,param,np.zeros(0,np.int32))
    if actions.max()==0:return 0,1
    np.random.seed(key)
    stage=np.empty((16,length),np.int32)
    down=np.empty_like(stage)
    g=np.empty((16,length,4))
    q=np.empty(2)
    z=np.empty(3)
    for s in range(16):
        b=belief.copy()
        h=draw(b)
        stage[s,0]=phase
        down[s,0]=x[18]
        g[s,0]=g0
        for t in range(1,length):
            p=stage[s,t-1]
            mask0=down[s,t-1]
            nextmask=0
            for j in range(8):
                r=np.random.random()
                fail=(r>=1/30) if mask0&(1<<j) else r<min(.25,HAZ[h]*(.75+.5*load(rates,p,j)))
                if fail:nextmask|=1<<j
            down[s,t]=nextmask
            h=draw(PH[h])
            stage[s,t]=draw(PT[p])
            for j in range(3):z[j]=MU[h,j]+np.random.randn()*SD[j]/np.sqrt(8.)
            update(b,z)
            risk(b,rates,stage[s,t],fast,q,g[s,t])
    return search(x,actions,rates,L,stage,down,g,param,counts,early,False)

@njit(cache=True)
def oracle_search(x,stage,down,g,rates,L,param,jobs,early):
    # Only this function sees actual future events. Try placements that cover
    # urgent losses, including a second placement minimizing reservation cost.
    extra=np.zeros(3,np.int32)
    high=0.
    if x[16]<0:
        for i in range(16):
            bit=1<<(i//2)
            if x[i]>=0 or x[18]&bit:continue
            for t in range(1,len(stage)):
                if down[t]&bit:
                    r=i%4
                    for k in range(4):
                        if fits(x,i,k):
                            score=rates[stage[t],r]*W[stage[t],r]*min(t,L[r,k])/(1+abs(t-L[r,k]))-PRICE[r,k]
                            if score>high:
                                high=score
                                extra[0]=1+4*i+k
                    break
    n=len(stage)
    return search(x,candidate(x,g[0],L,param,extra),rates,L,stage.reshape((1,n)),
                  down.reshape((1,n)),g.reshape((1,n,4)),param,jobs,early,True)
