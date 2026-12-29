from common import *
from dataclasses import dataclass

@njit(cache=True)
def load(rates,phase,j):
    a=(j%2)*2
    return min(1.,(rates[phase,a]+rates[phase,a+1])/12.)

@njit(cache=True)
def update(b,z,prior=False):
    # z = mean of eight load-adjusted observations, variance sigma^2 / 8
    u=np.empty(3)
    for r in range(3):
        pr=b[r] if prior else b[0]*PH[0,r]+b[1]*PH[1,r]+b[2]*PH[2,r]
        ll=0.
        for c in range(3):ll+=((z[c]-MU[r,c])/SD[c])**2
        u[r]=np.log(pr) - 4*ll if pr>0 else -np.inf
    mx=max(u[0],u[1],u[2])
    for r in range(3):u[r]=np.exp(u[r]-mx)
    v=u[0]+u[1]+u[2]
    for r in range(3):b[r]=u[r]/v

@njit(cache=True)
def risk(b,rates,stage,fast,q,g):
    # Four service types repeat. Two possible server load groups.
    for j in range(2):
        scale=.75+.5*load(rates,stage,j)
        a=1-min(.25,HAZ[0]*scale)
        c=1-min(.25,HAZ[1]*scale)
        d=1-min(.25,HAZ[2]*scale)
        u,v,w=b[0],b[1],b[2]
        q[j]=1-u*a-v*c-w*d
        for h in range(8):
            u*=a
            v*=c
            w*=d
            u,v,w=(u*PH[0,0]+v*PH[1,0]+w*PH[2,0],
                   u*PH[0,1]+v*PH[1,1]+w*PH[2,1],
                   u*PH[0,2]+v*PH[1,2]+w*PH[2,2])
        for i in range(j*2,j*2+2):
            g[i]=(1-u-v-w)*rates[stage,i]*W[stage,i]*(fast[i]-.2)

@njit(cache=True)
def causal(y,stage,rates,fast):
    n=len(y)
    bs=np.empty((n,3))
    qs=np.empty((n,2))
    gs=np.empty((n,4))
    b=np.array([1.,0.,0.])
    for t in range(n):
        z=np.zeros(3)
        for j in range(8):
            l=load(rates,stage[t],j)
            for c in range(3):z[c]+=(y[t,j,c]-l*EFF[c])/8
        update(b,z,t==0)
        bs[t]=b
        risk(b,rates,stage[t],fast,qs[t],gs[t])
    return bs,qs,gs

@dataclass(frozen=True)
class Trace:
    root:int
    index:int
    stage:np.ndarray
    down:np.ndarray
    y:np.ndarray
    jobs:np.ndarray
    early:np.ndarray
    hidden:np.ndarray
    beliefs:np.ndarray
    q:np.ndarray
    gain:np.ndarray
    spec:tuple
    digest:str

def world(root,index):
    rng=np.random.default_rng(np.random.SeedSequence([root,index]))
    rates,L,fast=spec(root)
    p=HAZ.copy()
    if root==8500:p[2]=C['shock_hazard']
    st=np.zeros(300,np.int32)
    h=np.zeros_like(st)
    draw=rng.random((299,2))
    pc,hc=PT.cumsum(1),PH.cumsum(1)
    for t in range(1,300):
        st[t]=np.searchsorted(pc[st[t-1]],draw[t-1,0])
        h[t]=np.searchsorted(hc[h[t-1]],draw[t-1,1])
    lam=rates[st][:,np.arange(16)%4]
    loads=np.minimum(1.,lam.reshape(300,8,2).sum(2)/12)
    fail=np.minimum(.25,p[h,None]*(.75+.5*loads))
    u=rng.random((300,8))
    down=np.zeros((300,8),bool)
    for t in range(1,300):
        down[t]=np.where(down[t-1],u[t]>=C['repair'],u[t]<fail[t-1])
    masks=(down@(1<<np.arange(8))).astype(np.int32)
    y=MU[h,None,:]+loads[:,:,None]*EFF+rng.normal(size=(300,8,3))*SD*(C['noise_scale'] if root==8400 else 1)
    jobs=np.ascontiguousarray(rng.poisson(lam),dtype=np.int32)
    early=rng.binomial(jobs,.2).astype(np.int32)
    b,q,g=causal(y,st,rates,fast)
    arrays=(st,masks,y,jobs,early,h,b,q,g)
    digest=hashlib.sha256(b''.join(a.tobytes() for a in (*arrays[:6],rates,L))).hexdigest()
    for a in arrays:a.flags.writeable=False
    return Trace(root,index,*arrays,(rates,L,fast),digest)
