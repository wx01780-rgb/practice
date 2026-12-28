"""R17 serial service simulator. Each row of calc corresponds to one fixed action."""
import json
from pathlib import Path
import numpy as np

C = json.loads(Path("configs/protocol.json").read_text())
T, A, B = C["T"], C["configs"], len(C["release"])
N = A * B
NORMAL = np.array(C["normal"])
MAPS = np.array([[1+a//4, 3+(a//2)%2, *NORMAL[2:]] for a in range(A)])
CONFIG = np.repeat(np.arange(A), B)
RELEASE = np.tile(C["release"], A)
INDEX = np.arange(N)
ORDER = [np.where(CONFIG % 2 == 0, j, 1-j) if j < 2 else np.full(N,j) for j in range(10)]

def decode(k):
    if not isinstance(k,(int,np.integer)) or not 0 <= k < N:
        raise ValueError(k)
    return divmod(int(k), B)

def score(y,y0):
    y,y0 = np.asarray(y,float),np.asarray(y0,float)
    if y.ndim!=1 or y.shape!=y0.shape or not np.isfinite([y,y0]).all() or y0.sum()<=0:
        raise ValueError("Invalid reference or output")
    gap = np.maximum(y0-y,0)
    return 100*gap.sum()/y0.sum(), -100*gap/sum(y0)

class Env:
    def __init__(self,seed,fault=True,stress=None):
        s = C["stress"][stress] if stress else {}
        r = np.random.default_rng(seed)
        self.arr = r.choice(np.array(C["arrival"],float),T,p=C["prob"])*s.get("arrivals",1)
        self.w = r.uniform(*C["work"],10)
        self.bg = r.uniform(*C["background"],5)
        self.beta = r.uniform(*C["feedback"],10)
        self.fault = fault
        base = self.bg + np.bincount(NORMAL,weights=C["rate"]*(self.w+self.beta),minlength=5)
        self.caps = base*C["capacity_factor"]*r.uniform(*C["jitter"],(T,5))*s.get("capacity",1)
        self.deg = 1+seed%4
        if fault:
            self.caps[:,0]=0
            start,end=C["interval"]
            self.caps[start:s.get("end",end),self.deg]*=C["loss"]
        self.t=0
        self.q=0.
        self.inv=np.full(9,C["initial"])
        self.pending=np.zeros(10)
        self.prev=NORMAL.copy()
        self.mapping=MAPS[CONFIG] if fault else np.tile(NORMAL,(N,1))
        self.routing=np.eye(5)[self.mapping]

    def calc(self,q,inv,pending,prev,cap,arr):
        m=self.mapping
        rate=C["rate"]
        demand=np.c_[np.minimum(rate,q+arr)*RELEASE,np.minimum(rate,inv)]
        work=demand*self.w
        load=np.einsum("nki,nk->ni",self.routing,work+pending)+self.bg
        spare=np.maximum(cap-self.bg,0)[None,:]+np.zeros((N,5))
        done=np.zeros_like(work)
        remain=pending.copy()
        for j in range(10):
            k=m[:,j]
            used=np.minimum(remain[:,j],spare[INDEX,k])
            remain[:,j]-=used
            spare[INDEX,k]-=used
        for j in ORDER:
            k=m[INDEX,j]
            used=np.minimum(work[INDEX,j],spare[INDEX,k])
            done[INDEX,j]=used
            spare[INDEX,k]-=used
        f=done/self.w
        f[:,:2]*=np.where(m[:,:2]==prev[:,:2],1.,C["migration"])
        for j in reversed(range(9)):
            f[:,j]=np.minimum(f[:,j],C["buffer"]-inv[:,j]+f[:,j+1])
        over=np.maximum(load-cap,0)
        if self.fault:
            over[:,0]=0
        return q+arr-f[:,0],inv+f[:,:-1]-f[:,1:],remain+f*self.beta,m,f,over

    def predict(self):
        return self.calc(np.full(N,self.q),np.tile(self.inv,(N,1)),np.tile(self.pending,(N,1)),
                         np.tile(self.prev,(N,1)),self.caps[self.t],self.arr[self.t])

    def step(self,k):
        decode(k)
        old=self.q+self.inv.sum()+self.arr[self.t]
        self.q,self.inv,self.pending,self.prev,f,over=(x[k] for x in self.predict())
        assert abs(old-f[-1]-self.q-self.inv.sum())<1e-7
        assert self.inv.min()>=-1e-8 and self.inv.max()<=C["buffer"]+1e-8
        assert self.q>=-1e-8 and self.pending.min()>=-1e-8
        self.t+=1
        return f,over

    def features(self,pa):
        t=self.t
        values=[self.caps[t],self.bg,self.w,self.beta,self.inv,self.pending,self.prev,self.q,self.arr[t]]
        base=np.concatenate([np.atleast_1d(x/d) for x,d in zip(values,C["scale"],strict=True)]+[[t/T]])
        risk=np.zeros((N,3))
        if pa:
            x,y=C["risk_scale"]
            for h in range(C["horizon"]):
                q,i,p,m,f,o=self.predict() if h==0 else self.calc(q,i,p,m,self.caps[t],self.arr[t])
                risk+=C["discount"]**h*np.c_[o.sum(1)/x,C["rate"]-f[:,-1],q/y]
        return np.r_[base,risk.ravel()].astype("float32"),risk

    def step_record(self,k):
        f,o=self.step(k)
        return dict(t=self.t-1,k=k,q=self.q,inv=self.inv.tolist(),pending=self.pending.tolist(),
                    mapping=self.prev.tolist(),output=f.tolist(),overload=o.tolist())

def scenario(seed,stress=None):
    e=Env(seed,True,stress)
    ref=Env(seed,False,stress)
    a,b=C["reference"]
    reference=[ref.step_record(a*B+b) for _ in range(T)]
    assert not any(max(r["overload"])>1e-8 for r in reference)
    return e,dict(seed=seed,stress=stress,arr=e.arr.tolist(),w=e.w.tolist(),bg=e.bg.tolist(),
                  beta=e.beta.tolist(),caps=e.caps.tolist(),normal_caps=ref.caps.tolist(),
                  degraded=e.deg,reference=reference)
