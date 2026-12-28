"""FV01 calc with one injection multiplier and read-only accounting."""
import numpy as np
from environment import Env as Original, C, T, N, B, RELEASE, INDEX, ORDER


class Env(Original):
    def __init__(self,seed,fault=True,feedback_gain=1.0):
        if feedback_gain not in (0.,.5,1.):
            raise ValueError(feedback_gain)
        super().__init__(seed,fault)
        self.feedback_gain=float(feedback_gain)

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
        after_pending=spare.copy()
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
        injected=self.feedback_gain*(f*self.beta)
        self.detail=(remain,injected,load,after_pending)
        return q+arr-f[:,0],inv+f[:,:-1]-f[:,1:],remain+injected,m,f,over

    def step_record(self,k):
        # step always performs a fresh prediction after any policy lookahead.
        record=super().step_record(k)
        remain,generated,load,spare=(a[k] for a in self.detail)
        return dict(**record,remain=remain.tolist(),generated=generated.tolist(),
                    load=load.tolist(),spare_after_pending=spare.tolist(),
                    cap=self.caps[self.t-1].tolist())


def scenario(seed,g):
    e=Env(seed,True,g)
    ref=Env(seed,False,g)
    a,b=C["reference"]
    reference=[ref.step_record(a*B+b) for _ in range(T)]
    assert not any(max(r["overload"])>1e-8 for r in reference)
    return e,dict(seed=seed,g=e.feedback_gain,reference_g=ref.feedback_gain,
                  arr=e.arr.tolist(),w=e.w.tolist(),bg=e.bg.tolist(),beta=e.beta.tolist(),
                  caps=e.caps.tolist(),normal_caps=ref.caps.tolist(),
                  degraded=e.deg,reference=reference)
