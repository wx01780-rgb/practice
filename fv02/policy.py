"""Parameter-free current-condition projection and conditional sampling."""
import copy
import numpy as np
import torch
from mech01.dynamics import Env as Intervention
from .core import MAP,SEQ,BASE,FB,CANON,inputs,distribution,encode

def project(e,g):
    # Call the existing MECH01 transition on an isolated view. calc copies pending.
    env=copy.copy(e)
    env.feedback_gain=g
    q=np.full(24,e.q)
    i,p,m=[np.tile(a,(24,1)) for a in (e.inv,e.pending,e.prev)]
    stages=[]
    components=np.zeros((24,3))
    for h in range(3):
        q,i,p,m,f,o=Intervention.calc(env,q,i,p,m,e.caps[e.t],e.arr[e.t])
        components+=.95**h*np.c_[o.sum(1)/50,3-f[:,-1],q/10]
        stages.append(f)
    return components,np.stack(stages)

def feedback_loss(on,off):
    return sum(.95**h*np.maximum(off[h]-on[h],0).mean(axis=1) for h in (1,2))

def risk(e,name):
    if name in (MAP,SEQ):
        return np.zeros((4,3))
    if name not in (BASE,FB):
        raise ValueError(name)
    comp,on=project(e,1.)
    score=comp @ np.array([1.,1.,.5])
    if name==FB:
        _,off=project(e,0.)
        score+=feedback_loss(on,off)
    return score[CANON].reshape(4,3)

def compute(xc,R):
    rc=R.min(1)
    return torch.tensor(np.concatenate((xc,rc-rc.min())),dtype=torch.float32),torch.tensor(rc,dtype=torch.float32)

def release(xm,R,name,c):
    proposal=np.zeros(4)
    if name!=MAP:
        proposal[c]=1.
    rm=R[c]
    return torch.tensor(np.concatenate((xm,proposal,rm-rm.min())),dtype=torch.float32),torch.tensor(rm,dtype=torch.float32)

@torch.no_grad()
def decision(e,last,nets,name,sample=False):
    xc,xm=inputs(e,last)
    R=risk(e,name)
    x,r=compute(xc,R)
    dc=distribution(nets[0],x,r)
    c=dc.sample() if sample else dc.logits.argmax()
    y,s=release(xm,R,name,int(c))
    dm=distribution(nets[1],y,s)
    b=dm.sample() if sample else dm.logits.argmax()
    frozen=(x,y,r,s,c,b,dc.log_prob(c),dm.log_prob(b))
    return encode(c,b),frozen,dc.probs,dm.probs

def details(frozen,pc,pm):
    x,y,r,s,c,b,lc,lm=frozen
    return dict(obs_c=x.tolist(),obs_m=y.tolist(),Rc=r.tolist(),Rm=s.tolist(),c=int(c),b=int(b),
                logp_c=float(lc),logp_m=float(lm),pc=pc.tolist(),pm=pm.tolist())
