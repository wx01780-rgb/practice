from dataclasses import dataclass
import numpy as np
import hashlib
from . import C

@dataclass(frozen=True)
class ScenarioTrace:
    root:int
    index:int
    z:np.ndarray
    down:np.ndarray
    events:tuple
    digest:str

def scenario(root,index):
    cfg=C|C['ood'].get(str(root),{})
    g=np.random.default_rng(np.random.SeedSequence([root,index]))
    T=cfg['episode']
    x=np.full((T,4),.1)
    down=np.zeros((T,4),bool)
    events=[]
    def integer(bounds):return int(g.integers(bounds[0],bounds[1]+1))
    for j in range(4):
        t=integer(cfg['health'])
        while t<T:
            k=int(g.choice(3,p=cfg['events']))
            start=t
            if k!=2:
                d=integer(cfg['warning'])
                u=np.arange(1,d+1)/(d+1)
                signal=u if k==0 else np.sin(np.pi*u)
                x[t:t+d,j]+=(g.uniform(.65,.9)*signal**g.uniform(.8,1.5))[:T-t]
                t+=d
            due=t
            if k!=1:
                t+=integer(cfg['duration'])
                down[due:t,j]=True
                x[due:t,j]=1
            events.append((j,k,start,due,t))
            t+=integer(cfg['health'])
    load=np.clip(.5+.25*np.sin(np.arange(T)[:,None]*np.pi/20+g.uniform(0,2*np.pi,4))+.1*g.standard_normal((T,4)),0,1)
    e=cfg['sigma']*g.standard_normal((T,4,3))
    for t in range(1,T):e[t]+=.5*e[t-1]
    z=np.empty((T,4,4),np.float32)
    z[:,:,:3]=np.clip([.10,.05,.05]+x[:,:,None]*[.75,.85,.70]+load[:,:,None]*[.15,.1,.25]+e,0,1)
    z[:,:,3]=load
    z.flags.writeable=down.flags.writeable=False
    h=hashlib.sha256(z.tobytes()+down.tobytes()+str(events).encode()).hexdigest()
    return ScenarioTrace(root,index,z,down,tuple(events),h)
