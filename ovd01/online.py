"""Pure snapshot scoring, with only the frozen networks and current observation."""
from dataclasses import dataclass
from concurrent.futures import ProcessPoolExecutor
import copy,sys
import numpy as np
import torch
from environment import Env,MAPS,CONFIG,T,C
from learning import choose,PA
from .core import K,OUT,EPS,read,load,save_json,verify,pre

@dataclass(frozen=True,slots=True)
class Now:
    t:int
    q:float
    inv:tuple
    pending:tuple
    prev:tuple
    cap:tuple
    arrival:float
    w:tuple
    bg:tuple
    beta:tuple

def snapshot(e):
    return Now(e.t,float(e.q),tuple(e.inv.tolist()),tuple(e.pending.tolist()),tuple(e.prev.tolist()),
               tuple(e.caps[e.t].tolist()),float(e.arr[e.t]),tuple(e.w.tolist()),
               tuple(e.bg.tolist()),tuple(e.beta.tolist()))

def held(s):
    # Bypass the seeded constructor. Neither deg nor any scenario identifier exists.
    e=Env.__new__(Env)
    e.fault=True
    e.t,e.q=s.t,s.q
    e.inv,e.pending,e.prev=map(np.array,(s.inv,s.pending,s.prev))
    e.w,e.bg,e.beta=map(np.array,(s.w,s.bg,s.beta))
    e.arr=np.full(T,s.arrival)
    e.caps=np.tile(s.cap,(T,1))
    e.mapping=MAPS[CONFIG]
    e.routing=np.eye(5)[e.mapping]
    return e

def horizon(t,h):
    return min(h,T-t)

def costs(output,over,q):
    gap=np.maximum(3-output[..., -1],0)
    return over.sum(axis=-1)/50+(3-output[..., -1])+.5*q/10,gap

def normalized(values,h,discount=.95):
    weights=discount**np.arange(h)
    return weights @ np.asarray(values[:h])/weights.sum()

@torch.inference_mode()
def scores(s,nets):
    assert type(s) is Now
    e=held(s)
    mixed,gaps=[],[]
    for j in range(horizon(s.t,16)):
        q,i,p,m,f,o=e.predict() if j==0 else e.calc(q,i,p,m,e.caps[s.t],s.arrival)
        a,b=costs(f[K],o[K],q[K])
        mixed.append(a)
        gaps.append(b)
    out={}
    for h in (3,8,16):
        length=horizon(s.t,h)
        out[f"mix{h}"]=normalized(mixed,length)
        out[f"gap{h}"]=normalized(gaps,length)
    length=horizon(s.t,8)
    out["gap8u"]=normalized(gaps,length,1.)
    adaptive=np.empty((length,len(K),2))
    for idx,k in enumerate(K):
        branch=copy.copy(e)
        for j in range(length):
            a=int(k) if j==0 else choose(branch,PA,nets)
            f,o=branch.step(a)
            adaptive[j,idx]=costs(f,o,branch.q)
    out["pa_mix8"]=normalized(adaptive[:,:,0],length)
    out["pa_gap8"]=normalized(adaptive[:,:,1],length)
    out["pa_gap8u"]=normalized(adaptive[:,:,1],length,1.)
    return {key:v.tolist() for key,v in out.items()}

@torch.inference_mode()
def compute(seed):
    nets=load()
    e=Env(seed)
    rows=[]
    for t in range(T):
        s=snapshot(e)
        result=scores(s,nets)
        _,raw=e.features(True)
        original=(raw[K] @ np.array(C["risk"]))/(1+.95+.95**2)
        if t<=37:
            assert np.max(abs(result["mix3"]-original))<EPS
        k=choose(e,PA,nets)
        rows.append(dict(t=t,original_k=k,scores=result))
        e.step(k)
    save_json(OUT/"online"/f"{seed}.json.gz",dict(seed=seed,rows=rows))
    return seed

if __name__=="__main__":
    seeds=verify()
    (OUT/"online").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=int(sys.argv[1]) if len(sys.argv)>1 else 4) as pool:
        for seed in pool.map(compute,seeds):
            print(seed,flush=True)
