from pathlib import Path
import json,csv,hashlib,os,gzip
import numpy as np
import torch
from environment import Env,T,scenario,score
from learning import PA,networks,choose,policy,save_json

CONFIG=Path("configs/OVD01.json")
P=json.loads(CONFIG.read_bytes())
OUT=Path(os.environ.get("OVD_DIR","reports/OVD01"))
K=np.array(P["actions"])
EPS=P["tol"]
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def verify():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    assert sha(CONFIG)=="3b284c726a90ac02f386f6414a101a37929c4677b8a7fdc3e2305583eb58f583"
    for p,h in P["sha256"].items():
        assert sha(p)==h,p
    assert P["seeds"]==json.loads(Path("configs/FV02_registration.json").read_bytes())["seeds"]
    return P["seeds"]

def load(archive=False):
    p="baseline/R17_reward/PA_R17.pt" if archive else "runs/FV01/PA-MAPPO/actors.pt"
    model=networks()[:2]
    for m,w in zip(model,torch.load(p,weights_only=True,map_location="cpu"),strict=True):
        m.load_state_dict(w)
        m.eval().requires_grad_(False)
    return model

def read(p):
    with gzip.open(p) as f:
        return json.load(f)

def table(p,rows):
    with p.open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

def csvrows(p):
    with Path(p).open(encoding="utf8") as f:
        return list(csv.DictReader(f))

def canon(k):
    return k//6*6+k%3

def phase(t):
    return next(f"{a}-{b}" for a,b in zip(P["phase_starts"],P["phase_ends"]) if a<=t<=b)

def breakdown(e,nets):
    x,raw=e.features(True)
    z=torch.from_numpy(x)
    a,b=nets
    actor=(a(z)[:,None]+b(z)[None,:]).flatten()
    cost=z[-72:].reshape(24,3) @ z.new_tensor([1.,1.,.5])
    logits=actor-4*cost
    assert torch.equal(logits,policy(nets,z,True))
    k=int(logits.argmax())
    u=logits.numpy()
    best=np.maximum(u[K],u[K+3])
    assert canon(k)==int(K[best.argmax()])
    probs=logits.double().softmax(0).numpy()
    assert abs((probs[K]+probs[K+3]).sum()-1)<EPS
    return k,dict(actor=actor.tolist(),penalty=(4*cost).tolist(),final=u.tolist(),
                  risk_input=x[-72:].reshape(24,3).tolist(),raw=raw.tolist(),
                  prob=probs.tolist(),class_prob=(probs[K]+probs[K+3]).tolist())

def pre(e):
    return dict(t=e.t,q=e.q,inv=e.inv.tolist(),pending=e.pending.tolist(),prev=e.prev.tolist(),
                cap=e.caps[e.t].tolist(),arrival=float(e.arr[e.t]))

@torch.inference_mode()
def audit():
    seeds=verify()
    current,legacy=load(),load(True)
    out=[]
    source=csvrows("runs/MECH01/matched/cfl.csv")
    prior=csvrows("runs/FV02/main/cfl.csv")
    assert len({r["seed"] for r in source})==len(source)
    assert [int(r["seed"]) for r in prior]==seeds
    scenes=[]
    keys=set()
    for seed,row in zip(seeds,prior):
        hist=next(r for r in source if int(r["seed"])==seed)
        traj=read(f"runs/MECH01/matched/{seed}.json.gz")["conditions"]["full"]
        e,s=scenario(seed)
        g=Env(seed)
        y0=[r["output"][-1] for r in s["reference"]]
        assert y0==[r["output"][-1] for r in traj["reference"]]
        states=[]
        gy=[]
        for t in range(T):
            k,parts=breakdown(e,current)
            assert k==choose(e,PA,legacy)==traj["results"][PA]["trace"][t]["k"]
            for ar in (*e.predict(),np.array(parts["raw"])):
                assert np.max(np.abs(ar[K]-ar[K+3]))<=EPS
            for kk in K:
                assert canon(kk)==canon(kk+3)==kk
                keys.add((seed,t,int(kk)))
            before=pre(e)
            rec=e.step_record(k)
            old=traj["results"][PA]["trace"][t]
            assert all(rec[key]==old[key] for key in rec)
            states.append(dict(**before,original_k=k,canonical_k=canon(k),parts=parts,after=rec))
            kg=choose(g,"GRAR")
            assert kg==traj["results"]["GRAR"]["trace"][t]["k"]
            gy.append(g.step(kg)[0][-1])
        y=[r["after"]["output"][-1] for r in states]
        value,rs=score(y,y0)
        gv=score(gy,y0)[0]
        for name,v,other in [(PA,value,"FV01-PA"),("GRAR",gv,"GRAR")]:
            assert max(abs(v-float(hist["full_"+name])),abs(v-float(row[other])),
                       abs(v-traj["results"][name]["CFL"]))<=P["replay_tol"],(seed,name,v)
        out.append(dict(seed=seed,PA=value,GRAR=gv,PA_diff=value-float(hist["full_"+PA]),
                        GRAR_diff=gv-float(hist["full_GRAR"])))
        scenes.append(dict(**s,states=states,reference_y=y0,CFL=value,reward=rs.tolist()))
    assert len(keys)==19200
    for col,n in [("PA",PA),("GRAR","GRAR")]:
        avg=np.mean([r[col] for r in out])
        assert abs(avg-P["expected"][n])<=P["replay_tol"]
        print(col,avg,flush=True)
    OUT.mkdir(exist_ok=True,parents=True)
    table(OUT/"replay.csv",out)
    save_json(OUT/"states.json.gz",scenes)
    print(len(keys),"paired canonical keys, 1600 matching raw decisions")
if __name__=="__main__":
    audit()
