"""Offline labels. No predicted scores or policy changes can influence the frozen paths."""
import copy,sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from .core import K,EPS,OUT,T,Env,PA,choose,load,score,read,save_json,verify,pre

def suffix(initial,k,scene,nets,closed):
    e=copy.copy(initial)
    t=e.t
    states=scene["states"]
    ys=[r["after"]["output"][-1] for r in states[:t]]
    changed=np.zeros(3,dtype=bool)
    actions=[]
    for j in range(t,T):
        if j==t:
            a=int(k)
        elif closed:
            a=choose(e,PA,nets)
        else:
            a=states[j]["original_k"]
        f=e.step(a)[0]
        actions.append(a)
        ys.append(float(f[-1]))
        old=states[j]["after"]
        # beta is strictly positive. Compare generated work, end-step stock and backlog separately.
        if not changed[0]:
            changed[0]=np.max(abs((f-old["output"])*e.beta))>EPS
        if not changed[1]:
            changed[1]=np.max(abs(e.inv-old["inv"]))>EPS
        if not changed[2]:
            changed[2]=np.max(abs(e.pending-old["pending"]))>EPS
    ref=scene["reference_y"]
    loss=score(ys,ref)[0]
    return dict(CFL=float(loss),actions=actions,terminal=ys[t:],generated_changed=bool(changed[0]),
                inventory_changed=bool(changed[1]),pending_changed=bool(changed[2]))

@torch.inference_mode()
def generate(scene):
    nets=load()
    seed=scene["seed"]
    e=Env(seed)
    labels=[]
    for t,state in enumerate(scene["states"]):
        assert all(state[key]==v for key,v in pre(e).items())
        group=[]
        for k in K:
            pair={n:suffix(e,k,scene,nets,n=="closed") for n in ("fixed","closed")}
            if k==state["canonical_k"]:
                for d in pair.values():
                    assert abs(d["CFL"]-scene["CFL"])<EPS
                    assert d["terminal"]==[r["after"]["output"][-1] for r in scene["states"][t:]]
            assert pair["fixed"]["terminal"][0]==pair["closed"]["terminal"][0]
            group.append(dict(k=int(k),**pair))
        e.step(state["original_k"])
        labels.append(group)
    save_json(OUT/"labels"/f"{seed}.json.gz",dict(seed=seed,labels=labels))
    return seed

if __name__=="__main__":
    seeds=verify()
    scenes=read(OUT/"states.json.gz")
    assert [s["seed"] for s in scenes]==seeds
    (OUT/"labels").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=int(sys.argv[1]) if len(sys.argv)>1 else 5) as pool:
        for seed in pool.map(generate,scenes):
            print(seed,flush=True)
