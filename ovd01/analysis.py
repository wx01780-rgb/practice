"""Compare scores as costs. Keep outcome labels separate from all online scores."""
from itertools import combinations
import numpy as np
from .core import K,OUT,EPS,P,read,table,verify,phase

METHODS=["full","actor","risk","mix3","mix8","mix16","gap3","gap8","gap16","gap8u","pa_mix8","pa_gap8","pa_gap8u"]
MODES=["closed","fixed"]
PAIRS=np.triu_indices(12,1)
SETS=["mapping","release","both"]

def rank(x):
    # Average ranks (shifted by -1); tolerance groups anchored at their smallest value.
    order=np.argsort(x,kind="stable")
    r=np.zeros(12)
    i=0
    while i<len(x):
        j=i+1
        while j<len(x) and x[order[j]]-x[order[i]]<=EPS:
            j+=1
        r[order[i:j]]=(i+j-1)/2
        i=j
    return r-5.5

def pairs(x):
    d=x[PAIRS[0]]-x[PAIRS[1]]
    return np.where(abs(d)<=EPS,0,np.sign(d))

def best(x):
    return x<=x.min()+EPS

def pick(mask,original):
    return original if mask[original] else int(np.flatnonzero(mask)[0])

def class_costs(state,online):
    parts=state["parts"]
    def max_class(key):
        u=np.array(parts[key])
        return -np.maximum(u[K],u[K+3])
    return dict(full=max_class("final"),actor=max_class("actor"),
                risk=np.array(parts["raw"])[K] @ np.array([1.,1.,.5]),**{k:np.array(v) for k,v in online.items()})

def summarize():
    seeds=verify()
    scenes=read(OUT/"states.json.gz")
    assert [r["seed"] for r in scenes]==seeds
    actions,states,scores=[],[],[]
    for scene in scenes:
        seed=scene["seed"]
        labels=read(OUT/"labels"/f"{seed}.json.gz")
        forecasts=read(OUT/"online"/f"{seed}.json.gz")
        assert labels["seed"]==forecasts["seed"]==seed
        for t,(state,group,pred) in enumerate(zip(scene["states"],labels["labels"],forecasts["rows"],strict=True)):
            assert pred["t"]==state["t"]==t and pred["original_k"]==state["original_k"]
            assert [r["k"] for r in group]==K.tolist()
            orig=int(np.where(K==state["canonical_k"])[0][0])
            prefix=dict(seed=seed,t=t,phase=phase(t),original_k=state["original_k"],original_class=K[orig])
            costs=class_costs(state,pred["scores"])
            assert set(costs)==set(METHODS)
            costs={name:costs[name] for name in METHODS}
            assert int(costs["full"].argmin())==orig
            top={k:best(v) for k,v in costs.items()}
            chosen={k:pick(b,orig) for k,b in top.items()}
            labels_by_mode={m:np.array([r[m]["CFL"] for r in group]) for m in MODES}
            immediate=np.maximum(0,scene["reference_y"][t]-np.array([r["fixed"]["terminal"][0] for r in group]))
            sm=dict(**prefix,original_CFL=scene["CFL"],immediate_flat=int(np.ptp(immediate)<=EPS),
                    actor_k=K[chosen["actor"]],risk_k=K[chosen["risk"]],legacy_risk_ties=top["risk"].sum(),
                    common_opt=int(np.any(best(labels_by_mode["closed"]) & best(labels_by_mode["fixed"]))))
            for mode,y in labels_by_mode.items():
                assert abs(y[orig]-scene["CFL"])<EPS
                target=best(y)
                improved=not target[orig]
                ry,py=rank(y),pairs(y)
                candidate=int(np.flatnonzero(target)[0])
                att="correct"
                if improved:
                    aa=target[chosen["actor"]]
                    rr=target[chosen["risk"]]
                    att=("combination" if aa and rr else "actor_miss" if rr else "risk_miss" if aa else "joint_miss")
                sm.update({mode+"_min":y.min(),mode+"_best_k":K[candidate],mode+"_regret":y[orig]-y.min(),
                           mode+"_improvable":int(improved),mode+"_conflict":int(not np.any(top["risk"]&target)),
                           mode+"_category":att,mode+"_optimal_count":target.sum()})
                mapping=K//6!=K[orig]//6
                release=K%3!=K[orig]%3
                for label,mask in zip(SETS,[mapping&~release,~mapping&release,mapping&release]):
                    ids=np.flatnonzero(mask)
                    low=y[ids].min()
                    k=ids[np.flatnonzero(y[ids]<=low+EPS)[0]]
                    key=mode+"_"+label
                    sm.update({key+"_min":low,key+"_k":K[k],key+"_gain":y[orig]-low})
                    for item in ("generated_changed","inventory_changed","pending_changed"):
                        sm[key+"_"+item]=int(group[k][mode][item])
                for name,x in costs.items():
                    b=top[name]
                    k=chosen[name]
                    delta=y[orig]-y[k]
                    rx,px=rank(x),pairs(x)
                    norm=np.linalg.norm(rx)*np.linalg.norm(ry)
                    valid=(px!=0)&(py!=0)
                    matched=int((px[valid]==py[valid]).sum())
                    scores.append(dict(**prefix,label=mode,method=name,improvable=int(improved),selected=K[k],
                        regret=y[k]-y.min(),gain=delta,hit=int(target[k]),
                        improved=int(delta>EPS),equal=int(abs(delta)<=EPS),worse=int(delta<-EPS),
                        tie=int(b.sum()>1),top_count=int(b.sum()),overlap=int(np.any(target&b)),
                        worst_tie=y[b].max()-y.min(),constant_score=int(not rx.any()),
                        constant_label=int(not ry.any()),rho=rx.dot(ry)/norm if norm else np.nan,
                        pairs=int(valid.sum()),agree=matched,direction=matched/valid.sum() if valid.any() else np.nan))
            states.append(sm)
            p=state["parts"]
            for j,k in enumerate(K):
                row=dict(**prefix,canonical_k=k,alias=k+3,selected_original=int(j==orig),
                        prefix_steps=t,reference_sum=sum(scene["reference_y"]),original_CFL=scene["CFL"],
                        immediate_deficit=immediate[j],class_probability=p["class_prob"][j],
                        H3=min(3,40-t),H8=min(8,40-t),H16=min(16,40-t))
                for idx,key in enumerate(("overload","shortfall","queue")):
                    row["raw_"+key]=p["raw"][k][idx]
                    row["input_"+key]=p["risk_input"][k][idx]
                for u,tag in [(k,"rep"),(k+3,"alias")]:
                    for field in ["actor","penalty","final","prob"]:
                        row[tag+"_"+field]=p[field][u]
                for mode,y in labels_by_mode.items():
                    row["L_"+mode]=y[j]
                    row["regret_"+mode]=y[j]-y.min()
                    row["optimal_"+mode]=int(best(y)[j])
                    for key in ("generated_changed","inventory_changed","pending_changed"):
                        row[mode+"_"+key]=int(group[j][mode][key])
                for name,x in costs.items():
                    row["cost_"+name]=x[j]
                    row["top_"+name]=int(top[name][j])
                    row["tie_"+name]=int(top[name].sum()>1)
                    row["pick_"+name]=int(chosen[name]==j)
                actions.append(row)
    assert len(set((r["seed"],r["t"],r["canonical_k"]) for r in actions))==len(actions)==19200
    table(OUT/"state_actions.csv",actions)
    table(OUT/"state_summary.csv",states)
    table(OUT/"state_scores.csv",scores)
    print("immediate flat",sum(s["immediate_flat"] for s in states))
    for m in MODES:
        print(m,sum(s[m+"_improvable"] for s in states))
    print("common optimum",sum(s["common_opt"] for s in states))
    return states,scores

if __name__=="__main__":
    summarize()
