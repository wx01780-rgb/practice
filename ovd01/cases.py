"""Matched physical traces for the predeclared ranking conflicts."""
import numpy as np
from mech01.dynamics import scenario
from environment import C,score
from .core import OUT,verify,read,save_json,csvrows,table,EPS,canon
from .statistics import PHASES

def replay(seed,g,actions):
    e,s=scenario(seed,g)
    tr=[]
    for k in actions:
        m=e.mapping[k]
        prev=e.prev.copy()
        demand=np.minimum(3.,[e.q+e.arr[e.t],*e.inv])
        demand[0]*=C["release"][k%3]
        step=e.step_record(k)
        # First two jobs run before the others and on distinct nodes.
        before=np.minimum(demand[:2],np.array(step["spare_after_pending"])[m[:2]]/e.w[:2])
        factor=np.where(m[:2]==prev[:2],1.,C["migration"])
        f=np.array(step["output"])
        assert (f[:2]<=before*factor+EPS).all()
        step.update(beta_f=(f*e.beta).tolist(),previous_mapping=prev.tolist(),migration_factor=factor.tolist(),
                    pre_migration=before.tolist(),migration_loss=(before*(1-factor)).tolist(),
                    terminal=float(f[-1]))
        tr.append(step)
    y0=[r["output"][-1] for r in s["reference"]]
    val,rs=score([r["terminal"] for r in tr],y0)
    assert abs(sum(rs)+val)<EPS and s["reference_g"]==s["g"]==g
    return dict(g=g,actions=actions,CFL=val,reference_y=y0,reference_g=g,trace=tr)

def cases():
    verify()
    states=csvrows(OUT/"state_summary.csv")
    scenes={s["seed"]:s for s in read(OUT/"states.json.gz")}
    results=[]
    summary=[]
    for ph in PHASES:
        allowed=[r for r in states if r["phase"]==ph and int(r["closed_conflict"]) and int(r["closed_improvable"])]
        ordered=sorted(allowed,key=lambda r:(float(r["closed_regret"]),int(r["seed"]),int(r["t"])))
        for tag,index in [("max",-1),("median",(len(ordered)-1)//2)]:
            gain=float(ordered[index]["closed_regret"])
            row=next(r for r in ordered if float(r["closed_regret"])==gain)
            seed,t,k=(int(row[j]) for j in ("seed","t","closed_best_k"))
            env=scenes[seed]
            orig=[r["original_k"] for r in env["states"]]
            label=next(r for r in read(OUT/"labels"/f"{seed}.json.gz")["labels"][t] if r["k"]==k)
            alt=orig[:t]+label["closed"]["actions"]
            paths={name:replay(seed,g,seq) for name,g,seq in
                   [("original",1,orig),("alternative",1,alt),("off_original",0,orig),("off_alternative",0,alt)]}
            x,y,u,v=paths.values()
            assert abs(x["CFL"]-env["CFL"])<EPS and abs(y["CFL"]-label["closed"]["CFL"])<EPS
            assert x["reference_y"]==y["reference_y"] and u["reference_y"]==v["reference_y"]
            assert x["trace"][:t]==y["trace"][:t] and u["trace"][:t]==v["trace"][:t]
            info=dict(phase=ph,case=tag,pool=len(allowed),seed=seed,t=t,original=orig[t],
                      canonical=canon(orig[t]),alternative=k,CFL=x["CFL"],alternative_CFL=y["CFL"],gain=gain,
                      off_original=u["CFL"],off_alternative=v["CFL"],off_gain=u["CFL"]-v["CFL"])
            for key in ("load","migration_loss","generated","pending","inv","terminal"):
                info["first_"+key]=next((j for j in range(t,40)
                    if np.max(abs(np.subtract(x["trace"][j][key],y["trace"][j][key])))>EPS),-1)
            results.append(dict(**info,paths=paths,beta=env["beta"],w=env["w"],bg=env["bg"],arr=env["arr"]))
            summary.append(info)
    table(OUT/"cases.csv",summary)
    save_json(OUT/"case_traces.json.gz",results)
if __name__=="__main__":
    cases()
