"""Freeze the study inputs, evaluate trajectories and enforce the registered choice."""
import csv,json,sys,copy
from pathlib import Path
import numpy as np
import torch
from learning import load,PA
from .core import (ROOT,PROTO,REG,P,C,STEPS,MAP,SEQ,BASE,FB,CANON,registered,training_seeds,
                   sha,save_json,write,read,scenario,choose,finish,score)
from .train import entry,model
from .policy import decision,details,risk

DEV="development"
GROUPS=["main",*P["stress"]]
OLD="FV01-PA"
SOURCES=["environment.py","learning.py","mech01/dynamics.py","configs/protocol.json",
         "configs/MECH01.json","configs/registration.json","requirements.txt",
         "runs/MECH01/matched/cfl.csv","runs/FV01/PA-MAPPO/actors.pt","docs/FV02_TASKBOOK.md",
         str(PROTO.as_posix()),str(REG.as_posix()),"tests/test_fv02.py","tests/test_fv02_gate.py",
         *["fv02/"+x+".py" for x in ("__init__","core","policy","train","experiment")]]

def json_new(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf8",newline="\n") as f:
        json.dump(obj,f,indent=2)
        f.write("\n")

def verify_training(name):
    d=entry(name)
    cfg=json.loads((d/"config.json").read_bytes())
    assert cfg["protocol"]==P and cfg["hyperparameters"]==C and cfg["model"]==name
    assert cfg["registration"]==sha(REG) and cfg["parameters"]==[9220,6979,8321]
    assert cfg["scenario_order"]==training_seeds()
    with (d/"training.csv").open() as f:
        log=list(csv.DictReader(f))
    assert len(log)==200 and np.isfinite(np.array([list(x.values()) for x in log],float)).all()
    assert all(float(log[-1][k])>0 for k in ("delta_c","delta_m","delta_v","unclipped_norm"))
    with (d/"episodes.csv").open() as f:
        episodes=list(csv.DictReader(f))
    assert [int(row["seed"]) for row in episodes]==training_seeds()
    for t in STEPS:
        model(name,t)
    for i in range(10,201,10):
        block=read(d/f"{i}.json.gz")
        assert len(block)==40
        for j,obj in enumerate(block):
            r=episodes[4*(i-10)+j]
            assert obj["seed"]==int(r["seed"])
            trace=obj["trace"]
            rewards=[x["reward"] for x in trace]
            value,rs=finish(trace,obj)
            assert abs(value-float(r["CFL"]))<1e-10 and abs(value+float(r["reward"]))<1e-10
            assert abs(value-obj["CFL"])<1e-10 and rs==rewards
            assert all(x["k"]==6*x["c"]+x["b"] for x in trace)
    print(name,"800 training episodes verified",flush=True)

def freeze():
    registered()
    for name in P["models"]:
        verify_training(name)
    manifest=dict(files={p:sha(p) for p in SOURCES},
        weights={n:{str(t):sha(entry(n)/f"{t}.pt") for t in STEPS} for n in P["models"]})
    json_new(ROOT/"freeze.json",manifest)

def verify():
    registered()
    lock=json.loads((ROOT/"freeze.json").read_bytes())
    assert lock["files"]=={p:sha(p) for p in SOURCES}
    assert lock["weights"]=={n:{str(t):sha(entry(n)/f"{t}.pt") for t in STEPS} for n in P["models"]}
    return lock

def methods(dev):
    if dev:
        return {**{f"{n}-{t}":(n,model(n,t)) for n in P["models"] for t in STEPS},
                **{f"constant-{k}":("fixed",int(k)) for k in CANON}}
    return {"FPR":("FPR",None),"GRAR":("GRAR",None),
            **{n:(n,model(n,32000)) for n in P["models"]},
            "Risk-Base":("risk",BASE),"Risk-Feedback":("risk",FB),OLD:(OLD,load(PA))}

def rollout(e,s,name,net):
    last=1.
    trace=[]
    for t in range(40):
        extra={}
        if name in P["models"]:
            k,pack,pc,pm=decision(e,last,net,name)
            extra=details(pack,pc,pm)
        elif name=="fixed":
            k=net
        elif name=="risk":
            k=int(CANON[risk(e,net).argmin()])
        elif name==OLD:
            k=choose(e,PA,net)
        else:
            k=choose(e,name)
        trace.append(dict(**e.step_record(k),**extra))
        last=C["release"][k%3]
    value,_=finish(trace,s)
    return dict(CFL=value,trace=trace)

def selection():
    lock=verify()
    with (ROOT/DEV/"cfl.csv").open() as f:
        rows=list(csv.DictReader(f))
    assert [int(r["seed"]) for r in rows]==registered()
    means={n:float(np.mean([float(r[n+"-32000"]) for r in rows])) for n in [BASE,FB]}
    selected=min(means,key=means.get)
    return dict(selected=selected,means=means,weights=lock["weights"][selected]["32000"],
                freeze=sha(ROOT/"freeze.json"),development=sha(ROOT/DEV/"cfl.csv"),
                config=sha(PROTO),registration=sha(REG))

def evaluate(group):
    verify()
    assert group in [DEV,*GROUPS]
    if group!=DEV:
        assert json.loads((ROOT/"choice.json").read_bytes())==selection()
    engines=methods(group==DEV)
    out=ROOT/group
    out.mkdir(parents=True,exist_ok=False)
    json_new(out/"config.json",dict(group=group,freeze=sha(ROOT/"freeze.json"),protocol=P,
        choice=None if group==DEV else selection()))
    rows=[]
    for seed in registered():
        e,s=scenario(seed,group if group in P["stress"] else None)
        res={label:rollout(copy.deepcopy(e),s,n,net) for label,(n,net) in engines.items()}
        save_json(out/f"{seed}.json.gz",dict(**s,results=res))
        rows.append(dict(seed=seed,**{k:v["CFL"] for k,v in res.items()}))
    write(out/"cfl.csv",rows)
    print(group,len(rows),"scenarios",flush=True)

if __name__=="__main__":
    op=sys.argv[1]
    if op=="freeze":
        freeze()
    elif op=="select":
        json_new(ROOT/"choice.json",selection())
    else:
        evaluate(op)
