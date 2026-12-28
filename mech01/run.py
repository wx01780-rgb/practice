"""Run locked experiments from the repository root using python -m mech01.run."""
import argparse,copy,csv,json,gzip
from pathlib import Path
import numpy as np
from .agent import ROOT,INPUT,GUIDE,PA,MAP,RULE,train,load,action,finish,save_json
from .audit import audit,sha
from .dynamics import scenario,C,T

REG=Path("configs/MECH01.json")
GAINS={"full":1.,"half":.5,"off":0.}
SOURCES=(PA,"GRAR")
MODELS={"map0":(MAP,0),"pa0":(PA,0),"input":(INPUT,1),"guide":(GUIDE,1)}

def registration():
    protocol=json.loads(REG.read_bytes())
    for p,digest in protocol["sha256"].items():
        if sha(p)!=digest:
            raise ValueError("Frozen file differs: "+p)
    assert protocol["seeds"]==list(range(9400001,9400101))
    return protocol

def read(group,seed):
    with gzip.open(ROOT/group/f"{seed}.json.gz") as f:
        return json.load(f)

def rollout(initial,s,name,model=None,fixed=None):
    e=copy.deepcopy(initial)
    assert e.feedback_gain==s["reference_g"]==s["g"]
    rows=[]
    for t in range(T):
        k=fixed[t] if fixed is not None else action(e,name,model)
        rows.append(e.step_record(k))
    val,_=finish(rows,s)
    return dict(CFL=val,trace=rows)

def fixed(seed,model):
    initial,full=scenario(seed,1.)
    policies={PA:model,"GRAR":None}
    source={n:rollout(initial,full,n,m) for n,m in policies.items()}
    seq={n:[r["k"] for r in result["trace"]] for n,result in source.items()}
    data={}
    for cond,g in GAINS.items():
        initial,s=scenario(seed,g)
        assert all(s[k]==full[k] for k in ("arr","w","bg","beta","caps","normal_caps","degraded"))
        results={n:rollout(initial,s,n,fixed=k) for n,k in seq.items()}
        if g==1:
            assert source==results
        data[cond]=dict(**s,results=results)
    return dict(actions=seq,conditions=data)

def policies(group):
    if group=="matched":
        return {cond:{n:(n,load(n,g) if n in (MAP,PA) else None) for n in [*C["methods"],RULE]}
                for cond,g in GAINS.items() if g!=.5}
    cross={cond:{n+"-cross":(n,load(n,1-g)) for n in (MAP,PA)}
           for cond,g in GAINS.items() if g!=.5}
    cross["full"].update({n:(n,load(n,1)) for n in (INPUT,GUIDE)})
    return cross

def evaluate(group):
    protocol=registration()
    if group=="replay":
        agents=load(PA,1)
    else:
        agents=policies(group)
    out=ROOT/group
    out.mkdir(parents=True,exist_ok=False)
    (out/"config.json").write_bytes(REG.read_bytes())
    with (out/"cfl.csv").open("w",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        for i,seed in enumerate(protocol["seeds"]):
            if group=="replay":
                data=fixed(seed,agents)
            else:
                data={"conditions":{}}
                for cond,methods in agents.items():
                    e,s=scenario(seed,GAINS[cond])
                    res={key:rollout(e,s,name,m) for key,(name,m) in methods.items()}
                    data["conditions"][cond]=dict(**s,results=res)
            save_json(out/f"{seed}.json.gz",data)
            values={cond+"_"+n:r["CFL"] for cond,scene in data["conditions"].items()
                    for n,r in scene["results"].items()}
            if i==0:
                writer.writerow(["seed",*values])
            writer.writerow([seed,*values.values()])
    print(group,"completed",len(protocol["seeds"]))

if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=[*MODELS,"replay","matched","diagnostics"])
    task=p.parse_args().task
    registration()
    if task in MODELS:
        name,g=MODELS[task]
        train(name,g)
        audit(name,g)
    else:
        evaluate(task)
