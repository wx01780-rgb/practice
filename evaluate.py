"""Paired evaluation. Raw data are grouped by scenario to keep the shared inputs unique."""
import argparse,csv,json,copy,hashlib
import numpy as np
from pathlib import Path
from environment import C,T,scenario
from learning import MAP,PA,RULE,ROOT,choose,load,finish,save_json

def evaluate_seed(seed,models,stress=None):
    env,scene=scenario(seed,stress)
    scene["results"]={}
    for name,model in models.items():
        e=copy.deepcopy(env)
        trace=[e.step_record(choose(e,name,model)) for _ in range(T)]
        cfl,_=finish(trace,scene)
        scene["results"][name]=dict(CFL=cfl,trace=trace)
    return scene

def historical(rows,archive):
    base=Path("baseline/R17_reward")
    expected={}
    for fn in ("results_r17.json","additional_r17.json"):
        for key,items in json.loads((base/fn).read_bytes()).items():
            for r in items:
                k=(r["seed"],key)
                if k in expected:
                    assert expected[k]["metrics"]["CFL"]==r["metrics"]["CFL"]
                expected[k]=r
    for fn in ("paired_cfl_all.csv","cfl_r17.csv"):
        for row in csv.DictReader((base/fn).open()):
            seed=int(row.pop("seed"))
            for key,val in row.items():
                assert abs(float(val)-expected[seed,key]["metrics"]["CFL"])<1e-10
    result=[]
    for name in [*C["methods"],RULE]:
        k="PA-R17" if name==PA else name
        old=[expected[s,k] for s in rows]
        target=np.array([r["metrics"]["CFL"] for r in old])
        new=np.array([r[name]["CFL"] for r in rows.values()])
        changes=sum(list(divmod(step["k"],3))!=prev[-1] for newrow,orig in zip(rows.values(),old)
                    for step,prev in zip(newrow[name]["trace"],orig["trace"]))
        err=np.max(abs(target-new))
        result.append([name,target.mean(),new.mean(),err,changes])
        if archive or name in ("FPR","GRAR",RULE):
            assert err<1e-10 and changes==0
    return result

def evaluate(group):
    hist=group in ("history","archive")
    if hist:
        a,b=C["historical"]
        seeds=range(a,b+1)
    else:
        protocol=json.loads(Path("configs/registration.json").read_bytes())
        for path,digest in protocol["sha256"].items():
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,path
        seeds=protocol["seeds"]
        assert len(set(seeds))==len(seeds)>=100
    names=[RULE] if group=="rule" else C["methods"]+([RULE] if hist else [])
    models={k:load(k,group=="archive") if k in (MAP,PA) else None for k in names}
    stress=group if group in C["stress"] else None
    out=ROOT/group
    out.mkdir(parents=True,exist_ok=False)
    (out/"config.json").write_bytes(Path("configs/protocol.json").read_bytes())
    rows={}
    with open(out/"cfl.csv","w",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["seed",*names])
        for seed in seeds:
            scene=evaluate_seed(seed,models,stress)
            save_json(out/f"{seed}.json.gz",scene)
            writer.writerow([seed,*[scene["results"][n]["CFL"] for n in names]])
            if hist:
                rows[seed]=scene["results"]
    if hist:
        with open(out/"comparison.csv","w",newline="") as f:
            w=csv.writer(f,lineterminator="\n")
            w.writerow(["method","original","observed","max_abs_error","changed_actions"])
            w.writerows(historical(rows,group=="archive"))
    print(group,len(seeds),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("group",choices=["history","archive","main","rule",*C["stress"]])
    evaluate(parser.parse_args().group)
