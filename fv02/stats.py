"""Recompute every estimate and all policy diagnostics from registered trajectory files."""
import json,csv
import numpy as np
from .core import ROOT,REPORT,P,C,STEPS,BASE,FB,MAP,SEQ,registered,sha,write,read,score
from .experiment import DEV,GROUPS,OLD,selection,entry

def summary(x,indices):
    q1,median,q3=np.percentile(x,[25,50,75])
    lo,hi=np.percentile(x[indices].mean(1),[2.5,97.5])
    return dict(mean=x.mean(),median=median,sd=x.std(ddof=1),q1=q1,q3=q3,lo=lo,hi=hi)

def paired(x,y,indices):
    # Positive means the first argument (target) achieved lower loss.
    a=y-x
    wins=int((a>P["tie"]).sum())
    losses=int((a<-P["tie"]).sum())
    loo=(a.sum()-a)/(len(x)-1)
    return dict(**summary(a,indices),relative_pct=100*a.mean()/y.mean() if y.mean()!=0 else "NA",
                wins=wins,ties=len(x)-wins-losses,losses=losses,win_pct=wins/len(x)*100,
                trim5=np.sort(a)[2:-2].mean(),loo_min=loo.min(),loo_max=loo.max(),
                max_gain=a.max(),max_loss=a.min())

def entropy(p):
    return float(-np.sum(p*np.log(np.maximum(p,1e-100)),axis=1).mean())

def recover(group,seeds):
    d=ROOT/group
    with (d/"cfl.csv").open() as f:
        source=list(csv.DictReader(f))
    assert [int(r["seed"]) for r in source]==seeds and len(list(d.glob("*.gz")))==40
    output={}
    actions={}
    dist={}
    extrema={}
    for seed,record in zip(seeds,source):
        s=read(d/f"{seed}.json.gz")
        assert s["seed"]==seed and s["stress"]==(group if group in P["stress"] else None)
        assert set(record)=={"seed",*s["results"]}
        ref=[r["output"][-1] for r in s["reference"]]
        assert len(ref)==40 and all(r["k"]==2 for r in s["reference"])
        for label,item in s["results"].items():
            trace=item["trace"]
            assert [t["t"] for t in trace]==list(range(40))
            value,rewards=score([t["output"][-1] for t in trace],ref)
            assert abs(value-float(record[label]))<1e-10 and abs(value-item["CFL"])<1e-10
            assert abs(sum(t["reward"] for t in trace)+value)<1e-10
            assert np.max(abs(rewards-[t["reward"] for t in trace]))<1e-10
            output.setdefault(label,[]).append(float(record[label]))
            actions.setdefault(label,[]).extend(r["k"] for r in trace)
            if "pc" in trace[0]:
                dist.setdefault(label,[]).extend([r["pc"]+r["pm"] for r in trace])
                for t in trace:
                    assert t["k"]==6*t["c"]+t["b"]
                    assert np.argmax(t["pc"])==t["c"] and np.argmax(t["pm"])==t["b"]
    logs=[]
    for name,acts in actions.items():
        freq=np.bincount(acts,minlength=24)
        assert len(acts)==1600
        row=dict(group=group,name=name,distinct=int((freq>0).sum()),mode=int(freq.argmax()),
                 modal_fraction=freq.max()/1600,**{f"k{i}":int(v) for i,v in enumerate(freq)})
        for j in ("c","m"):
            for key in ("entropy","max_state_range","mean_sd"):
                row[key+"_"+j]=""
        if name in dist:
            probs=np.array(dist[name])
            for j,p in zip(("c","m"),[probs[:,:4],probs[:,4:]]):
                assert np.max(abs(p.sum(1)-1))<1e-5
                row["entropy_"+j]=entropy(p)
                row["max_state_range_"+j]=np.ptp(p,axis=0).max()
                row["mean_sd_"+j]=p.std(axis=0).mean()
        logs.append(row)
    return {k:np.array(v) for k,v in output.items()},logs

def analyze():
    seeds=registered()
    choice=selection()
    assert json.loads((ROOT/"choice.json").read_bytes())==choice
    target=choice["selected"]
    REPORT.mkdir(parents=True,exist_ok=True)
    idx=np.random.default_rng(P["bootstrap_seed"]).integers(40,size=(P["bootstrap"],40))
    dev,actions=recover(DEV,seeds)
    write(REPORT/"development.csv",[dict(name=n,**summary(x,idx)) for n,x in dev.items()])
    diagnostics=[]
    for n in P["models"]:
        with (entry(n)/"training.csv").open() as f:
            train={int(r["steps"]):r for r in csv.DictReader(f)}
        for t in STEPS:
            key=f"{n}-{t}"
            a=next(a for a in actions if a["name"]==key)
            diagnostics.append(dict(model=n,dev_mean=dev[key].mean(),**train[t],mode=a["mode"],
                         modal_fraction=a["modal_fraction"],distinct=a["distinct"],
                         eval_entropy_c=a["entropy_c"],eval_entropy_m=a["entropy_m"],
                         prob_range_c=a["max_state_range_c"],prob_range_m=a["max_state_range_m"]))
    write(REPORT/"progress.csv",diagnostics)
    summaries,pairs,individuals=[],[],[]
    for group in GROUPS:
        data,log=recover(group,seeds)
        actions+=log
        if group=="main":
            for n in P["models"]:
                np.testing.assert_array_equal(data[n],dev[n+"-32000"])
            with open("runs/MECH01/matched/cfl.csv") as f:
                archived={int(r["seed"]):r for r in csv.DictReader(f)}
            for k,old in [(OLD,"PA-MAPPO"),("FPR","FPR"),("GRAR","GRAR")]:
                np.testing.assert_allclose(data[k],[float(archived[s]["full_"+old]) for s in seeds],rtol=0,atol=1e-10)
        for name,x in data.items():
            summaries.append(dict(group=group,model=name,role="official" if name in ("FPR","GRAR",MAP,target)
                                   else "diagnostic",**summary(x,idx)))
            if name!=target:
                pairs.append(dict(group=group,target=target,against=name,**paired(data[target],x,idx)))
        for n,b in [(FB,BASE),(FB,"Risk-Feedback"),(BASE,"Risk-Base"),(SEQ,MAP)]:
            if n!=target:
                pairs.append(dict(group=group,target=n,against=b,**paired(data[n],data[b],idx)))
        for i,seed in enumerate(seeds):
            individuals.append(dict(group=group,seed=seed,**{n:x[i] for n,x in data.items()},
                              **{"adv_"+n:x[i]-data[target][i] for n,x in data.items() if n!=target}))
    for filename,rows in [("summary",summaries),("paired",pairs),("scenarios",individuals),("actions",actions)]:
        write(REPORT/(filename+".csv"),rows)
    print("Selected",target)
    for r in summaries:
        if r["group"]=="main" or r["role"]=="official":
            print(r["group"],r["model"],round(r["mean"],5))
    for r in pairs:
        if r["group"]=="main":
            print(r["target"],r["against"],*[round(r[k],4) for k in ("mean","lo","hi","relative_pct","wins","ties","losses")])
if __name__=="__main__":
    analyze()
