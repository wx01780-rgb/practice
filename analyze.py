"""Regenerate every statistic and chart from compressed step records."""
import hashlib,json,csv,gzip,os
from pathlib import Path
from collections import Counter
import numpy as np
from environment import C,T
from learning import MAP,PA,ROOT,RULE
from plots import charts

OUT=Path(os.environ.get("REPORTS","reports/FV01"))
reg=json.loads(Path("configs/registration.json").read_bytes())
seeds=reg["seeds"]
methods=C["methods"]
sample=np.random.default_rng(C["resampling_seed"]).integers(len(seeds),size=(C["bootstrap"],len(seeds)))

def read(p):
    with gzip.open(p,"rt",encoding="utf8") as f:
        return json.load(f)

def cfl(scene,trace):
    ref=scene["reference"]
    assert len(trace)==len(ref)==T
    den=sum(x["output"][-1] for x in ref)
    assert den>0
    gaps=[]
    inventory=C["initial"]*9
    for i,(actual,base) in enumerate(zip(trace,ref)):
        assert actual["t"]==base["t"]==i
        remaining=actual["q"]+sum(actual["inv"])
        assert abs(inventory+scene["arr"][i]-actual["output"][-1]-remaining)<1e-8
        inventory=remaining
        gap=max(0.,base["output"][-1]-actual["output"][-1])
        assert abs(actual["reward"]+100*gap/den)<1e-10
        gaps.append(gap)
    value=100*sum(gaps)/den
    assert abs(value+sum(x["reward"] for x in trace))<1e-10
    return value

def table(name,cols,rows):
    with (OUT/name).open("w",newline="",encoding="utf8") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(cols)
        w.writerows(rows)

def training():
    curves={}
    for name in (MAP,PA):
        p=ROOT/name
        with open(p/"log.csv") as f:
            log=list(csv.DictReader(f))
        values=[]
        for i,l in enumerate(log):
            obj=read(p/f'episode-{int(l["batch"]):02}-{l["episode"]}.json.gz')
            assert obj["seed"]==int(l["seed"])
            v=cfl(obj,obj["trace"])
            assert abs(v-float(l["CFL"]))<1e-10 and abs(v+float(l["return"]))<1e-10
            values.append(v)
        ids=[l["seed"] for l in log]
        if name==MAP:
            train_ids=ids
        assert ids==train_ids and not set(map(int,ids)).intersection(seeds)
        curves[name]=np.array(values).reshape(C["batches"],C["episodes"]).mean(1)
    table("training.csv",["batch",MAP,PA],([i+1,a,b] for i,(a,b) in enumerate(zip(*curves.values()))))
    return curves

def load_group(group):
    p=ROOT/group
    names=[RULE] if group=="rule" else methods
    data=[]
    with open(p/"cfl.csv") as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==len(seeds)==len(list(p.glob("*.json.gz")))
    for seed,row in zip(seeds,rows):
        obj=read(p/f"{seed}.json.gz")
        assert obj["seed"]==seed==int(row["seed"])
        assert obj["stress"]==(group if group in C["stress"] else None)
        assert list(obj["results"])==names
        if group=="rule":
            main=read(ROOT/"main"/f"{seed}.json.gz")
            assert all(obj[k]==main[k] for k in main if k!="results")
        values=[]
        for n,record in obj["results"].items():
            value=cfl(obj,record["trace"])
            assert abs(value-record["CFL"])<1e-10 and abs(value-float(row[n]))<1e-10
            values.append(value)
        data.append(values)
    return np.array(data)

def ci(x):
    return np.quantile(x[sample].mean(1),[.025,.975])

def analyze():
    OUT.mkdir(parents=True,exist_ok=True)
    curves=training()
    summary,pairs=[],[]
    for group in ("main",*C["stress"]):
        data=load_group(group)
        labels=methods.copy()
        if group=="main":
            data=np.c_[data,load_group("rule")]
            labels.append(RULE)
            original=data
        diffs={}
        for label,col in zip(labels,data.T):
            q1,median,q3=np.percentile(col,[25,50,75])
            summary.append([group,label,len(col),col.mean(),median,col.std(ddof=1),q1,q3,*ci(col)])
            if label==PA:
                continue
            delta=data[:,3]-col
            diffs[label]=delta
            win=int((delta<-C["tie"]).sum())
            loss=int((delta>C["tie"]).sum())
            pairs.append([group,label,delta.mean(),np.median(delta),*ci(delta),win,len(col)-win-loss,loss])
        table(group+"_paired.csv",["seed",*labels,*["PA_minus_"+n for n in diffs]],
              np.c_[seeds,data,*diffs.values()])
        if group=="main":
            primary={k:v for k,v in diffs.items() if k!=RULE}
    table("summary.csv",["condition","method","n","mean","median","sample_sd","q1","q3","lo95","hi95"],summary)
    table("paired.csv",["condition","comparator","mean_delta","median_delta","lo95","hi95","wins","ties","losses"],pairs)
    charts(OUT,curves,original[:,:4],primary,methods)
    print("Verified 200 training episodes and 1700 paired or diagnostic episodes.")
    for row in summary[:5]+pairs[:4]:
        print(*row)
    d=primary["GRAR"]
    for mask in (d<-1e-10,d>1e-10):
        print("GRAR subset",mask.sum(),d[mask].mean())
    for i in (d.argmin(),d.argmax()):
        print("extreme",seeds[i],d[i],original[i])
    for name in (MAP,PA):
        print(name,Counter(t["k"] for s in seeds for t in read(ROOT/"main"/f"{s}.json.gz")["results"][name]["trace"]))
if __name__=="__main__":
    analyze()
