"""Recalculate CFL and check flow identities from the saved (not predicted) steps."""
import csv
from itertools import combinations
import numpy as np
from .run import ROOT,read,registration,GAINS,SOURCES,REG
from environment import T,MAPS,NORMAL,C

def check_trace(s,tr,ref=False):
    assert len(tr)==T
    pending=np.zeros(10)
    inv=np.full(9,2.)
    q=0.
    beta=np.array(s["beta"])
    bg=np.array(s["bg"])
    w=np.array(s["w"])
    for t,r in enumerate(tr):
        a,b=divmod(r["k"],3)
        assert r["t"]==t and 0<=a<8
        m=NORMAL if ref else MAPS[a]
        assert r["mapping"]==m.tolist()
        cap=np.array(s["normal_caps" if ref else "caps"][t])
        assert cap.tolist()==r["cap"]
        requested=np.minimum(3,[q+s["arr"][t],*inv])
        requested[0]*=C["release"][b]
        load=bg+np.bincount(m,weights=requested*w+pending,minlength=5)
        spare=np.maximum(0,cap-bg)
        remain=pending.copy()
        for j,k in enumerate(m):
            used=min(spare[k],remain[j])
            remain[j]-=used
            spare[k]-=used
        output=np.array(r["output"])
        generated=s["g"]*(beta*output)
        pending=remain+generated
        q=q+s["arr"][t]-output[0]
        inv=inv+output[:-1]-output[1:]
        over=np.maximum(0,load-cap)
        if not ref:
            over[0]=0
        for key,value in (("remain",remain),("generated",generated),("pending",pending),
                          ("spare_after_pending",spare),("load",load),("overload",over),("inv",inv)):
            assert np.max(abs(value-r[key]))<1e-10,(s["seed"],t,key)
        assert abs(q-r["q"])<1e-10
    return np.array([r["output"][-1] for r in tr])

def verify(group):
    assert (ROOT/group/"config.json").read_bytes()==REG.read_bytes()
    with (ROOT/group/"cfl.csv").open() as f:
        rows=list(csv.DictReader(f))
    protocol=registration()
    assert len(rows)==len(list((ROOT/group).glob("*.json.gz")))==len(protocol["seeds"])
    diagnostics=[]
    for seed,row in zip(protocol["seeds"],rows,strict=True):
        assert int(row["seed"])==seed
        obj=read(group,seed)
        scenes=obj["conditions"]
        base=scenes["full"]
        reuse=read("replay",seed)["conditions"] if group!="replay" else scenes
        for cond,s in scenes.items():
            assert s["seed"]==seed and s["g"]==s["reference_g"]==GAINS[cond]
            assert all(s[k]==base[k] for k in ("caps","normal_caps","arr","w","beta","bg","degraded"))
            assert all(s[k]==reuse[cond][k] for k in s if k!="results")
            ref=check_trace(s,s["reference"],True)
            assert ref.sum()>0
            for method,item in s["results"].items():
                tr=item["trace"]
                y=check_trace(s,tr)
                gap=np.maximum(ref-y,0)
                value=100*gap.sum()/ref.sum()
                assert abs(value-item["CFL"])<1e-10 and abs(value-float(row[cond+"_"+method]))<1e-10
                assert abs(value+sum(x["reward"] for x in tr))<1e-10
                assert np.max(abs(100*gap/ref.sum()+[x["reward"] for x in tr]))<1e-10
                if group=="replay":
                    assert [r["k"] for r in tr]==obj["actions"][method]
                if group=="matched" and cond=="full" and method in SOURCES:
                    assert item==reuse[cond]["results"][method]
        if group=="replay":
            for name in SOURCES:
                for a,b in combinations(GAINS,2):
                    x,y=[scenes[k]["results"][name]["trace"] for k in (a,b)]
                    record=dict(seed=seed,source=name,contrast=a+"-"+b)
                    for key in ("generated","pending","load","spare_after_pending","output","terminal"):
                        def extract(tr):
                            if key=="terminal":
                                return np.array([[r["output"][-1]] for r in tr])
                            return np.array([r[key] for r in tr])
                        diff=np.max(abs(extract(x)-extract(y)),axis=1)>1e-10
                        record[key]=int(np.argmax(diff)) if diff.any() else -1
                    assert record["generated"]==record["pending"]==0
                    assert record["load"]==record["spare_after_pending"]==1
                    assert record["output"]!=0 and record["terminal"]!=0
                    diagnostics.append(record)
    print(group,len(rows),"paired scenes verified")
    if diagnostics:
        with (ROOT/group/"diagnostics.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(diagnostics[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(diagnostics)
        for n in SOURCES:
            for k in ("full-half","full-off","half-off"):
                subset=[r for r in diagnostics if r["source"]==n and r["contrast"]==k]
                print(n,k,{j:sum(r[j]>=0 for r in subset) for j in ("output","terminal")})
        print({k:np.mean([float(r[k]) for r in rows]) for k in rows[0] if k!="seed"})

if __name__=="__main__":
    import sys
    for group in sys.argv[1:]:
        verify(group)
