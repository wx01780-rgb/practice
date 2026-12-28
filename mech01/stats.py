"""All contrasts use a common bootstrap index matrix over scenario rows."""
import os,csv
import numpy as np
from pathlib import Path
from .run import ROOT,PA,MAP,RULE,INPUT,GUIDE,registration
from .dynamics import C

OUT=Path(os.environ.get("MECH_REPORTS","reports/MECH01"))
def table(name,rows):
    with (OUT/name).open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

def get(group,seeds):
    with (ROOT/group/"cfl.csv").open() as f:
        rows=list(csv.DictReader(f))
    assert [int(r.pop("seed")) for r in rows]==seeds
    return {k:np.array([float(r[k]) for r in rows]) for k in rows[0]}

def analyze(complete=True):
    OUT.mkdir(parents=True,exist_ok=True)
    reg=registration()
    seeds=reg["seeds"]
    tol=reg["tolerance"]
    indices=np.random.default_rng(reg["bootstrap_seed"]).integers(len(seeds),
        size=(reg["bootstrap_replicates"],len(seeds)))
    replay=get("replay",seeds)
    data=get("matched",seeds)
    if complete:
        data.update(get("diagnostics",seeds))
    def summary(x):
        lo,hi=np.percentile(x[indices].mean(1),[2.5,97.5])
        q1,median,q3=np.percentile(x,[25,50,75])
        return dict(mean=x.mean(),median=median,sd=x.std(ddof=1),q1=q1,q3=q3,lo=lo,hi=hi)
    summaries=[]
    contrasts=[]
    details=[dict(seed=s) for s in seeds]
    def contrast(key,x):
        pos=int((x>tol).sum())
        neg=int((x<-tol).sum())
        loo=(x.sum()-x)/(len(x)-1)
        contrasts.append(dict(contrast=key,**summary(x),positive=pos,tied=len(x)-pos-neg,
                              negative=neg,trim5=np.sort(x)[5:-5].mean(),
                              loo_min=loo.min(),loo_max=loo.max()))
        for row,value in zip(details,x,strict=True):
            row[key]=value
    for group,cols in (("replay",replay),("policy",data)):
        for key,x in cols.items():
            summaries.append(dict(group=group,series=key,n=len(seeds),**summary(x)))
    for name in [PA,"GRAR"]:
        for a,b in (("full","off"),("full","half"),("half","off")):
            contrast(f"fixed_{name}_{a}-{b}",replay[a+"_"+name]-replay[b+"_"+name])
    for method in C["methods"]+[RULE]:
        contrast("matched_full-off_"+method,data["full_"+method]-data["off_"+method])
        if method!=PA:
            advantages=[]
            for cond in ("full","off"):
                prefix=cond+"_"
                adv=data[prefix+method]-data[prefix+PA]
                contrast("adv_"+prefix+method,adv)
                advantages.append(adv)
            contrast("interaction_"+method,advantages[0]-advantages[1])
    if complete:
        for method in (MAP,PA):
            for cond in ("full","off"):
                k=cond+"_"+method
                contrast("cross-minus-matched_"+k,data[k+"-cross"]-data[k])
            for g in (0,1):
                a="full_"+method+("-cross" if g==0 else "")
                b="off_"+method+("-cross" if g==1 else "")
                contrast(f"train{g}_full-off_{method}",data[a]-data[b])
        m,i,h,p=[data["full_"+n] for n in (MAP,INPUT,GUIDE,PA)]
        for key,x in [("input_without_guide",m-i),("input_with_guide",h-p),
                      ("guide_without_input",m-h),("guide_with_input",i-p),
                      ("input_marginal",((m-i)+(h-p))/2),("guide_marginal",((m-h)+(i-p))/2),
                      ("combined",m-p),("superadditivity",i+h-m-p)]:
            contrast(key,x)
    table("summary.csv",summaries)
    table("contrasts.csv",contrasts)
    table("scenario_effects.csv",details)
    for r in summaries:
        print(r["series"],"%.4f"%r["mean"])
    for r in contrasts:
        print(r["contrast"],"%.4f [%.4f, %.4f]"%(r["mean"],r["lo"],r["hi"]),
              r["positive"],r["tied"],r["negative"])
if __name__=="__main__":
    import sys
    analyze("--matched-only" not in sys.argv)
