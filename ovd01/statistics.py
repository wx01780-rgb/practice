"""Scene-level estimates. All paired contrasts resample the same 40 scenario rows."""
import numpy as np
from .core import verify,OUT,csvrows,table,P,EPS,phase
from .analysis import METHODS,MODES,SETS
PHASES=list(dict.fromkeys(phase(t) for t in range(40)))
METRICS=["regret","gain","hit","tie","overlap","worst_tie","rho","direction"]
COUNTS=["improved","equal","worse","constant_score","constant_label","agree","pairs"]

def safe_div(a,b):
    return np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=b>0)

def scene_means(x):
    return safe_div(np.nansum(x,axis=1),np.isfinite(x).sum(axis=1))

def interval(x,weights):
    # Each seed, including ones without valid observations, retains its resampling identity.
    valid=np.isfinite(x)
    boot=safe_div(weights @ np.nan_to_num(x),weights @ valid.astype(float))
    return np.nanmean(x,axis=0),*np.nanpercentile(boot,[2.5,97.5],axis=0)

def contrast_list():
    pairs=[("full",m) for m in METHODS if m!="full"]
    pairs.extend([("risk","mix3"),("actor","risk")])
    for k in ("mix","gap"):
        pairs.extend([(k+"3",k+"8"),(k+"3",k+"16"),(k+"8",k+"16"),(k+"8","pa_"+k+"8")])
    pairs.extend([("mix"+str(h),"gap"+str(h)) for h in (3,8,16)])
    pairs.extend([("gap8","gap8u"),("pa_gap8","pa_gap8u"),("pa_mix8","pa_gap8"),("gap8u","pa_gap8u")])
    return pairs

def summarize():
    seeds=verify()
    states=csvrows(OUT/"state_summary.csv")
    raw=csvrows(OUT/"state_scores.csv")
    assert len(raw)==len(seeds)*40*len(MODES)*len(METHODS)
    rng=np.random.default_rng(P["bootstrap_seed"])
    draw=rng.integers(len(seeds),size=(P["replicates"],len(seeds)))
    weights=np.array([np.bincount(row,minlength=len(seeds)) for row in draw],float)
    summary,contrasts,groups,byseed,phases=[],[],[],[],[]
    for label in MODES:
        data={k:[] for k in METHODS}
        for row in raw:
            if row["label"]==label:
                data[row["method"]].append(row)
        for n,rows in data.items():
            assert all((r["seed"],r["t"])==(s["seed"],s["t"]) for r,s in zip(rows,states,strict=True))
        for ph in ["all",*PHASES]:
            where=np.array([ph=="all" or s["phase"]==ph for s in states])
            improved=np.array([s[label+"_improvable"]=="1" for s in states])
            selected=[s for s,b in zip(states,where&improved) if b]
            phaseinfo=dict(label=label,phase=ph,n=int(where.sum()),improvable=len(selected),
                risk_conflicts=sum(int(s[label+"_conflict"]) for s in selected),
                no_common_opt=sum(int(not int(s["common_opt"])) for s,b in zip(states,where) if b))
            for k in ("actor_miss","risk_miss","joint_miss","combination"):
                phaseinfo[k]=sum(s[label+"_category"]==k for s in selected)
            for k in SETS:
                gains=np.array([float(s[label+"_"+k+"_gain"]) for s in selected])
                phaseinfo[k+"_positive"]=int((gains>EPS).sum())
                phaseinfo[k+"_gain_mean"]=gains.mean()
                phaseinfo[k+"_best_mean"]=np.mean([float(s[label+"_"+k+"_min"]) for s in selected])
                for field in ("inventory_changed","generated_changed","pending_changed"):
                    phaseinfo[k+"_"+field]=sum(int(s[label+"_"+k+"_"+field]) for s in selected)
            phases.append(phaseinfo)
            for subset,mask in [("all",where),("improvable",where&improved)]:
                prefix=dict(label=label,phase=ph,subset=subset)
                avg={}
                for n,items in data.items():
                    included=[r for r,b in zip(items,mask) if b]
                    x=np.full((len(states),len(METRICS)),np.nan)
                    x[mask]=np.array([[float(r[k]) for k in METRICS] for r in included])
                    means=scene_means(x.reshape(40,40,-1))
                    avg[n]=means[:,0]
                    values=interval(means,weights)
                    row=dict(**prefix,method=n,n=len(included),scenes=int(np.isfinite(means[:,0]).sum()))
                    for i,k in enumerate(METRICS):
                        row[k],row[k+"_lo"],row[k+"_hi"]=[z[i] for z in values]
                    for k in COUNTS:
                        row[k]=sum(int(r[k]) for r in included)
                    row["rho_valid"]=int(np.isfinite(x[:,6]).sum())
                    row["direction_valid"]=int(np.isfinite(x[:,7]).sum())
                    row["max_regret"]=np.nanmax(x[:,0])
                    row["max_tied_regret"]=np.nanmax(x[:,5])
                    row["tied_states"]=int(np.nansum(x[:,3]))
                    row["hits"]=int(np.nansum(x[:,2]))
                    row["pooled_direction"]=row["agree"]/row["pairs"] if row["pairs"] else np.nan
                    summary.append(row)
                    if ph=="all":
                        for seed,nums in zip(seeds,means):
                            byseed.append(dict(**prefix,method=n,seed=seed,**dict(zip(METRICS,nums))))
                ab=contrast_list()
                delta=np.column_stack([avg[a]-avg[b] for a,b in ab])
                means,lo,hi=interval(delta,weights)
                for j,(a,b) in enumerate(ab):
                    r=delta[:,j]
                    contrasts.append(dict(**prefix,baseline=a,alternative=b,reduction=means[j],
                        lo=lo[j],hi=hi[j],scenes=int(np.isfinite(r).sum()),
                        positive=int((r>EPS).sum()),tied=int((abs(r)<=EPS).sum()),negative=int((r<-EPS).sum())))
    table(OUT/"phase_summary.csv",phases)
    table(OUT/"ranking.csv",summary)
    table(OUT/"paired.csv",contrasts)
    table(OUT/"by_scene.csv",byseed)
    for r in summary:
        if r["phase"]=="all" and r["label"]=="closed":
            print(r["subset"],r["method"],*[round(r[k],4) for k in ["regret","hit","tie","rho","direction"]],
                  r["improved"],r["equal"],r["worse"])
    for r in contrasts:
        if r["phase"]=="all" and r["subset"]=="all":
            print(r["label"],r["baseline"],r["alternative"],*[round(r[k],5) for k in ["reduction","lo","hi"]])

if __name__=="__main__":
    summarize()
