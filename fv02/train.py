"""Train one model once from the fixed seed and store complete PPO rollouts."""
import sys,csv,json
import numpy as np
import torch
from .core import (C,P,ROOT,REG,PROTO,STEPS,registered,training_seeds,scenario,actors,
                   global_state,update,finish,save_json,sha,read,write)
from .policy import decision,details

def entry(name):
    return ROOT/"training"/name

def fit(name):
    registered()
    assert name in P["models"]
    out=entry(name)
    out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(42)
    nets=actors()
    params=[p for m in nets for p in m.parameters()]
    initial=[torch.cat([p.detach().flatten() for p in m.parameters()]) for m in nets]
    opt=torch.optim.Adam(params,lr=C["lr"])
    seeds=training_seeds()
    (out/"config.json").write_text(json.dumps(dict(model=name,protocol=P,hyperparameters=C,
        registration=sha(REG),parameters=[v.numel() for v in initial],scenario_order=seeds),indent=2))
    block=[]
    with (out/"training.csv").open("w",newline="") as file,(out/"episodes.csv").open("w",newline="") as epfile:
        epwriter=csv.writer(epfile,lineterminator="\n")
        epwriter.writerow(["batch","episode","seed","CFL","reward"])
        for batch in range(1,P["batches"]+1):
            rows=[]
            values=[]
            for j in range(4):
                seed=seeds[(batch-1)*4+j]
                e,s=scenario(seed)
                trace,buffer,vs=[],[],[]
                last=1.
                with torch.no_grad():
                    for _ in range(40):
                        state=torch.from_numpy(global_state(e,last))
                        val=nets[2](state).item()
                        k,pack,pc,pm=decision(e,last,nets[:2],name,True)
                        trace.append(dict(**e.step_record(k),**details(pack,pc,pm),state=state.tolist(),v=val))
                        last=C["release"][k%3]
                        buffer.append((*pack[:4],state,*pack[4:]))
                        vs.append(val)
                value,rs=finish(trace,s)
                values.append(value)
                gae=0.
                returns=[]
                for t in reversed(range(40)):
                    delta=rs[t]+(vs[t+1] if t<39 else 0.)-vs[t]
                    gae=delta+C["lambda"]*gae
                    returns.append((torch.tensor(gae),torch.tensor(gae+vs[t])))
                rows.extend((*step,*target) for step,target in zip(buffer,reversed(returns),strict=True))
                epwriter.writerow([batch,j,seed,value,sum(rs)])
                block.append(dict(**s,batch=batch,episode=j,trace=trace,CFL=value))
            metrics=update(nets,opt,rows)
            change=[float((torch.cat([p.detach().flatten() for p in m.parameters()])-orig).norm())
                    for m,orig in zip(nets,initial)]
            steps=batch*160
            log=dict(steps=steps,CFL=np.mean(values),**metrics,delta_c=change[0],delta_m=change[1],delta_v=change[2])
            if batch==1:
                writer=csv.DictWriter(file,fieldnames=list(log),lineterminator="\n")
                writer.writeheader()
            writer.writerow(log)
            if batch%10==0:
                file.flush()
                epfile.flush()
                save_json(out/f"{batch}.json.gz",block)
                block=[]
                print(name,steps,flush=True)
            if steps in STEPS:
                torch.save(dict(model=name,steps=steps,states=[m.state_dict() for m in nets],
                                optimizer=opt.state_dict(),rng=torch.get_rng_state(),protocol=sha(PROTO)),
                           out/f"{steps}.pt")

def model(name,steps):
    ck=torch.load(entry(name)/f"{steps}.pt",weights_only=True,map_location="cpu")
    assert ck["steps"]==steps and ck["model"]==name and ck["protocol"]==sha(PROTO)
    modules=actors()[:2]
    for m,w in zip(modules,ck["states"][:2],strict=True):
        m.load_state_dict(w)
        m.eval()
    return modules

if __name__=="__main__":
    fit(sys.argv[1])
