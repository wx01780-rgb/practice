"""Same joint PPO and same initialized networks for both experimental labels."""
import os, json, gzip, csv
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from environment import C, A, B, T, N, scenario, Env, score

torch.set_num_threads(1)
ROOT=Path("runs")/os.getenv("EXPERIMENT","FV01")
PA="PA-MAPPO"
MAP="MAPPO"
RULE="Risk-rule"

def networks():
    n=len(Env(0).features(False)[0])
    h=C["hidden"]
    return [nn.Sequential(nn.Linear(n,h),nn.Tanh(),nn.Linear(h,h),nn.Tanh(),nn.Linear(h,o))
            for o in (A,B,1)]

def policy(model,z,pa):
    ac,am=model[:2]
    logits=(ac(z).unsqueeze(-1)+am(z).unsqueeze(-2)).flatten(-2)
    if pa:
        risk=z[..., -N*3:].reshape(*z.shape[:-1],N,3)@z.new_tensor(C["risk"])
        logits=logits-C["guide"]*risk
    return logits

def load(name,archive=False):
    path=(Path("baseline/R17_reward")/("MAPPO_R17.pt" if name==MAP else "PA_R17.pt")
          if archive else ROOT/name/"actors.pt")
    models=networks()[:2]
    for model,state in zip(models,torch.load(path,weights_only=True,map_location="cpu"),strict=True):
        model.load_state_dict(state)
        model.eval()
    return models

@torch.no_grad()
def choose(env,name,model=None):
    if name=="FPR":
        a,b=C["reference"]
        return a*B+b
    if name=="GRAR":
        *_,f,o=env.predict()
        return max(range(N),key=lambda k:(f[k,0],-o[k].sum()))
    if name==RULE:
        return int((env.features(True)[1]@np.array(C["risk"])).argmin())
    if name not in (PA,MAP):
        raise ValueError(name)
    z=torch.from_numpy(env.features(name==PA)[0])
    return int(policy(model,z,name==PA).argmax())

def save_json(path,record):
    with gzip.GzipFile(str(path),"wb",mtime=0,compresslevel=5) as file:
        file.write(json.dumps(record,separators=(",",":"),allow_nan=False).encode())

def finish(trace,scene):
    y=[r["output"][-1] for r in trace]
    y0=[r["output"][-1] for r in scene["reference"]]
    cfl,rs=score(y,y0)
    assert len(trace)==T and abs(sum(rs)+cfl)<1e-10
    for row,r in zip(trace,rs):
        row["reward"]=float(r)
    return float(cfl),rs.tolist()

def train(name):
    pa=name==PA
    out=ROOT/name
    out.mkdir(parents=True,exist_ok=False)
    (out/"config.json").write_bytes(Path("configs/protocol.json").read_bytes())
    torch.manual_seed(C["seed"])
    rng=np.random.default_rng(C["seed"])
    model=networks()
    v=model[-1]
    params=[p for m in model for p in m.parameters()]
    opt=torch.optim.Adam(params,lr=C["lr"])
    def dist(z):
        return Categorical(logits=policy(model,z,pa))
    with open(out/"log.csv","w",newline="") as file:
        log=csv.writer(file,lineterminator="\n")
        log.writerow(["batch","episode","seed","CFL","return"])
        for batch in range(1,C["batches"]+1):
            X,acts,logs,adv,rets=[],[],[],[],[]
            for ep in range(C["episodes"]):
                seed=int(rng.integers(C["scenario_limit"]))
                e,scene=scenario(seed)
                vals,trace=[],[]
                with torch.no_grad():
                    for t in range(T):
                        z=torch.from_numpy(e.features(pa)[0])
                        X.append(z)
                        d=dist(z)
                        a=d.sample()
                        acts.append(a)
                        logs.append(d.log_prob(a))
                        vals.append(v(z).item())
                        trace.append(dict(**e.step_record(int(a)),logp=logs[-1].item(),value=vals[-1]))
                cfl,rs=finish(trace,scene)
                save_json(out/f"episode-{batch:02}-{ep}.json.gz",dict(**scene,trace=trace,CFL=cfl))
                log.writerow([batch,ep,seed,cfl,sum(rs)])
                gae=0.
                ar=[]
                for t in reversed(range(T)):
                    nv=vals[t+1] if t+1<T else 0.
                    delta=rs[t]+C["gamma"]*nv-vals[t]
                    gae=delta+C["gamma"]*C["lambda"]*gae
                    ar.append(gae)
                ar.reverse()
                adv.extend(ar)
                rets.extend(np.asarray(ar)+np.asarray(vals))
            x,a,lp=map(torch.stack,(X,acts,logs))
            ad=torch.tensor(adv,dtype=torch.float32)
            ad=(ad-ad.mean())/(ad.std()+1e-8)
            rt=torch.tensor(rets,dtype=torch.float32)
            assert torch.allclose(dist(x).log_prob(a),lp,atol=1e-5)
            for _ in range(C["epochs"]):
                d=dist(x)
                ratio=(d.log_prob(a)-lp).exp()
                clipped=ratio.clamp(1-C["clip"],1+C["clip"])
                loss=(-torch.minimum(ratio*ad,clipped*ad).mean()
                      +C["value"]*(v(x).squeeze()-rt).square().mean()-C["entropy"]*d.entropy().mean())
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params,C["grad"])
                opt.step()
            file.flush()
            torch.save(dict(batch=batch,models=[m.state_dict() for m in model],opt=opt.state_dict(),
                            torch=torch.get_rng_state(),rng=rng.bit_generator.state),out/"checkpoint.tmp")
            (out/"checkpoint.tmp").replace(out/"checkpoint.pt")
            print(name,batch,flush=True)
    torch.save([m.state_dict() for m in model[:2]],out/"actors.pt")
