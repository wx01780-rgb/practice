"""Keep FV01 joint PPO; split the observation and logit switches."""
import os,json,csv
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from learning import PA, MAP, RULE, networks, policy, finish, save_json, choose as frozen_choose
from environment import C, T, N
from .dynamics import scenario

ROOT=Path(os.environ.get("MECH_OUTPUT","runs/MECH01"))
INPUT="Input-only"
GUIDE="Guide-only"
SWITCH={MAP:(False,False), INPUT:(True,False), GUIDE:(False,True), PA:(True,True)}


def location(name,g):
    if g==1 and name in (MAP,PA):
        return Path("runs/FV01")/name
    return ROOT/"models"/(name+"-g"+str(int(g)))


def load(name,g):
    models=networks()[:2]
    states=torch.load(location(name,g)/"actors.pt",map_location="cpu",weights_only=True)
    for m,w in zip(models,states,strict=True):
        m.load_state_dict(w)
        m.eval()
    return models


def observe(e,name):
    use_input,guide=SWITCH[name]
    raw,risk=e.features(use_input or guide)
    # Independent predictor output, rounded to the same precision as FV01.
    r=torch.tensor(risk,dtype=torch.float32)
    if not use_input:
        raw[-3*N:]=0.
    return torch.from_numpy(raw),r


def logits(model,z,r,name):
    base=policy(model,z,False)
    if SWITCH[name][1]:
        return base-C["guide"]*(r @ z.new_tensor(C["risk"]))
    return base


@torch.no_grad()
def action(e,name,model=None):
    if name not in SWITCH:
        return frozen_choose(e,name)
    z,r=observe(e,name)
    return int(logits(model,z,r,name).argmax())


def train(name,g):
    if (name,g) not in [(MAP,0),(PA,0),(INPUT,1),(GUIDE,1)]:
        raise ValueError("Only new models may be trained here")
    out=location(name,g)
    out.mkdir(parents=True,exist_ok=False)
    (out/"config.json").write_text(json.dumps(dict(protocol=C,g=g,variant=name,
        risk_input=SWITCH[name][0],guidance=SWITCH[name][1]),indent=2))
    torch.manual_seed(C["seed"])
    rng=np.random.default_rng(C["seed"])
    model=networks()
    v=model[-1]
    params=[p for m in model for p in m.parameters()]
    opt=torch.optim.Adam(params,lr=C["lr"])
    def dist(z,r):
        return Categorical(logits=logits(model,z,r,name))
    with open(out/"log.csv","w",newline="") as file:
        log=csv.writer(file,lineterminator="\n")
        log.writerow(["batch","episode","seed","CFL","return"])
        for batch in range(1,C["batches"]+1):
            risks=[]
            X,acts,logs,adv,rets=[],[],[],[],[]
            for ep in range(C["episodes"]):
                seed=int(rng.integers(C["scenario_limit"]))
                e,scene=scenario(seed,g)
                vals,trace=[],[]
                with torch.no_grad():
                    for t in range(T):
                        z,r=observe(e,name)
                        risks.append(r)
                        X.append(z)
                        d=dist(z,r)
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
            risk_batch=torch.stack(risks)
            x,a,lp=map(torch.stack,(X,acts,logs))
            ad=torch.tensor(adv,dtype=torch.float32)
            ad=(ad-ad.mean())/(ad.std()+1e-8)
            rt=torch.tensor(rets,dtype=torch.float32)
            assert torch.allclose(dist(x,risk_batch).log_prob(a),lp,atol=1e-5)
            for _ in range(C["epochs"]):
                d=dist(x,risk_batch)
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
