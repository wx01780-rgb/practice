import os,csv,json,gzip,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical,kl_divergence
from environment import C,T,Env,scenario,score
from learning import choose,finish,save_json

ROOT=Path(os.getenv("FV02_OUT","runs/FV02"))
REPORT=Path(os.getenv("FV02_REPORT","reports/FV02"))
PROTO=Path("configs/FV02_protocol.json")
REG=Path("configs/FV02_registration.json")
P=json.loads(PROTO.read_bytes())
MAP,SEQ,BASE,FB=P["models"]
STEPS=P["steps"]
MASK=np.array([k%6<3 for k in range(24)])
CANON=np.flatnonzero(MASK)
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def registered():
    if not __debug__:
        raise RuntimeError("Enable assertions for registered evaluation")
    assert sha(REG)=="3ac205fb867f4e346848be5a61be3fa23fd3bc771b84cadf5664ca9f1ec9d68a"
    reg=json.loads(REG.read_bytes())
    assert reg["source_commit"]==P["base"] and sha(REG)==P["registration_sha256"]
    with open(reg["source_path"]) as f:
        seeds=[int(r["seed"]) for r in csv.DictReader(f)
               if float(r["full_GRAR"])-float(r["full_PA-MAPPO"])>1e-10]
    assert reg["seeds"]==seeds and len(set(seeds))==40
    assert set(seeds).isdisjoint(training_seeds())
    return seeds

def training_seeds():
    return np.random.default_rng(42).integers(C["scenario_limit"],size=P["batches"]*4).tolist()

def read(path):
    with gzip.open(path) as f:
        return json.load(f)

def write(path,rows):
    with open(path,"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

def encode(c,b):
    if c not in range(4) or b not in range(3):
        raise ValueError((c,b))
    return 6*int(c)+int(b)

def actors():
    def mlp(n,h,k,o):
        return nn.Sequential(nn.Linear(n,h),nn.Tanh(),nn.Linear(h,k),nn.Tanh(),nn.Linear(k,o))
    return [mlp(*dims) for dims in P["networks"]]

def inputs(e,last):
    cap=e.caps[e.t]
    arrival=e.arr[e.t]
    demand=np.minimum(3,np.r_[e.q+arrival,e.inv])
    xc=np.r_[cap/100,e.bg/10,e.w/12,e.beta/4,e.pending/30,e.prev/4,
             demand/3,(8-e.inv)/8,e.t/T]
    xm=np.r_[e.q/20,e.inv/8,arrival/3,last,np.maximum(cap-e.bg,0)/100,
             (cap>0).astype(float),e.prev/4,e.t/T]
    return xc.astype("float32"),xm.astype("float32")

def global_state(e,last):
    return np.r_[e.features(False)[0][:62],last].astype("float32")

def distribution(net,x,r):
    return Categorical(logits=net(x)-P["kappa"]*r)

def update(nets,opt,rows):
    # Each condition and risk is detached at rollout, including the actual proposal.
    xc,xm,rc,rm,state,ac,am,lc,lm,adv,target=map(torch.stack,zip(*rows))
    adv=(adv-adv.mean())/(adv.std()+1e-8)
    params=[p for net in nets for p in net.parameters()]
    def distributions():
        return distribution(nets[0],xc,rc),distribution(nets[1],xm,rm)
    with torch.no_grad():
        old=distributions()
        for d,a,lp in zip(old,(ac,am),(lc,lm)):
            torch.testing.assert_close(d.log_prob(a),lp,atol=1e-5,rtol=1e-5)
    def losses():
        ds=distributions()
        ratios=torch.stack([(d.log_prob(a)-lp).exp() for d,a,lp in zip(ds,(ac,am),(lc,lm))])
        clipped=ratios.clamp(1-C["clip"],1+C["clip"])
        actor=-torch.minimum(adv*ratios,adv*clipped).mean()
        value=(nets[2](state).squeeze(-1)-target).square().mean()
        ent=torch.stack([d.entropy().mean() for d in ds])
        return actor+C["value"]*value-C["entropy"]*ent.mean(),ds,ratios,value,ent
    norms=[]
    for _ in range(C["epochs"]):
        loss,*_=losses()
        opt.zero_grad()
        loss.backward()
        norms.append(nn.utils.clip_grad_norm_(params,C["grad"],error_if_nonfinite=True).item())
        opt.step()
    with torch.no_grad():
        loss,ds,ratios,value,ent=losses()
        log=dict(loss=loss.item(),value_loss=value.item(),unclipped_norm=np.mean(norms))
        for j,layer in enumerate(("c","m")):
            log["entropy_"+layer]=ent[j].item()
            log["kl_"+layer]=kl_divergence(old[j],ds[j]).double().mean().item()
            log["clip_"+layer]=((ratios[j]-1).abs()>C["clip"]).float().mean().item()
    return log
