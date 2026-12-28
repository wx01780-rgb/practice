"""Check archived and new training evidence independently of test outcomes."""
from pathlib import Path
import json,gzip,csv,hashlib
import numpy as np
import torch
from environment import C,T,score
from .agent import location,MAP,PA,SWITCH,load

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def audit(name,g):
    folder=location(name,g)
    cfg=json.loads((folder/'config.json').read_bytes())
    if g==1 and name in (MAP,PA):
        assert cfg==C
        registration=json.loads(Path("configs/registration.json").read_bytes())
        for p,h in registration["sha256"].items():
            assert sha(p)==h,p
    else:
        assert cfg==dict(protocol=C,g=g,variant=name,risk_input=SWITCH[name][0],guidance=SWITCH[name][1])
    ck=torch.load(folder/"checkpoint.pt",weights_only=True,map_location="cpu")
    assert ck["batch"]==25 and len(ck["models"])==3
    for m,state in zip(load(name,g),ck["models"][:2],strict=True):
        for k,t in m.state_dict().items():
            assert torch.equal(t,state[k])
    rng=np.random.default_rng(42)
    with (folder/"log.csv").open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==100
    for i,row in enumerate(rows):
        seed=int(rng.integers(1000000))
        batch,ep=divmod(i,4)
        assert (int(row["batch"]),int(row["episode"]),int(row["seed"]))==(batch+1,ep,seed)
        with gzip.open(folder/f"episode-{batch+1:02}-{ep}.json.gz") as f:
            obj=json.load(f)
        assert obj["seed"]==seed and obj.get("g",1)==obj.get("reference_g",1)==g
        assert len(obj["trace"])==len(obj["reference"])==T
        y,y0=([r["output"][-1] for r in obj[key]] for key in ("trace","reference"))
        v,reward=score(y,y0)
        assert abs(v-obj["CFL"])<1e-10 and abs(v-float(row["CFL"]))<1e-10
        assert abs(sum(reward)-float(row["return"]))<1e-10
        assert np.max(abs(reward-[r["reward"] for r in obj["trace"]]))<1e-10
    print(name,g,"4000 steps verified",sha(folder/"actors.pt"))

if __name__=="__main__":
    for method in (MAP,PA):
        audit(method,1)
