import run
from run import *
import numpy as np, torch, json, csv
from pathlib import Path

def train_cfl():
    torch.manual_seed(42); rng=np.random.default_rng(42)
    n=len(Env(0).features(True)[0]); ac,am,v=[net(n,o) for o in (A,B,1)]
    params=[*ac.parameters(),*am.parameters(),*v.parameters()]
    opt=torch.optim.Adam(params,lr=.0007)
    ck=Path('checkpoint_r17.pt'); start=0
    if ck.exists():
        s=torch.load(ck,weights_only=False);start=s['batch']
        for m,w in zip((ac,am,v),s['models']):m.load_state_dict(w)
        opt.load_state_dict(s['opt']);torch.set_rng_state(s['torch']);rng.bit_generator.state=s['rng']
    for batch in range(start,25):
        X=[];acts=[];logs=[];adv=[];rets=[]
        for ep in range(4):
            seed=int(rng.integers(1000000)); e=Env(seed); ref=Env(seed,False)
            # Precompute the exogenous no-fault reference trajectory; it is action-independent.
            ref_y=[]
            for t in range(T):
                fr,_,_=ref.step(0,2);ref_y.append(float(fr[-1]))
            denom=max(sum(ref_y),1e-8)
            e=Env(seed); vals=[]; rs=[]
            for t in range(T):
                z=torch.from_numpy(e.features(True)[0]);X.append(z)
                with torch.no_grad():
                    risk=z[-N*3:].reshape(N,3)@z.new_tensor([1.,1.,.5])
                    logits=(ac(z)[:,None]+am(z)[None,:]).flatten()-4.0*risk
                    d=Categorical(logits=logits); a=d.sample()
                    acts.append(a);logs.append(d.log_prob(a));vals.append(v(z).item())
                f,_,_=e.step(*divmod(int(a),B))
                # Exact per-episode CFL-aligned reward: negative normalized production deficit.
                rs.append(-100.0*max(ref_y[t]-float(f[-1]),0.0)/denom)
            # Undiscounted finite-horizon return matches the episode CFL numerator/denominator.
            g=0.; gae=0.; ar=[]
            for t in reversed(range(T)):
                nv=vals[t+1] if t+1<T else 0.0
                delta=rs[t]+nv-vals[t]
                gae=delta+1.0*.95*gae
                ar.append(gae)
            ar=ar[::-1];adv.extend(ar);rets.extend(np.asarray(ar)+np.asarray(vals))
        x=torch.stack(X);a=torch.stack(acts);lp=torch.stack(logs)
        ad=torch.tensor(adv,dtype=torch.float32);ad=(ad-ad.mean())/(ad.std()+1e-8)
        rt=torch.tensor(rets,dtype=torch.float32)
        def dist(z):
            risk=z[..., -N*3:].reshape(*z.shape[:-1],N,3)@z.new_tensor([1.,1.,.5])
            return Categorical(logits=(ac(z).unsqueeze(-1)+am(z).unsqueeze(-2)).flatten(-2)-4.0*risk)
        assert torch.allclose(dist(x).log_prob(a),lp,atol=1e-5)
        for _ in range(4):
            d=dist(x);ratio=(d.log_prob(a)-lp).exp()
            loss=-torch.minimum(ratio*ad,ratio.clamp(.8,1.2)*ad).mean()+.5*(v(x).squeeze()-rt).square().mean()-.01*d.entropy().mean()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(params,.5);opt.step()
        torch.save(dict(batch=batch+1,models=[m.state_dict() for m in (ac,am,v)],opt=opt.state_dict(),torch=torch.get_rng_state(),rng=rng.bit_generator.state),'checkpoint_r17.tmp')
        Path('checkpoint_r17.tmp').replace(ck);print('batch',batch+1,flush=True)
    return ac,am

if __name__=='__main__':
    import dual
    model=train_cfl();torch.save([m.state_dict() for m in model],'PA_R17.pt')
    seeds=range(9200001,9200021)
    out={}
    for name,method,mod in [('FPR','FPR',None),('GRAR','GRAR',None),('PA-R17','PA',model)]:
        out[name]=dual.evaluate6(method,mod,seeds,4)
        print(name,dual.summary(out[name])[0],flush=True)
    with open('cfl_r17.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['seed',*out]);
        for i,s in enumerate(seeds):w.writerow([s,*[out[k][i]['metrics']['CFL'] for k in out]])
    Path('results_r17.json').write_text(json.dumps(out,indent=2))
