import run as r
from run import *
import sys
# joint PPO with auxiliary action-value regression on sampled returns

def train6(kappa, alpha=.5, penalty=.15):
 torch.manual_seed(42);rng=np.random.default_rng(42);n=len(Env(0).features(True)[0]);ac,am,v,q=[net(n,o) for o in (A,B,1,N)];params=[p for m in (ac,am,v,q) for p in m.parameters()];opt=torch.optim.Adam(params,lr=.0007)
 def dist(z, frozen=None):
  cost=z[..., -N*3:].reshape(*z.shape[:-1],N)@z.new_tensor([1.,1.,.5]) if False else z[..., -N*3:].reshape(*z.shape[:-1],N,3)@z.new_tensor([1.,1.,.5]); val=q(z).detach() if frozen is None else frozen;return Categorical(logits=(ac(z).unsqueeze(-1)+am(z).unsqueeze(-2)).flatten(-2)-kappa*cost+alpha*(val-val.mean(-1,keepdim=True)))
 start=0
 ck=Path("checkpoint.pt")
 if ck.exists():
  state=torch.load(ck,weights_only=False); start=state["batch"]; [m.load_state_dict(w) for m,w in zip((ac,am,v,q),state["models"])]; opt.load_state_dict(state["opt"]); torch.set_rng_state(state["torch"]); rng.bit_generator.state=state["rng"]
 for batch in range(start,25):
  X=[];acts0=[];logs=[];adv=[];ret=[]
  for ep in range(4):
   seed=int(rng.integers(1000000));e=Env(seed);ref=Env(seed,False);vals=[];rs=[]; streak=0; recovered=False
   for t in range(T):
    z=torch.from_numpy(e.features(True)[0]);X.append(z)
    with torch.no_grad():
     d=dist(z);a=d.sample();acts0.append(a);logs.append(d.log_prob(a));vals.append(v(z).item())
    f,o,reward=e.step(*divmod(int(a),B)); fr,orr,_=ref.step(0,2); ok=bool((f+1e-8>=.95*fr).all() and e.q+e.inv.sum()<=ref.q+ref.inv.sum()+.05*max(ref.q+ref.inv.sum(),2)+1e-8 and not (o>1e-8).any()); streak=streak+1 if ok else 0; recovered=recovered or streak>=5; rs.append(reward-penalty*float(not recovered))
   g=0;ar=[]
   for t in reversed(range(T)):
    g=rs[t]+.99*(vals[t+1] if t+1<T else 0)-vals[t]+.99*.95*g;ar.append(g)
   ar=ar[::-1];adv.extend(ar);ret.extend(np.array(ar)+vals)
  x=torch.stack(X);a=torch.stack(acts0);lp=torch.stack(logs);ad=torch.tensor(adv,dtype=torch.float32);ad=(ad-ad.mean())/(ad.std()+1e-8);rt=torch.tensor(ret,dtype=torch.float32)
  frozen=q(x).detach(); assert torch.allclose(dist(x,frozen).log_prob(a),lp,atol=1e-5)
  for _ in range(4):
   d=dist(x,frozen);ratio=(d.log_prob(a)-lp).exp();loss=-torch.minimum(ratio*ad,ratio.clamp(.8,1.2)*ad).mean()+.5*(v(x).squeeze()-rt).square().mean()+.1*(q(x).gather(1,a[:,None]).squeeze()-rt).square().mean()-.01*d.entropy().mean();opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(params,.5);opt.step()
  torch.save(dict(batch=batch+1,models=[m.state_dict() for m in (ac,am,v,q)],opt=opt.state_dict(),torch=torch.get_rng_state(),rng=rng.bit_generator.state),"checkpoint.tmp"); Path("checkpoint.tmp").replace(ck); print("batch",batch+1,flush=True)
 return ac,am,q

def evaluate6(method,model,seeds,kappa=2,alpha=.5):
 rows=[]
 for seed in seeds:
  e=Env(seed);ref=Env(seed,False);tr=[]
  for t in range(T):
   if method=='FPR':a,b=0,2
   elif method=='GRAR':
    p=e.predict();a,b=divmod(max(range(N),key=lambda k:(p[4][k,0],-p[5][k].sum())),B)
   elif method=='rule':a,b=divmod(int((e.features(True)[1]@np.array([1.,1.,.5])).argmin()),B)
   else:
    with torch.no_grad():
     z=torch.from_numpy(e.features(method!='MAPPO')[0]);ac,am=model[:2]
     if method=='MAPPO':a,b=[int(m(z).argmax()) for m in model]
     else:
      cost=z[-N*3:].reshape(N,3)@z.new_tensor([1.,1.,.5]);score=(ac(z)[:,None]+am(z)[None,:]).flatten()-kappa*cost
      if len(model)==3:score+=alpha*model[2](z)
      a,b=divmod(int(score.argmax()),B)
   f,o,_=e.step(a,b);fr,orr,_=ref.step(0,2);assert not (orr>1e-8).any();ext=np.zeros(5,bool)
   if t==10:ext[e.deg]=o[e.deg]>0 and o[e.deg]+e.caps[t,e.deg]<=e.caps[t,e.deg]/.75+1e-8
   tr.append([f.tolist(),fr.tolist(),float(e.q+e.inv.sum()),float(ref.q+ref.inv.sum()),(o>1e-8).tolist(),ext.tolist(),[a,b]])
  f,fr,q,qr,o,ex=map(np.array,zip(*(x[:6] for x in tr)));m=evaluate(f[:,-1],fr[:,-1],q,qr,(f+1e-8>=.95*fr).all(1),o,ex);rows.append(dict(seed=seed,metrics=m,trace=tr))
 return rows

def summary(rows):return [float(np.mean([x['metrics'][k] for x in rows])) for k in ['CFL','restricted_time','SDE']]
if __name__=='__main__':
 n=len(Env(0).features(True)[0]);dev=range(8400001,8400011);out={}
 def load(name,outputs):
  ms=[net(n,o) for o in outputs]
  for m,w in zip(ms,torch.load(name+'.pt',weights_only=True)):m.load_state_dict(w)
  return ms
 for name,method,model in [('FPR','FPR',None),('GRAR','GRAR',None),('MAPPO','MAPPO',load('MAPPO',[A,B])),('R6','PA',load('PA-R6',[A,B,N])),('frozen','PA',load('frozen',[A,B,N]))]:
  out[name]=evaluate6(method,model,dev,4);print(name,summary(out[name])[:2],flush=True)
 Path('development.json').write_text(json.dumps(out))
 model=train6(4,.5,.2);torch.save([m.state_dict() for m in model],'dual.pt');out['dual']=evaluate6('PA',model,dev,4);print('dual',summary(out['dual'])[:2],flush=True);Path('development.json').write_text(json.dumps(out))
