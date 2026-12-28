import numpy as np, torch, json
from torch import nn
from torch.distributions import Categorical
from evaluate import evaluate
from pathlib import Path
torch.set_num_threads(1)
T=40; A=8; B=3; N=A*B
# two migratable services, each has two compatible targets; priority is binary
maps=np.array([[1+a//4,3+(a//2)%2,1,1,2,2,3,3,4,4] for a in range(A)])
normal=np.array([0,0,1,1,2,2,3,3,4,4]); acts=np.repeat(np.arange(A),B); release=np.tile([.4,.7,1.],A)
class Env:
 def __init__(self,seed,fault=True):
  r=np.random.default_rng(seed);self.arr=r.choice([1.,2.,3.],T,p=[.2,.6,.2]);self.w=r.uniform(8,12,10);self.bg=r.uniform(4,8,5);self.beta=r.uniform(2,4,10);self.fault=fault;self.caps=(self.bg+np.bincount(normal,weights=3*(self.w+self.beta),minlength=5))*1.15*r.uniform(1,1.1,(T,5));self.deg=1+seed%4
  if fault:self.caps[:,0]=0;self.caps[10:18,self.deg]*=.75
  self.t=0;self.q=0.;self.inv=np.full(9,2.);self.pending=np.zeros(10);self.prev=normal.copy()
 def calc(self,q,inv,pending,prev,cap,arr,aa=acts,rr=release):
  m=maps[aa] if self.fault else np.tile(normal,(len(aa),1)); n=len(aa);d=np.c_[np.minimum(3,q+arr)*rr,np.minimum(3,inv)]; work=d*self.w; load=np.einsum('nki,nk->ni',np.eye(5)[m],work+pending)+self.bg; spare=np.maximum(cap-self.bg,0)[None,:]+np.zeros((n,5)); done=np.zeros_like(work); remain=pending.copy(); ix=np.arange(n)
  # pending event work first; then priority-controlled manufacturing computation
  for j in range(10):
   k=m[:,j];v=np.minimum(remain[:,j],spare[ix,k]);remain[:,j]-=v;spare[ix,k]-=v
  for j in range(10):
   jj=np.where(aa%2==0,j,1-j) if j<2 else np.full(n,j);k=m[ix,jj];v=np.minimum(work[ix,jj],spare[ix,k]);done[ix,jj]=v;spare[ix,k]-=v
  f=done/self.w;f[:,:2]*=np.where(m[:,:2]==prev[:,:2],1.,.8)
  for j in range(8,-1,-1):f[:,j]=np.minimum(f[:,j],8-inv[:,j]+f[:,j+1])
  nq=q+arr-f[:,0];ni=inv+f[:,:-1]-f[:,1:];npending=remain+f*self.beta
  over=np.maximum(load-cap,0);over[:,0]=0 if self.fault else over[:,0]
  reward=f[:,-1]-.10*nq-.025*over.sum(1)-.005*npending.sum(1)
  return nq,ni,npending,m,f,over,reward
 def predict(self):
  return self.calc(np.full(N,self.q),np.tile(self.inv,(N,1)),np.tile(self.pending,(N,1)),np.tile(self.prev,(N,1)),self.caps[self.t],self.arr[self.t])
 def step(self,a,b):
  k=a*B+b;q,i,p,m,f,o,r=self.predict();before=self.q+self.inv.sum();self.q=q[k];self.inv=i[k];self.pending=p[k];self.prev=m[k];assert abs(before+self.arr[self.t]-f[k,-1]-self.q-self.inv.sum())<1e-7;assert self.inv.min()>=-1e-8 and self.inv.max()<=8+1e-8 and self.q>=-1e-8;self.t+=1;return f[k],o[k],r[k]
 def features(self,pa):
  base=np.r_[self.caps[self.t]/100,self.bg/10,self.w/12,self.beta/4,self.inv/8,self.pending/30,self.prev/4,self.q/20,self.arr[self.t]/3,self.t/T]; risk=np.zeros((N,3))
  if pa:
   q,i,p,m,f,o,r=self.predict();risk+=np.c_[o.sum(1)/50,3-f[:,-1],q/10]
   for h in range(1,3):
    q,i,p,m,f,o,r=self.calc(q,i,p,m,self.caps[self.t],self.arr[self.t]);risk+=.95**h*np.c_[o.sum(1)/50,3-f[:,-1],q/10]
  return np.r_[base,risk.ravel()].astype('float32'),risk

def net(n,o):return nn.Sequential(nn.Linear(n,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,o))
def distributions(ac,am,z,pa,a=None):
 logits=ac(z); ml=am(z)
 if not pa:return Categorical(logits=logits),Categorical(logits=ml)
 risk=z[..., -N*3:].reshape(*z.shape[:-1],A,B,3)
 cost=risk@z.new_tensor([1.,1.,.5]); cost=cost-cost.amin(dim=(-2,-1),keepdim=True)
 joint=logits.unsqueeze(-1)+ml.unsqueeze(-2)-2.0*cost
 da=Categorical(logits=joint.logsumexp(-1))
 if a is None:a=da.sample()
 db=Categorical(logits=joint.gather(-2,a[...,None,None].expand(*a.shape,1,B)).squeeze(-2))
 return da,db,a

def train(pa):
 torch.manual_seed(42);rng=np.random.default_rng(42);n=len(Env(0).features(pa)[0]);ac,am,v=[net(n,o) for o in (A,B,1)];params=[*ac.parameters(),*am.parameters(),*v.parameters()];opt=torch.optim.Adam(params,lr=.0007)
 for batch in range(25):
  X=[];actions=[];logs=[];adv=[];ret=[]
  for ep in range(4):
   e=Env(int(rng.integers(1000000)));vals=[];rs=[]
   for t in range(T):
    z=torch.from_numpy(e.features(pa)[0]);X.append(z)
    with torch.no_grad():
     d=distributions(ac,am,z,pa);ds=d[:2];aa=[d[2],ds[1].sample()] if pa else [x.sample() for x in ds];actions.append(torch.stack(aa));logs.append(torch.stack([d.log_prob(a) for d,a in zip(ds,aa)]));vals.append(v(z).item())
    rs.append(e.step(*map(int,aa))[2])
   g=0;ar=[]
   for t in reversed(range(T)):
    g=rs[t]+.99*(vals[t+1] if t+1<T else 0)-vals[t]+.99*.95*g;ar.append(g)
   ar=ar[::-1];adv.extend(ar);ret.extend(np.array(ar)+vals)
  x=torch.stack(X);a=torch.stack(actions);lp=torch.stack(logs);ad=torch.tensor(adv,dtype=torch.float32);ad=(ad-ad.mean())/(ad.std()+1e-8);rt=torch.tensor(ret,dtype=torch.float32)
  for _ in range(4):
   ds=distributions(ac,am,x,pa,a[:,0])[:2];ratio=(torch.stack([d.log_prob(a[:,j]) for j,d in enumerate(ds)],1)-lp).exp();loss=-torch.minimum(ratio*ad[:,None],ratio.clamp(.8,1.2)*ad[:,None]).mean()+.5*(v(x).squeeze()-rt).square().mean()-.01*sum(d.entropy().mean() for d in ds);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(params,.5);opt.step()
 return ac,am

def test(method,model=None):
 rows=[]
 for seed in range(8100001,8100021):
  e=Env(seed);ref=Env(seed,False);tr=[]
  for t in range(T):
   if method=='FPR':a,b=0,2
   elif method=='GRAR':
    pred=e.predict();a,b=divmod(max(range(N),key=lambda k:(pred[4][k,0],-pred[5][k].sum())),B)
   elif method=='strong':a,b=divmod(int(e.predict()[-1].argmax()),B)
   elif method=='rule':a,b=divmod(int((e.features(True)[1]@np.array([1.,1.,.5])).argmin()),B)
   else:
    with torch.no_grad():
     z=torch.from_numpy(e.features(method=='PA-MAPPO')[0]);ac,am=model
     if method=='PA-MAPPO':
      cost=z[-N*3:].reshape(A,B,3)@z.new_tensor([1.,1.,.5]);a,b=divmod(int((ac(z)[:,None]+am(z)[None,:]-2*cost).argmax()),B)
     else:a,b=[int(k(z).argmax()) for k in model]
   f,o,_=e.step(a,b);fr,orr,_=ref.step(0,2);assert not (orr>1e-8).any();ext=np.zeros(5,bool)
   if t==10:ext[e.deg]=o[e.deg]>0 and o[e.deg]+e.caps[t,e.deg]<=e.caps[t,e.deg]/.75+1e-8
   tr.append([f.tolist(),fr.tolist(),float(e.q+e.inv.sum()),float(ref.q+ref.inv.sum()),(o>1e-8).tolist(),ext.tolist(),[a,b]])
  f,fr,q,qr,o,ex=map(np.array,zip(*(r[:6] for r in tr)));stable=(f+1e-8>=.95*fr).all(1);m=evaluate(f[:,-1],fr[:,-1],q,qr,stable,o,ex);ok=stable&(q<=qr+.05*np.maximum(qr,2)+1e-8)&~o.any(1);m['relapse']=bool(m['ERT'] is not None and not ok[m['ERT']:].all());rows.append(dict(seed=seed,metrics=m,trace=tr))
 return rows
if __name__=='__main__':
 out={}
 for k in ['FPR','GRAR','MAPPO','PA-MAPPO','rule','strong']:
  model=train(k=='PA-MAPPO') if k in ['MAPPO','PA-MAPPO'] else None
  if model:torch.save([n.state_dict() for n in model],k+'.pt')
  out[k]=test(k,model);ms=[r['metrics'] for r in out[k]];print(k,[float(np.mean([m[x] for m in ms])) for x in ['CFL','restricted_time','SDE']],sum(m['censored'] for m in ms),sum(m['relapse'] for m in ms),flush=True);Path('results.json').write_text(json.dumps(out,indent=2))
