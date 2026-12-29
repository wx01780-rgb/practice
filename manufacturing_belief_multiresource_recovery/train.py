"""One explicitly separate smoke test and one formal run, both seed 11."""
from environment import *
from evaluation import replay,MODEL
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
import time,sys

class ExactBudget(MaskablePPO):
    def collect_rollouts(self,env,callback,rollout_buffer,n_rollout_steps,use_masking=True):
        assert use_masking
        left=self._total_timesteps-self.num_timesteps
        assert left%self.n_envs==0
        size=min(n_rollout_steps,left//self.n_envs)
        rollout_buffer.buffer_size=size
        return super().collect_rollouts(env,callback,rollout_buffer,size,True)

def predict_batch(model,traces,save=False):
    es=[Env() for _ in traces]
    o=np.stack([e.reset(options={'trace':z})[0] for e,z in zip(es,traces)])
    aa=np.zeros((len(es),300),np.int32)
    us=np.zeros_like(aa,dtype=float)
    total=np.zeros(len(es))
    for t in range(300):
        masks=np.stack([e.action_masks() for e in es])
        then=time.perf_counter_ns()
        a,_=model.predict(o,deterministic=True,action_masks=masks)
        us[:,t]=(time.perf_counter_ns()-then)/1000/len(es)
        assert masks[np.arange(len(es)),a].all()
        aa[:,t]=a
        for i,e in enumerate(es):
            o[i],r,d,cut,_=e.step(a[i])
            total[i]-=r
            assert d==(t==299) and not cut
    if not save:return total,aa
    rows=[replay(z,MODEL,a,u,np.zeros((300,3),np.int32),z.index==0) for z,a,u in zip(traces,aa,us)]
    np.testing.assert_allclose([r['total'] for r in rows],total)
    return rows

class Save(BaseCallback):
    def __init__(self,traces):
        super().__init__()
        self.val=traces
        self.steps=[]
        self.episodes=[]
        self.sums=np.zeros(5)
        self.val_seconds=0.
        self.begin=time.perf_counter()
    def _on_step(self):
        for i,x in enumerate(self.locals['infos']):
            a=x['action']
            assert a==int(self.locals['actions'].ravel()[i]) and self.locals['action_masks'][i,a]
            self.sums+=[*x['parts'],int(1<=a<=64),int(a>=65)]
        assert np.isfinite(self.locals['rewards']).all()
        if self.val and self.num_timesteps%10000==0 and self.num_timesteps<100000:self.savepoint()
        return True
    def savepoint(self):
        t0=time.perf_counter()
        step=self.model.num_timesteps
        path=OUT/f'models/mask11_{step}.zip'
        self.model.save(path)
        losses,actions=predict_batch(self.model,self.val)
        self.val_seconds+=time.perf_counter()-t0
        self.episodes.extend(dict(step=step,index=z.index,root=z.root,hash=z.digest,total=c) for z,c in zip(self.val,losses))
        self.steps.append(dict(step=step,mean=losses.mean(),minimum=losses.min(),maximum=losses.max(),
              std=losses.std(),pre=int(((actions>0)&(actions<=64)).sum()),released=int((actions>=65).sum()),
              train_weighted=self.sums[0],train_resource=self.sums[1],train_start_cost=self.sums[2],
              train_pre=self.sums[3],train_release=self.sums[4],elapsed=time.perf_counter()-self.begin,
              sha256=sha(path)))
        self.sums[:]=0
        self.logger.record('validation/mean',losses.mean())
        table('logs/validation.csv',self.steps)
        table('logs/validation_episodes.csv',self.episodes)
        print('step',step,'val',losses.mean(),'active',self.steps[-1]['pre'],'seconds',self.steps[-1]['elapsed'],flush=True)

def main(mode):
    import torch
    torch.set_num_threads(1)
    assert mode in ('smoke','formal')
    smoke=mode=='smoke'
    if not smoke:assert read('manifest/smoke.json')['passed']
    assert read('manifest/audit.json')['Reactive']['total']>0
    folder=OUT/'logs'/mode
    folder.mkdir(exist_ok=False)
    n=8
    root=8000 if smoke else 8050
    steps=2048 if smoke else 100000
    vec=DummyVecEnv([lambda i=i:Env(root,i,n) for i in range(n)])
    model=ExactBudget('MlpPolicy',vec,device='cpu',seed=11,policy_kwargs=dict(net_arch=[128,128]),**C['ppo'])
    logger=configure(str(folder),['csv'])
    model.set_logger(logger)
    callback=Save([] if smoke else [world(8200,i) for i in range(50)])
    try:
        model.learn(steps,callback=callback,use_masking=True)
        assert model.num_timesteps==steps
        if smoke:
            p=OUT/'models/smoke11.zip'
            model.save(p)
            loaded=MaskablePPO.load(p,device='cpu')
            dev=[world(8100,37)]
            _,a=predict_batch(loaded,dev)
            _,b=predict_batch(model,dev)
            np.testing.assert_array_equal(a,b)
        else:
            callback.savepoint()
            assert len(callback.steps)==10
        logger.dump(steps)
        assert all(torch.isfinite(v).all() for v in model.policy.parameters())
        traces=[dict(root=r,index=i,hash=h) for e in vec.envs for r,i,h in e.used]
        assert len(traces)==len(set(row['index'] for row in traces))
        table('manifest/'+mode+'_seeds.csv',traces)
        elapsed=time.perf_counter()-callback.begin
        result=dict(seed=11,envs=n,steps=steps,updates=model._n_updates,passed=True,seconds=elapsed,
               validation_seconds=callback.val_seconds,parameters=sum(p.numel() for p in model.policy.parameters()),
               torch=torch.__version__,device='cpu',illegal=0,root=root)
        if not smoke:
            best=min(callback.steps,key=lambda r:r['mean'])
            result.update(best_step=best['step'],validation_mean=float(best['mean']),sha256=best['sha256'])
        dump('manifest/'+mode+'.json',result)
        print(result,flush=True)
    except BaseException:
        model.save(OUT/'models'/f'{mode}_interrupted.zip')
        raise
    finally:
        logger.close()
        vec.close()

if __name__=='__main__':main(sys.argv[1])
