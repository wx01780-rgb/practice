"""One smoke run then a fresh RPPO-11 run. Shorten only the last rollout."""
import sys,time,traceback
import numpy as np
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.logger import configure
import torch
from . import C,OUT,dump,read,sha,table
from .scenarios import scenario
from .env import Recovery
from .recurrent import run,reset_check

class TrainEnv(Recovery):
    def reset(self,*,seed=None,options=None):
        # SB3 supplies an algorithm seed at first reset. Scene IDs use a separate stream.
        return super().reset(options=options)

class ExactPPO(RecurrentPPO):
    def collect_rollouts(self,env,callback,rollout_buffer,n_rollout_steps):
        left=self._total_timesteps-self.num_timesteps
        assert left%self.n_envs==0
        n=min(n_rollout_steps,left//self.n_envs)
        rollout_buffer.buffer_size=n
        rollout_buffer.hidden_state_shape=(n,*rollout_buffer.hidden_state_shape[1:])
        return super().collect_rollouts(env,callback,rollout_buffer,n)

class Monitor(BaseCallback):
    def __init__(self,val,prefix,budget):
        super().__init__()
        self.val,self.prefix,self.budget=val,prefix,budget
        self.history=[]
        self.episodes=[]
        self.t0=time.perf_counter()
        self.elapsed_eval=0.
        self.count=np.zeros(4,dtype=int)
    def _on_step(self):
        for x in self.locals['infos']:
            self.count+=[sum(x['losses']),x['invalid'],int(1<=x['action']<=8),x['action']>=9]
        assert np.isfinite(self.locals['rewards']).all()
        if self.num_timesteps%5000==0 and self.num_timesteps<self.budget:self.check()
        return True
    def check(self):
        step=self.model.num_timesteps
        then=time.perf_counter()
        path=OUT/'checkpoints'/f'{self.prefix}_{step}.zip'
        self.model.save(path)
        if self.prefix=='smoke':return
        rows=run(self.model,self.val[:10],'RP'+str(step))
        self.elapsed_eval+=time.perf_counter()-then
        self.episodes+=rows
        agg=lambda k:int(sum(r[k] for r in rows))
        entry=dict(steps=step,mean_loss=agg('loss')/10,minimum=min(r['loss'] for r in rows),maximum=max(r['loss'] for r in rows),
             proactive=agg('proactive'),hits=agg('hits'),completed=agg('completed'),released=agg('released'),invalid=agg('invalid'),
             hold=agg('hold'),train_loss=int(self.count[0]),train_invalid=int(self.count[1]),train_pre=int(self.count[2]),train_release=int(self.count[3]),
             seconds=time.perf_counter()-self.t0,sha256=sha(path))
        self.history.append(entry)
        print(entry,flush=True)
        self.logger.record('validation/loss',entry['mean_loss'])
        self.logger.record('validation/invalid',entry['invalid']/3000)
        self.count[:]=0
        table('logs/quick.csv',self.history)
        table('logs/quick_episodes.csv',self.episodes)

def main(smoke):
    torch.set_num_threads(1)
    audit=read('manifests/audit.json')
    assert audit['config']==sha('configs/base.json')
    if not smoke:assert read('manifests/smoke.json')['reset_check']
    budget=C['smoke' if smoke else 'steps']
    tag='smoke' if smoke else 'rp11'
    root=C['smoke_root' if smoke else 'train_root']
    assert not (OUT/'manifests'/f'{tag}.json').exists(),'Run already complete. Use a fresh output directory.'
    val=[scenario(2000,i) for i in range(50)]
    n=C['envs']
    env=DummyVecEnv([lambda j=j:TrainEnv(root,j,n) for j in range(n)])
    model=ExactPPO('MlpLstmPolicy',env,device='cpu',seed=11,policy_kwargs=C['policy'],**C['ppo'])
    folder=OUT/'tb'/tag
    logger=configure(str(folder),['csv','tensorboard'])
    model.set_logger(logger)
    monitor=Monitor(val,tag,budget)
    try:
        model.learn(budget,callback=monitor)
        assert model.num_timesteps==budget
        train_time=time.perf_counter()-monitor.t0-monitor.elapsed_eval
        monitor.check()
        logger.dump(budget)
        last=OUT/'checkpoints'/f'{tag}_{budget}.zip'
        saved=RecurrentPPO.load(last,device='cpu')
        reset_check(saved,val[0])
        for a,b in zip(saved.policy.parameters(),model.policy.parameters()):
            assert torch.equal(a,b) and torch.isfinite(a).all()
        seeds=[dict(root=r,index=i,hash=h) for e in env.envs for r,i,h in e.used]
        assert len(seeds)==len(set(r['index'] for r in seeds))
        table(f'manifests/{tag}_seeds.csv',seeds)
        meta=dict(run=tag,steps=budget,train_seconds=train_time,reset_check=True,seed=11,
             parameters=sum(p.numel() for p in model.policy.parameters()),last=sha(last),n_envs=n,
             last_rollout_steps=budget//n%C['ppo']['n_steps'])
        if not smoke:
            history=monitor.history
            best=min(history,key=lambda r:r['mean_loss'])
            assert len(history)==10
            meta.update(best_step=best['steps'],best=best['sha256'])
            tail=history[-3:]
            meta['extension_checks']=dict(loss_trend=sum(r['mean_loss'] for r in tail)<sum(r['mean_loss'] for r in history[:3]),
                 new_low=best['steps']>=40000,has_hits=sum(r['hits'] for r in tail)>0,
                 invalid_below_half=sum(r['invalid'] for r in tail)<4500)
            meta['extension_signal']=all(meta['extension_checks'].values())
            for step in sorted({best['steps'],budget}):
                m=RecurrentPPO.load(OUT/'checkpoints'/f'rp11_{step}.zip',device='cpu')
                results=run(m,val,'RP'+str(step))
                table(f'results/val_{step}.csv',results)
                meta['val_'+str(step)]=float(np.mean([r['loss'] for r in results]))
        meta['wall_seconds']=time.perf_counter()-monitor.t0
        dump(f'manifests/{tag}.json',meta)
        print(meta,flush=True)
    except BaseException:
        (OUT/'logs'/f'{tag}.error.txt').write_text(traceback.format_exc(),encoding='utf8')
        model.save(OUT/'checkpoints'/f'{tag}_interrupted.zip')
        raise
    finally:
        logger.close()
        env.close()
        import shutil
        shutil.copyfile(folder/'progress.csv',OUT/'logs'/f'{tag}_progress.csv')

if __name__=='__main__':
    assert sys.argv[1:] in (['smoke'],['formal'])
    main(sys.argv[1]=='smoke')
