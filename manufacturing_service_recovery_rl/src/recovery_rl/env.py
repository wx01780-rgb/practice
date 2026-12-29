import numpy as np
import gymnasium as gym
from .scenarios import scenario
from .simulator import initial,prepare,observe,apply

class Recovery(gym.Env):
    def __init__(self,root=1200,offset=0,stride=1):
        self.observation_space=gym.spaces.Box(0,1,(116,),dtype=np.float32)
        self.action_space=gym.spaces.Discrete(17)
        self.root,self.index,self.stride=root,offset,stride
        self.used=[]

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        if options and 'trace' in options:self.trace=options['trace']
        else:
            i=self.index if seed is None else int(seed)
            self.trace=scenario(self.root,i)
            self.index+=self.stride
        self.used.append((self.trace.root,self.trace.index,self.trace.digest))
        self.t=0
        self.s=initial()
        return self._before(),{}

    def _before(self):
        self.auto,self.evicted=prepare(self.s,self.trace.down[self.t])
        self.obs=observe(self.s,self.trace.z[self.t],self.t)
        return self.obs.copy()

    def step(self,action):
        a=int(action)
        invalid=not (0<=a<=16 and self.obs[99+a])
        a=0 if invalid else a
        losses=apply(self.s,a,self.auto)
        info=dict(losses=losses,action=a,invalid=invalid,auto=self.auto,evicted=self.evicted,
                  modes=self.s[:8].copy())
        self.t+=1
        end=self.t==300
        return (np.zeros(116,np.float32) if end else self._before()),-sum(losses)/88,end,False,info
