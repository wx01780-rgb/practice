import gymnasium as gym
from world import world
from engine import *

class Env(gym.Env):
    def __init__(self,root=8100,offset=0,stride=1):
        self.root,self.idx,self.stride=root,offset,stride
        self.used=[]
        self.observation_space=gym.spaces.Box(-1.,1.,shape=(246,),dtype=np.float32)
        self.action_space=gym.spaces.Discrete(81)
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        i=int(seed) if seed is not None and self.stride==1 else self.idx
        self.tr=options['trace'] if options else world(self.root,i)
        self.used.append((self.tr.root,self.tr.index,self.tr.digest))
        self.idx+=self.stride
        self.t=0
        self.x=initial()
        return self.before(),{}
    def before(self):
        t,z=self.t,self.tr
        rates,L,_=z.spec
        self.auto,self.ev=prepare(self.x,z.down[t],z.stage[t],z.gain[t],rates,L)
        return observe(self.x,z.stage[t],z.beliefs[t],z.q[t],z.gain[t],rates,L,t)
    def action_masks(self):return mask(self.x)
    def step(self,action):
        a=int(action)
        z,t=self.tr,self.t
        apply(self.x,a,z.spec[1])
        losses=cost(self.x,z.stage[t],z.jobs[t],z.early[t],self.auto,a)
        info=dict(auto=self.auto,ev=self.ev,parts=losses,action=a)
        self.t+=1
        done=self.t==300
        return np.zeros(246,np.float32) if done else self.before(),-sum(losses),done,False,info
