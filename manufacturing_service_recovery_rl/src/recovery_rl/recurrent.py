"""Deterministic vector evaluation; every call starts with clean LSTM state."""
import numpy as np
from time import perf_counter_ns
from .env import Recovery
from .metrics import record,save,metrics

def run(model,traces,name,keep=False,batch=25):
    result=[]
    for start in range(0,len(traces),batch):
        items=traces[start:start+batch]
        envs=[Recovery() for _ in items]
        obs=np.stack([e.reset(options={'trace':tr})[0] for e,tr in zip(envs,items)])
        histories=[[] for _ in envs]
        state=None
        flag=np.ones(len(items),bool)
        for t in range(300):
            then=perf_counter_ns()
            actions,state=model.predict(obs,state=state,episode_start=flag,deterministic=True)
            us=(perf_counter_ns()-then)/1000/len(items)
            for j,e in enumerate(envs):
                obs[j],r,flag[j],cut,info=e.step(actions[j])
                assert flag[j]==(t==299) and not cut
                histories[j].append(record(info,int(actions[j]),us,r))
        for tr,rows in zip(items,histories):
            result.append(save(tr,name,rows) if keep else metrics(tr,rows,name))
    return result

def reset_check(model,tr):
    obs,_=Recovery().reset(options={'trace':tr})
    for n in (1,4):
        x=np.repeat(obs[None,:],n,axis=0) if n>1 else obs
        fresh=np.ones(n,bool)
        a,s=model.predict(x,state=None,episode_start=fresh,deterministic=True)
        _,u=model.predict(x,state=s,episode_start=~fresh,deterministic=True)
        b,v=model.predict(x,state=u,episode_start=fresh,deterministic=True)
        assert not np.array_equal(s[0],u[0])
        np.testing.assert_array_equal(a,b)
        np.testing.assert_allclose(s[0],v[0],atol=1e-6)
        np.testing.assert_allclose(s[1],v[1],atol=1e-6)
        if n>1:
            mask=np.array([True,False,True,False])
            _,w=model.predict(x,state=s,episode_start=mask,deterministic=True)
            np.testing.assert_allclose(s[0][:,mask],w[0][:,mask],atol=1e-6)
            np.testing.assert_allclose(u[0][:,~mask],w[0][:,~mask],atol=1e-6)
