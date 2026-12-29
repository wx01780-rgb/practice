import numpy as np
from stable_baselines3.common.env_checker import check_env
from recovery_rl.env import Recovery
from recovery_rl.simulator import initial,prepare,legal,apply
from recovery_rl.scenarios import scenario,ScenarioTrace
from recovery_rl.development import example

def test_contract():
    check_env(Recovery(),warn=True)

def test_examples():
    assert example(True,False)==[100,72,2]
    assert example(True,True)==[4,104,2]
    assert example(False,True)==[0,26,2]
    assert example(False,False)==[0,0,0]

def test_busy_and_repair():
    s=initial()
    apply(s,1,-1)
    assert not legal(s)[1:].any()
    assert prepare(s,np.array([1,0,0,0]))[0]==-1 and s[8]==3
    for _ in range(3):prepare(s,np.array([1,0,0,0]))
    assert s[0]==4 and s[1]==1
    for _ in range(4):prepare(s,np.zeros(4))
    assert s[0]==0 and s[1]==2 and legal(s)[10]

def test_full_overlap():
    s=initial()
    s[:4]=2
    assert prepare(s,np.array([0,0,1,1]))==(4,1)
    assert s[1]==0
    for _ in range(4):prepare(s,np.array([0,0,1,1]))
    assert s[6]==1 and s[4]==4
    s=initial()
    for _ in range(18):prepare(s,np.ones(4))
    assert list(s[:8])==[4,0]*4 and legal(s).sum()==1

def test_invalid_horizon():
    e=Recovery()
    z=np.zeros((300,4,4),np.float32)
    d=np.zeros((300,4),bool)
    d[299,0]=True
    o,_=e.reset(options={'trace':ScenarioTrace(0,0,z,d,(),'')})
    for t in range(300):
        assert o.dtype==np.float32 and o.shape==(116,) and np.all((0<=o)&(o<=1))
        assert np.isclose(o[98],(300-t)/300)
        o,r,end,trunc,i=e.step(9)
        assert i['invalid'] and not trunc and end==(t==299)
        assert r==(-23/88 if end else 0)
    assert e.s[8]==4

def test_seed():
    a=scenario(1200,123)
    b=scenario(1200,123)
    assert a.digest==b.digest and not a.z.flags.writeable and not a.down.flags.writeable
    assert a.digest!=scenario(1200,124).digest
    assert a.z.shape==(300,4,4)

def test_state_boundary():
    e=Recovery()
    o,_=e.reset(seed=123)
    for t in range(300):
        assert np.all(legal(e.s)==o[99:])
        assert (o[24:96].reshape(8,9)[:,2:7].sum(1)==1).all()
        o,r,end,_,i=e.step(t%17)
        assert abs(r*88+sum(i['losses']))<1e-8
