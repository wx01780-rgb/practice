from environment import *
from world import causal,update
import pytest

def test_prior_and_posterior():
    b=np.array([.7,.2,.1])
    z=np.array([.41,.3,.4])
    ref=b@PH*np.exp(-4*(((MU-z)/SD)**2).sum(1))
    update(b,z)
    np.testing.assert_allclose(b,ref/ref.sum(),atol=1e-12)
    tr=world(8100,1)
    np.testing.assert_allclose(tr.beliefs.sum(1),1)
    assert (tr.beliefs>=0).all() and (tr.q>=0).all() and (tr.q<=.25).all()
    assert tr.beliefs[0,0]==1

def test_causal():
    tr=world(8100,32)
    assert tr.digest==world(8100,32).digest
    y=tr.y.copy()
    y[62:]=999
    r,L,f=tr.spec
    s=tr.stage.copy()
    s[62:]=0
    for a,b in zip(causal(y,s,r,f),(tr.beliefs,tr.q,tr.gain)):np.testing.assert_array_equal(a[:62],b[:62])
    for t in range(300):
        for j in range(8):
            l=min(1.,r[tr.stage[t],2*(j%2):2*(j%2)+2].sum()/12)
            assert abs(tr.q[t,j%2]-tr.beliefs[t]@HAZ*(.75+.5*l))<1e-12

def test_nonpreemptive():
    x=initial()
    rates,L,_=spec(8100)
    g=np.zeros(4)
    assert mask(x).sum()==65
    apply(x,1,L)
    assert mask(x).sum()==1
    with pytest.raises(AssertionError):apply(x,65,L)
    with pytest.raises(AssertionError):apply(x,6,L)
    for _ in range(L[0,0]-1):
        assert prepare(x,1,0,g,rates,L)==(0,0)
        assert mode(x,0)==1 and x[0]==0
    assert prepare(x,1,0,g,rates,L)[0]>0
    assert mode(x,0)==3 and not mask(x)[65]
    prepare(x,0,0,g,rates,L)
    assert mode(x,0)==2 and mask(x)[65]
    apply(x,65,L)
    assert x[0]==-1 and not mask(x)[65]

def test_switch_and_charges():
    x=initial()
    rates,L,_=spec(8100)
    g=np.zeros(4)
    jobs=np.full(16,5)
    first=np.ones(16,int)
    apply(x,1,L)
    assert np.isclose(sum(cost(x,0,jobs,first,0,1)),PRICE[0,0]+2)
    for _ in range(L[0,0]-1):prepare(x,0,0,g,rates,L)
    auto,_=prepare(x,1,0,g,rates,L)
    assert mode(x,0)==3 and auto>0
    assert cost(x,0,jobs,first,auto,0)[0]==12
    prepare(x,1,0,g,rates,L)
    assert cost(x,0,jobs,first,0,0)[0]==10

def test_resources_and_eviction():
    x=initial()
    rates,L,_=spec(8100)
    for i,k in [(0,0),(4,0),(1,1),(3,1),(5,2),(9,2),(2,2),(7,3),(11,3)]:
        if fits(x,i,k):
            reserve(x,i,k,1)
            x[i]=k
    assert not fits(x,8,0) and not mask(x)[33]
    assert prepare(x.copy(),1<<6,1,np.zeros(4),rates,L)==(56,0)
    reserve(x,10,3,1)
    x[10]=3
    a,ev=prepare(x,1<<6,1,np.zeros(4),rates,L)
    assert a and ev
    assert mode(x,x[16])==1
    assert all(mode(x,i)==0 for i in range(16) if ev&(1<<i))

def test_random():
    e=Env()
    rng=np.random.default_rng(19)
    for idx in range(25):
        o,_=e.reset(seed=idx)
        for t in range(300):
            x=e.x
            assert e.observation_space.contains(o)
            m=e.action_masks()
            assert m.shape==(81,) and m[0]
            use=np.zeros((4,3))
            for i,k in enumerate(x[:16]):
                if k>=0:use[k]+=D[i%4]
                assert m[65+i]==(k>=0 and x[16]!=i and not x[18]&(1<<(i//2)))
                for j in range(4):
                    ok=x[16]<0 and k<0 and not x[18]&(1<<(i//2)) and np.all(x[19+3*j:22+3*j]+D[i%4]<=CAP[j])
                    assert m[1+4*i+j]==ok
            assert (use<=CAP).all() and np.array_equal(use.ravel(),x[19:31])
            o,r,end,cut,info=e.step(rng.choice(np.flatnonzero(m)))
            assert r==-sum(info['parts']) and end==(t==299) and not cut

def test_saturation():
    x=initial()
    r,L,_=spec(8100)
    for _ in range(100):
        a,ev=prepare(x,255,1,np.ones(4),r,L)
        assert ev==0 and mask(x).sum()==1
    assert (x[:16]<0).any() and x[16]==-1

def test_config():
    assert np.allclose(PH.sum(1),1) and np.allclose(PT.sum(1),1)
    assert (100000//8)%256==212 and len(set(x[0] for x in C['sets'].values()))==7
    assert np.all((spec(8100)[1]>=2)&(spec(8100)[1]<=8))
