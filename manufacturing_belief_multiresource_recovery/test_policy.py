from policies import *
from world import world

def test_repeat_plan():
    tr=world(8100,15)
    r,L,f=tr.spec
    mean=r[:,np.arange(16)%4].copy()
    x=initial()
    par=np.array([6.,0.])
    for t in [0,57,299]:
        args=x,tr.stage[t],tr.beliefs[t],tr.gain[t],r,L,f,par,min(20,300-t),157,mean,.2*mean
        choice,n=mpc(*args)
        assert (choice,n)==mpc(*args) and eligible(x,choice) and n>=2
        assert np.array_equal(x,initial())

def test_cold_dispatch():
    r,L,f=spec(8100)
    x=initial()
    a,ev=prepare(x,255,2,np.zeros(4),r,L)
    assert (a-1)//4==1 and L[1,0]==L[1,2]==4 and (a-1)%4==0 and ev==0
    assert mask(x).sum()==1
    assert not eligible(x,81) and not eligible(x,-1)
