from recovery_rl.metrics import record,metrics
from recovery_rl.env import Recovery
from recovery_rl.simulator import initial,prepare
from recovery_rl.scenarios import scenario
import numpy as np
import pytest

def test_integrity():
    e=Recovery()
    o,_=e.reset(seed=287)
    rows=[]
    for t in range(300):
        a=t%17
        o,r,done,_,info=e.step(a)
        rows.append(record(info,a,0,r))
    m=metrics(e.trace,rows,'test')
    assert m['invalid']>0 and 0<m['high']<=1 and m['loss']>0
    rows[-1][12]+=1
    with pytest.raises(AssertionError):metrics(e.trace,rows,'test')

def test_repair_exactly_at_completion():
    s=initial()
    for _ in range(4):prepare(s,np.ones(4,dtype=bool))
    prepare(s,np.zeros(4,dtype=bool))
    assert not s[:8].any()

def test_abrupt_development(monkeypatch):
    from recovery_rl import C
    monkeypatch.setitem(C['ood'],'1700',dict(events=[0,0,1]))
    tr=scenario(1700,0)
    assert all(k==2 and start==due for j,k,start,due,end in tr.events)
    assert tr.down.any()
