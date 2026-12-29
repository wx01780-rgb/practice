import numpy as np
from recovery_rl.metrics import record,metrics
from recovery_rl.env import Recovery
from recovery_rl.scenarios import ScenarioTrace

def test_immediate_rebuild_after_repair():
    # The second service starts at 4 s. At 8 s completion precedes repair,
    # then a legal action starts that service again.
    down=np.zeros((300,4),bool)
    down[:8,0]=True
    tr=ScenarioTrace(0,0,np.zeros((300,4,4),np.float32),down,((0,2,0,0,8),),'')
    e=Recovery()
    e.reset(options={'trace':tr})
    rows=[]
    for t in range(300):
        a=2 if t==8 else 0
        _,r,_,_,info=e.step(a)
        rows.append(record(info,a,0,r))
    assert all(x[1]==1 for x in rows[4:12])
    assert metrics(tr,rows,'test')['starts']==3
