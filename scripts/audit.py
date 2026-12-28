"""Read-only checks on the archived numerical kernel. Run from repository root."""
from pathlib import Path
import sys,hashlib
import numpy as np
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path('baseline/R17_reward').resolve()))
from run import Env, T, N, normal, maps
for line in Path('R17_SHA256.txt').read_text().splitlines():
    digest,path=line.split()
    if Path(path).suffix in ('.md','.zip') and not Path(path).exists():
        continue
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
max_err=0
for seed in range(9200001,9200021):
    env,ref=Env(seed),Env(seed,False)
    outputs=[]
    for t in range(T):
        q,i,p,m,f,o,_=env.predict()
        for a in (q,i,p,m,f,o):
            np.testing.assert_array_equal(a.reshape(4,2,3,-1)[:,0],a.reshape(4,2,3,-1)[:,1])
        assert (i>=-1e-8).all() and (i<=8+1e-8).all() and (q>=-1e-8).all()
        np.testing.assert_allclose(q+i.sum(1)+f[:,-1],env.q+env.inv.sum()+env.arr[t])
        y=env.step(0,2)[0][-1]
        fr,over,_=ref.step(0,2)
        assert not over.any() and np.array_equal(ref.prev,normal)
        outputs.append((y,fr[-1]))
    y,y0=np.array(outputs).T
    assert y0.sum()>0
    r=sum(-100*max(b-a,0)/sum(y0) for a,b in outputs)
    max_err=max(max_err,abs(r+100*np.maximum(y0-y,0).sum()/y0.sum()))
print('800 states x 24 candidates, paired priority duplicates verified. FPR reward identity max error',max_err)
assert max_err<1e-10
