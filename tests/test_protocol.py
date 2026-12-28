import copy,unittest,sys
from pathlib import Path
import numpy as np
import torch
from environment import C,A,B,N,T,MAPS,NORMAL,Env,decode,scenario,score
from learning import choose,policy,networks,finish,MAP,PA
from evaluate import evaluate_seed

class Protocol(unittest.TestCase):
    def test_cfl(self):
        self.assertEqual(score([2,0],[1,1])[0],50)
        self.assertEqual(score([2],[1])[0],0)
        self.assertEqual(score([0],[1])[0],100)
        for x in ([0],[],[float("nan")]):
            self.assertRaises(ValueError,score,[0],x)

    def test_return(self):
        for seed in range(8):
            e,s=scenario(seed)
            trace=[e.step_record((seed+t)%N) for t in range(T)]
            value,r=finish(trace,s)
            self.assertAlmostEqual(-sum(r),value,places=11)

    def test_reference(self):
        _,s=scenario(44)
        self.assertEqual(s,scenario(44)[1])
        self.assertTrue(all(row["mapping"]==NORMAL.tolist() and row["k"]==2 for row in s["reference"]))

    def test_conservation(self):
        e=Env(99)
        for t in range(T):
            q,i,p,m,f,o=e.predict()
            np.testing.assert_allclose(q+f[:,0],e.q+e.arr[t])
            np.testing.assert_allclose(i,e.inv+f[:,:-1]-f[:,1:])
            self.assertTrue((i>=-1e-9).all() and (i<=8+1e-9).all())
            self.assertTrue((p>=f*e.beta-1e-9).all() and (p<=e.pending+f*e.beta+1e-9).all())
            e.step(t%N)

    def test_mapping(self):
        self.assertEqual(set(MAPS[:,0]),{1,2})
        self.assertEqual(set(MAPS[:,1]),{3,4})
        self.assertTrue((MAPS[:,2:]==NORMAL[2:]).all())
        self.assertTrue(np.array_equal(MAPS[::2],MAPS[1::2]))

    def test_actions(self):
        self.assertEqual([decode(k) for k in range(N)],[(a,b) for a in range(8) for b in range(3)])
        for k in (-1,N,2.5):
            self.assertRaises(ValueError,Env(1).step,k)
        e=Env(3)
        for j in range(N):
            f=copy.deepcopy(e)
            out,_=f.step(j)
            self.assertTrue(np.array_equal(f.prev,MAPS[j//3]))
            self.assertAlmostEqual(out[0],e.arr[0]*C["release"][j%3]*0.8)

    def test_fault(self):
        for seed in range(4):
            e=Env(seed)
            expected=Env(seed,False).caps
            expected[:,0]=0
            expected[10:18,1+seed%4]*=.75
            np.testing.assert_array_equal(e.caps,expected)

    def test_nonanticipation(self):
        for t in (0,9,17,39):
            e=Env(6)
            for j in range(t):
                e.step(j%N)
            z,r=e.features(True)
            e.caps[t+1:]=12345
            e.arr[t+1:]=0
            np.testing.assert_array_equal(z,e.features(True)[0])
            for k in range(N):
                f=copy.deepcopy(e)
                f.caps[:]=f.caps[t]
                f.arr[:]=f.arr[t]
                f.t=0
                cost=np.zeros(3)
                for h in range(3):
                    y,o=f.step(k)
                    cost+=.95**h*np.array([o.sum()/50,3-y[-1],f.q/10])
                np.testing.assert_allclose(cost,r[k])

    def test_sampling(self):
        def run():
            torch.manual_seed(42)
            e=Env(6)
            model=networks()
            actions=[]
            for _ in range(T):
                z=torch.from_numpy(e.features(True)[0])
                a=int(torch.distributions.Categorical(logits=policy(model,z,True)).sample())
                actions.append(e.step_record(a))
            return actions
        self.assertEqual(run(),run())

    def test_pairing(self):
        model=networks()
        s=evaluate_seed(16,{"FPR":None,"GRAR":None,MAP:model,PA:model})
        for name,r in s["results"].items():
            e,scene=scenario(16)
            for key in scene:
                self.assertEqual(s[key],scene[key])
            for record in r["trace"]:
                self.assertEqual(e.step_record(record["k"]),{k:v for k,v in record.items() if k!="reward"})

    def test_policy(self):
        z=torch.from_numpy(Env(15).features(False)[0])
        self.assertTrue((z[-72:]==0).all())
        m=networks()
        p=policy(m,z,False).softmax(0)
        target=torch.outer(m[0](z).softmax(0),m[1](z).softmax(0))
        torch.testing.assert_close(p,target.flatten())
        self.assertEqual(choose(Env(1),"FPR"),2)

    def test_against_r17(self):
        import subprocess
        code="""import sys
sys.path.insert(0,'baseline/R17_reward')
from run import Env as Old
from environment import Env, N, T
import numpy as np
for seed in (13,30):
    old,new=Old(seed),Env(seed)
    for t in range(T):
        for a,b in zip(old.features(True),new.features(True)):
            np.testing.assert_array_equal(a,b)
        k=(t*7)%N
        for a,b in zip(old.step(*divmod(k,3))[:2],new.step(k)):
            np.testing.assert_array_equal(a,b)
"""
        subprocess.run([sys.executable,"-B","-c",code],check=True)
