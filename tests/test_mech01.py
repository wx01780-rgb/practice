import unittest
import numpy as np
import torch
from environment import Env as Frozen, C,T,N,MAPS
from learning import policy,networks,finish
from mech01.dynamics import Env,scenario
from mech01.agent import observe,logits,MAP,PA,GUIDE,INPUT,SWITCH

GAINS=(0.,.5,1.)
same=np.testing.assert_array_equal

def replay(seed,g,actions):
    e,s=scenario(seed,g)
    tr=[e.step_record(k) for k in actions]
    value,rs=finish(tr,s)
    return tr,value,rs

class Mechanism(unittest.TestCase):
    def test_initial(self):
        for seed in (1,2,3,4):
            a=Frozen(seed)
            for g in GAINS:
                b=Env(seed,True,g)
                for key in ("arr","w","bg","beta","caps","q","inv","prev","pending","mapping","routing"):
                    same(getattr(a,key),getattr(b,key))
                self.assertEqual(a.deg,b.deg)
                same(a.features(False)[0],b.features(False)[0])

    def test_fault(self):
        for g in GAINS:
            for seed in range(4):
                e=Env(seed,True,g)
                caps=Env(seed,False,g).caps
                caps[:,0]=0
                caps[10:18,1+seed%4]*=.75
                same(caps,e.caps)

    def test_recursion_with_backlog(self):
        for g in GAINS:
            e=Env(300,True,g)
            e.pending[:]=120.
            before=e.pending.copy()
            r=e.step_record(5)
            spare=np.maximum(0,e.caps[0]-e.bg)
            for j,k in enumerate(r["mapping"]):
                used=min(before[j],spare[k])
                spare[k]-=used
                before[j]-=used
            same(before,r["remain"])
            self.assertGreater(sum(before),0.)
            same(before+g*(np.array(r["output"])*e.beta),e.pending)

    def test_actions_and_capacity(self):
        for g in GAINS:
            e=Env(99,True,g)
            a=Frozen(99)
            for idx in (0,1,3,4,5):
                same(e.predict()[idx],a.predict()[idx])
            same(e.mapping,MAPS[np.arange(24)//3])
            self.assertRaises(ValueError,e.step,24)

    def test_reference(self):
        for g in GAINS:
            e,s=scenario(138,g)
            self.assertEqual(s["g"],s["reference_g"])
            ref=Env(138,False,g)
            for key in ("arr","beta","w","bg"):
                same(getattr(e,key),getattr(ref,key))
            self.assertEqual(s["reference"],[ref.step_record(2) for t in range(T)])

    def test_deterministic(self):
        for g in GAINS:
            a=[(j*11)%N for j in range(T)]
            self.assertEqual(replay(402,g,a),replay(402,g,a))

    def test_cfl(self):
        for g in GAINS:
            tr,c,r=replay(121,g,[i%24 for i in range(T)])
            self.assertLessEqual(abs(sum(r)+c),1e-10)

    def test_no_rewrite(self):
        actions=[i%N for i in range(T)]
        for g in GAINS:
            tr,_,_=replay(501,g,actions)
            self.assertEqual([r["k"] for r in tr],actions)
            same([r["mapping"] for r in tr],MAPS[np.array(actions)//3])

    def test_timing(self):
        runs=[replay(321,g,[2]*T)[0] for g in GAINS]
        off=runs[0]
        for g,tr in zip(GAINS,runs):
            for key in ("output","load","spare_after_pending","remain"):
                same(off[0][key],tr[0][key])
            expected=off[1]["load"]+np.bincount(tr[1]["mapping"],weights=tr[0]["generated"],minlength=5)
            np.testing.assert_allclose(expected,tr[1]["load"],rtol=0,atol=1e-10)
            if g>0:
                self.assertGreater(sum(tr[0]["generated"]),0)
                self.assertLess(sum(tr[1]["spare_after_pending"]),sum(off[1]["spare_after_pending"]))

    def test_no_future(self):
        for g in GAINS:
            e=Env(411,True,g)
            for _ in range(9):
                e.step(0)
            z,r=e.features(True)
            e.arr[10:]=1000.
            e.caps[10:]=0.
            same(z,e.features(True)[0])
            same(r,e.features(True)[1])

    def test_frozen_equivalence(self):
        e,a=Env(7),Frozen(7)
        for i in range(T):
            same(e.features(True)[0],a.features(True)[0])
            for x,y in zip(e.predict(),a.predict(),strict=True):
                same(x,y)
            e.step(i%N)
            a.step(i%N)

    def test_switches(self):
        torch.manual_seed(42)
        m=networks()
        e=Env(241)
        z,r=observe(e,PA)
        for name,(use,guide) in SWITCH.items():
            x,y=observe(e,name)
            same(x.numpy(),e.features(use)[0])
            expected=policy(m,x,False)
            if guide:
                same(r.numpy(),y.numpy())
                expected=expected-4*(r @ torch.tensor([1.,1.,.5]))
            self.assertTrue(torch.equal(logits(m,x,y,name),expected))
        self.assertTrue(torch.equal(policy(m,z,True),logits(m,z,r,PA)))
        x,y=observe(e,GUIDE)
        self.assertTrue(torch.count_nonzero(x[-72:])==0 and torch.count_nonzero(y)>0)
