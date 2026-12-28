import unittest,copy
import numpy as np
import torch
from fv02.core import (P,T,C,MAP,SEQ,BASE,FB,MASK,CANON,Env,encode,actors,choose,distribution,
                       registered,training_seeds,global_state,update,scenario,finish,read,Path)
from fv02.policy import inputs,project,risk,feedback_loss,decision,compute,release

same=np.testing.assert_array_equal
class FV02(unittest.TestCase):
    def test_registration(self):
        seeds=registered()
        self.assertEqual(len(seeds),40)
        self.assertEqual(len(training_seeds())*40,32000)
        self.assertFalse(set(seeds)&set(training_seeds()))

    def test_action_pairs(self):
        self.assertEqual([encode(c,b) for c in range(4) for b in range(3)],CANON.tolist())
        self.assertTrue((~MASK[CANON+3]).all())
        self.assertRaises(ValueError,encode,4,0)
        # Legal states from two historical records and four WIN40 trajectories.
        for seed in [9200001,9300001,*registered()[::10]]:
            e,s=scenario(seed)
            if seed>=9400000:
                old=read(Path(f"runs/MECH01/matched/{seed}.json.gz"))["conditions"]["full"]["results"]["GRAR"]["trace"]
            elif seed>=9300000:
                old=read(Path(f"runs/FV01/main/{seed}.json.gz"))["results"]["GRAR"]["trace"]
            else:
                old=read(Path(f"runs/FV01/history/{seed}.json.gz"))["results"]["GRAR"]["trace"]
            alt=copy.deepcopy(e)
            rows,others=[],[]
            for t in range(T):
                for a in (*e.predict(),e.features(True)[1]):
                    same(a[CANON],a[CANON+3])
                k=choose(e,"GRAR")
                self.assertEqual(choose(e,"FPR"),2)
                self.assertEqual(k,old[t]["k"])
                self.assertTrue(MASK[k])
                r=e.step_record(k)
                other=alt.step_record(k+3)
                self.assertEqual(r["output"],old[t]["output"])
                self.assertEqual(r,dict(other,k=k))
                rows.append(r)
                others.append(other)
            self.assertEqual(finish(rows,s),finish(others,s))

    def test_layers_and_no_leakage(self):
        model=actors()
        e=Env(97)
        for j in range(9):
            e.step(8)
        future=copy.deepcopy(e)
        future.caps[10:]=0
        future.arr[10:]=1000
        self.assertEqual(tuple(map(len,inputs(e,1))),(70,33))
        for name in P["models"]:
            k,a,p,q=decision(e,1,model[:2],name)
            k2,b,u,v=decision(future,1,model[:2],name)
            self.assertEqual(k,k2)
            for x,y in zip([*a,p,q],[*b,u,v]):
                self.assertTrue(torch.equal(x,y))
            same(risk(e,name),risk(future,name))
            self.assertEqual([len(a[0]),len(a[1]),len(global_state(e,1))],[74,40,63])
            if name in (MAP,SEQ):
                self.assertFalse(a[0][-4:].any() or a[1][-3:].any())
            self.assertEqual(a[1][-7:-3].sum().item(),int(name!=MAP))

    def test_counterfactual(self):
        e=Env(49)
        e.step(2)
        pending=e.pending.copy()
        self.assertGreater(pending.sum(),0)
        caps,beta=e.caps.copy(),e.beta.copy()
        base,on=project(e,1.)
        _,off=project(e,0.)
        same(on[0],off[0])
        same(off[0],e.predict()[4])
        same(base,e.features(True)[1])
        same(e.pending,pending)
        same(e.caps,caps)
        same(e.beta,beta)
        expected=sum(.95**h*np.maximum(0,off[h]-on[h]).mean(1) for h in (1,2))
        same(expected,feedback_loss(on,off))
        same(expected[CANON].reshape(4,3)+risk(e,BASE),risk(e,FB))
        same(feedback_loss(off,off),np.zeros(24))
        fixture=copy.deepcopy(e)
        fixture.beta[:]=0
        same(risk(fixture,BASE),risk(fixture,FB))

    def test_joint_and_ppo(self):
        counts=[]
        for name in P["models"]:
            torch.manual_seed(42)
            model=actors()
            params=[p for net in model for p in net.parameters()]
            counts.append(sum(p.numel() for p in params))
            opt=torch.optim.Adam(params,lr=.0007)
            rows=[]
            e,s=scenario(75)
            last=1.
            trace=[]
            for t in range(40):
                k,pack,pc,pm=decision(e,last,model[:2],name,True)
                x,y,r,z,c,b,lc,lm=pack
                R=risk(e,name)
                xc,xm=inputs(e,last)
                probs=[]
                for i in range(4):
                    obs,raw=release(xm,R,name,i)
                    probs.append(pc[i]*distribution(model[1],obs,raw).probs.detach())
                self.assertAlmostEqual(float(torch.stack(probs).sum()),1.,places=5)
                self.assertAlmostEqual(float(probs[c][b]),float((lc+lm).exp()),places=5)
                self.assertEqual(k,encode(c,b))
                rows.append((x,y,r,z,torch.from_numpy(global_state(e,last)),c,b,lc,lm,torch.tensor(float(t)),torch.tensor(-1.)))
                trace.append(e.step_record(k))
                last=C["release"][int(b)]
            val,rs=finish(trace,s)
            self.assertLess(abs(val+sum(rs)),1e-10)
            snapshot=copy.deepcopy(rows)
            log=update(model,opt,rows)
            self.assertTrue(all(np.isfinite(list(log.values()))))
            self.assertGreater(log["unclipped_norm"],0)
            for a,b in zip(snapshot,rows):
                for u,v in zip(a,b):
                    self.assertTrue(torch.equal(u,v))
        self.assertEqual(len(set(counts)),1)
