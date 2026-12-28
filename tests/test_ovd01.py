import unittest,copy
import numpy as np
import torch
from dataclasses import fields
from ovd01.core import (OUT,K,verify,Env,read,load,pre,breakdown,canon,score,EPS)
from ovd01.labels import suffix
from ovd01.online import Now,snapshot,scores,horizon,held

class TestOVD(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        verify()
        cls.scenes=read(OUT/"states.json.gz")
        cls.nets=load()

    def test_full_replay_and_aliases(self):
        from learning import choose,PA
        r17=load(True)
        for scene in self.scenes:
            e=Env(scene["seed"])
            ys=[]
            for state in scene["states"]:
                for a in e.predict():
                    np.testing.assert_allclose(a[K],a[K+3],atol=EPS,rtol=0)
                k,parts=breakdown(e,self.nets)
                self.assertEqual(k,choose(e,PA,r17))
                self.assertEqual(parts,state["parts"])
                self.assertEqual(k,state["original_k"])
                self.assertEqual(canon(k),state["canonical_k"])
                ys.append(e.step(k)[0][-1])
            self.assertAlmostEqual(score(ys,scene["reference_y"])[0],scene["CFL"],places=10)

    def test_suffix_shared_prefix_and_denominator(self):
        scene=self.scenes[0]
        e=Env(scene["seed"])
        ref=scene["reference_y"]
        for t,state in enumerate(scene["states"]):
            if t in (0,17,38,39):
                prefix=[r["after"]["output"][-1] for r in scene["states"][:t]]
                for k in K:
                    for mode in (False,True):
                        r=suffix(e,k,scene,self.nets,mode)
                        y=prefix+r["terminal"]
                        self.assertAlmostEqual(r["CFL"],100*sum(max(b-a,0) for a,b in zip(y,ref))/sum(ref),places=10)
                        if k==state["canonical_k"]:
                            self.assertAlmostEqual(r["CFL"],scene["CFL"],places=10)
                        self.assertEqual(pre(e)["t"],t)
                self.assertEqual(pre(e),{k:state[k] for k in pre(e)})
            e.step(state["original_k"])

    def test_no_future_or_identifier(self):
        self.assertEqual({f.name for f in fields(Now)},set("t q inv pending prev cap arrival w bg beta".split()))
        scene=self.scenes[1]
        for t in (0,9,17,38,39):
            e=Env(scene["seed"])
            for s in scene["states"][:t]:
                e.step(s["original_k"])
            a=snapshot(e)
            before=scores(a,self.nets)
            e.arr[t+1:]=np.nan
            e.caps[t+1:]=np.nan
            e.seed=0
            e.deg=99
            e.reference=[np.nan]
            e.future_actions=[np.nan]
            b=snapshot(e)
            self.assertEqual(a,b)
            self.assertFalse(hasattr(held(b),"deg"))
            self.assertFalse(hasattr(held(b),"seed"))
            self.assertEqual(before,scores(b,self.nets))
            self.assertFalse(hasattr(a,"__dict__"))

    def test_terminal_cut(self):
        self.assertEqual([horizon(t,16) for t in (0,25,38,39)],[16,15,2,1])
        e=Env(self.scenes[2]["seed"])
        for s in self.scenes[2]["states"][:39]:
            e.step(s["original_k"])
        z=scores(snapshot(e),self.nets)
        for k,v in z.items():
            np.testing.assert_allclose(v,z["mix3" if "mix" in k else "gap3"],atol=EPS,rtol=0)
        self.assertGreater(np.max(np.abs(np.array(z["mix3"])-e.features(True)[1][K] @ np.array([1,1,.5])/(1+.95+.95**2))),EPS)

    def test_all_stored_labels(self):
        for scene in self.scenes:
            docs=read(OUT/"labels"/f'{scene["seed"]}.json.gz')
            for t,rows in enumerate(docs["labels"]):
                self.assertEqual([r["k"] for r in rows],K.tolist())
                old=scene["states"][t]["canonical_k"]
                for r in rows:
                    for mode in ("closed","fixed"):
                        d=r[mode]
                        if r["k"]==old:
                            self.assertAlmostEqual(d["CFL"],scene["CFL"],places=10)
                        ys=[s["after"]["output"][-1] for s in scene["states"][:t]]+d["terminal"]
                        self.assertEqual(len(ys),40)
                        self.assertAlmostEqual(score(ys,scene["reference_y"])[0],d["CFL"],places=10)
