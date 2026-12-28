import unittest,hashlib,json
from pathlib import Path
import numpy as np
from fv02.core import ROOT,registered,read,sha,P,STEPS
from fv02.experiment import verify,selection,entry,model,scenario,rollout,OLD
from learning import load,PA

class Gate(unittest.TestCase):
    def test_frozen(self):
        lock=verify()
        for name in P["models"]:
            self.assertEqual(len(lock["weights"][name]),3)
            for t in STEPS:
                self.assertEqual(len(model(name,t)),2)
        if (ROOT/"choice.json").exists():
            self.assertEqual(selection(),json.loads((ROOT/"choice.json").read_bytes()))

    def test_fv01_and_rules(self):
        # Historical replay checks, prior to development scoring.
        for seed in registered()[::10]:
            archived=read(Path(f"runs/MECH01/matched/{seed}.json.gz"))["conditions"]["full"]
            for name in ("FPR","GRAR",OLD):
                e,s=scenario(seed)
                item=rollout(e,s,name,load(PA) if name==OLD else None)
                old=archived["results"][PA if name==OLD else name]
                self.assertAlmostEqual(item["CFL"],old["CFL"],places=10)
                for a,b in zip(item["trace"],old["trace"],strict=True):
                    for k in a:
                        self.assertEqual(a[k],b[k])

    def test_training_records(self):
        from fv02.core import training_seeds
        for n in P["models"]:
            cfg=json.loads((entry(n)/"config.json").read_bytes())
            self.assertEqual(cfg["scenario_order"],training_seeds())
            self.assertEqual(sum(cfg["parameters"]),24520)
            for b in (10,100,200):
                obj=read(entry(n)/f"{b}.json.gz")[-1]
                self.assertLess(abs(sum(r["reward"] for r in obj["trace"])+obj["CFL"]),1e-10)
