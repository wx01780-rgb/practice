"""Rebuild in a separate directory. Use from repository root."""
from pathlib import Path
import os,sys,subprocess,datetime,csv,gzip
import numpy as np

def main():
    exp="MECH01-repeat-"+datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    env=dict(os.environ,MECH_OUTPUT="runs/"+exp,MECH_REPORTS="reports/"+exp,PYTHONUTF8="1")
    def call(*args):
        subprocess.run([sys.executable,"-B",*args],env=env,check=True)
    call("-m","mech01.audit")
    call("-m","unittest","discover","-s","tests","-v")
    for stage,models in (("replay",()),("matched",("map0","pa0")),("diagnostics",("input","guide"))):
        for model in models:
            call("-m","mech01.run",model)
        call("-m","mech01.run",stage)
        call("-m","mech01.check",stage)
    call("-m","mech01.stats")
    call("-m","mech01.figures")
    for root in ["runs","reports"]:
        base=Path(root)/"MECH01"
        for f in base.rglob("*.csv"):
            trial=base.parent/exp/f.relative_to(base)
            with f.open() as left,trial.open() as right:
                for a,b in zip(csv.reader(left),csv.reader(right),strict=True):
                    for x,y in zip(a,b,strict=True):
                        if x!=y:
                            np.testing.assert_allclose(float(x),float(y),atol=1e-9,rtol=0)
    print("All CSV values reproduced",exp)

if __name__=="__main__":
    main()
