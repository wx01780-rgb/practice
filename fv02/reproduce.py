"""From repository root: python -m fv02.reproduce [--verify-only]."""
from pathlib import Path
import sys,os,csv,datetime,subprocess
import numpy as np
from .core import P,registered

def main():
    registered()
    from .experiment import DEV,GROUPS
    stamp="FV02-repeat-"+datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    env=dict(os.environ,FV02_REPORT=f"reports/{stamp}",PYTHONUTF8="1",EXPERIMENT="FV01")
    env.pop("FV02_OUT",None)
    def call(*args):
        subprocess.run([sys.executable,"-B","-m",*args],check=True,env=env)
    def gate():
        call("unittest","discover","-s","tests","-v")
    gate()
    verify_only="--verify-only" in sys.argv
    if not verify_only:
        env["FV02_OUT"]=f"runs/{stamp}"
        for n in P["models"]:
            call("fv02.train",n)
        call("fv02.experiment","freeze")
        gate()
        call("fv02.experiment",DEV)
        call("fv02.experiment","select")
        gate()
        for g in GROUPS:
            call("fv02.experiment",g)
    else:
        from .experiment import verify_training
        for n in P["models"]:
            verify_training(n)
    call("fv02.stats")
    call("fv02.figures")
    for parent in (["reports"] if verify_only else ["runs","reports"]):
        original=Path(parent)/"FV02"
        for p in original.rglob("*.csv"):
            new=original.parent/stamp/p.relative_to(original)
            with p.open() as f,new.open() as h:
                for a,b in zip(csv.reader(f),csv.reader(h),strict=True):
                    for x,y in zip(a,b,strict=True):
                        if x!=y:
                            np.testing.assert_allclose(float(x),float(y),atol=1e-9,rtol=0)
    print("CSV checks passed",stamp)

if __name__=="__main__":
    main()
