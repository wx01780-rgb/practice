"""One clean end-to-end run in a new directory. Existing results are kept intact."""
import csv,sys,os,subprocess,datetime,concurrent.futures
from pathlib import Path
import numpy as np
os.chdir(Path(__file__).resolve().parents[1])
exp="repeat-"+datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
env=dict(os.environ,EXPERIMENT=exp,REPORTS=f"reports/{exp}",PYTHONUTF8="1")
def run(*args):
    subprocess.run([sys.executable,"-B",*args],env=env,check=True)
def evaluate(group):
    run("evaluate.py",group)
run("scripts/audit.py")
run("-m","unittest","discover","-s","tests","-v")
run("train_mappo.py")
run("train_pa_mappo.py")
for group in ["archive","history","main"]:
    evaluate(group)
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(evaluate,["rule","capacity","arrivals","duration"]))
run("analyze.py")
for directory in ("runs","reports"):
    base=Path(directory)/"FV01"
    for p in base.rglob("*.csv"):
        trial=base.parent/exp/p.relative_to(base)
        with p.open() as left, trial.open() as right:
            for l,r in zip(csv.reader(left),csv.reader(right),strict=True):
                for x,y in zip(l,r,strict=True):
                    if x!=y:
                        np.testing.assert_allclose(float(x),float(y),rtol=0,atol=1e-9)
print("All CSV records reproduced:",exp)
