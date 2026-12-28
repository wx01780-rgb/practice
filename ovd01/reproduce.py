"""Replay to a new directory. No training or model selection is performed."""
import datetime,sys,subprocess,os,shutil,gzip
from pathlib import Path
from .core import verify,OUT

def main():
    verify()
    dest=Path("reports")/datetime.datetime.now().strftime("OVD01-verify-%Y%m%d-%H%M%S-%f")
    dest.mkdir()
    env=dict(os.environ,OVD_DIR=str(dest),OPENBLAS_NUM_THREADS="1",PYTHONUTF8="1")
    def run(*args):
        subprocess.run([sys.executable,"-B","-m",*args],env=env,check=True)
    run("ovd01.core")
    if "--from-records" in sys.argv:
        for group in ("labels","online"):
            shutil.copytree(OUT/group,dest/group)
    else:
        run("ovd01.labels")
        run("ovd01.online")
    run("unittest","discover","-s","tests","-p","test_ovd01.py","-v")
    for name in ("analysis","statistics","cases","figures"):
        run("ovd01."+name)
    files=sorted(p for p in OUT.rglob("*") if p.suffix in {".csv",".gz",".svg"})
    def content(p):
        b=p.read_bytes()
        if p.suffix==".gz":
            return gzip.decompress(b)
        return b.replace(b"\r\n",b"\n")
    for p in files:
        assert content(p)==content(dest/p.relative_to(OUT)),p
    print(f"{len(files)} artifacts matched at {dest}")
if __name__=="__main__":
    main()
