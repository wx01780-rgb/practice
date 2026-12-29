from pathlib import Path
import csv,json,hashlib,os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[k]='1'
import numpy as np
from numba import njit
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha('config.json')=='ec9d5ecfea9e630ba287f7d8d0320e0771b82a000534482f5081bdc8f454aa3c'
C=json.loads(Path('config.json').read_bytes())
OUT=Path('outputs')
for d in ['logs','models','results','figures','manifest']:
    (OUT/d).mkdir(exist_ok=True,parents=True)
def dump(p,x):(OUT/p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def read(p):return json.loads((OUT/p).read_bytes())
def table(p,rows):
    with (OUT/p).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def arr(k):return np.array(C[k],float)
PH=arr('hidden')
PT=arr('phase')
HAZ=arr('hazard')
MU=arr('mu')
SD=arr('sigma')
EFF=arr('load_effect')
W=arr('weights').T.copy()
D=arr('demand').astype(np.int32)
CAP=arr('capacity').astype(np.int32)
PRICE=1.5*(D[:,None,:]/CAP).sum(2)
MINPRICE=PRICE.min(1)
def spec(root):
    rates=arr('rates')
    if root==8600:rates*=arr('load_scale')[:,None]
    im=arr('image')*(C['image_scale'] if root==8700 else 1.)
    L=np.clip(np.ceil(im[:,None]/CAP[:,2]),2,8).astype(np.int32)
    return rates.T.copy(),L,L.min(1)
