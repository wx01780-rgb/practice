import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import json,csv,hashlib
C=json.loads(Path('configs/base.json').read_bytes())
OUT=Path('outputs')
for d in ('raw','manifests','logs','results','checkpoints','replay','figures'):
    (OUT/d).mkdir(exist_ok=True,parents=True)

def dump(p,obj):
    (OUT/p).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')

def read(p):
    return json.loads((OUT/p).read_bytes())

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def table(p,rows):
    with (OUT/p).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
