"""Portable, offline player built strictly from saved event records."""
from pathlib import Path
import gzip,json,base64,hashlib
import pandas as pd
import numpy as np
from . import C,OUT,read,table
from .scenarios import scenario
from .metrics import metrics

def main():
    config=read('manifests/replay.json')
    config['step']=read('manifests/lock.json')['best']
    data=[]
    records=[]
    examples=[]
    for label in read('manifests/lock.json')['test']:
        root,n=C['roots'][label]
        df=pd.read_csv(OUT/f'results/paired_{label}.csv').set_index(['method','index'])
        methods=list(df.index.get_level_values(0).unique())
        if label=='ID':methods+=['RP5000','RP25000','RP50000']
        for i in range(n):
            tr=scenario(root,i)
            assert tr.digest==scenario(root,i).digest
            item=dict(root=root,i=i,h=tr.digest,z=np.rint(tr.z*1000).astype(int).tolist(),
                d=tr.down.astype(int).tolist(),events=tr.events,m={})
            for k in methods:
                path=OUT/'raw'/str(root)/k/f'{i}.npz'
                a=np.load(path)['steps']
                m=metrics(tr,a,k)
                if (k,i) in df.index:
                    row=df.loc[(k,i)]
                    for key,v in m.items():
                        if key in ('method','index','train_seed','delays','lead_to_takeover','false_delays'):continue
                        if v is None:assert pd.isna(row[key])
                        elif isinstance(v,str):assert v==row[key]
                        else:assert np.isclose(v,row[key]),(k,i,key,v,row[key])
                raw=a[:,:15].astype(np.int16)
                item['m'][k]=raw.tolist()
                records.append(dict(root=root,index=i,method=k,hash=tr.digest,loss=m['loss'],
                     event_sha256=hashlib.sha256(raw.tobytes()).hexdigest()))
                if root==3000 and i in (0,config['median'],config['worst']) and k in ('Reactive','RP11',config['strongest']):
                    for t,r in enumerate(raw):
                        j=(r[9]-1)//2
                        due=next((d for n0,k0,_,d,_ in tr.events if n0==j and k0!=1 and t<d<300),None)
                        lead=due-t if 1<=r[9]<=8 and due is not None else None
                        examples.append(dict(index=i,method=k,t=t,submitted=r[8],effective=r[9],cold_id=r[10],evicted=r[11],
                            modes=' '.join(map(str,r[:8])),weighted=r[12],ordinary_loss=r[13],starts=r[14],next_fault_lead=lead))
            data.append(item)
        print('rechecked',label,n,flush=True)
    table('manifests/events.csv',records)
    table('results/decisions.csv',examples)
    payload=json.dumps(dict(config=config,items=data),separators=(',',':')).encode()
    blob=base64.b64encode(gzip.compress(payload,compresslevel=5,mtime=0)).decode()
    html=Path(__file__).with_name('player.html').read_text(encoding='utf8')
    (OUT/'replay/index.html').write_text(html.replace('%%PAYLOAD%%',blob),encoding='utf8',newline='\n')
if __name__=='__main__':main()
