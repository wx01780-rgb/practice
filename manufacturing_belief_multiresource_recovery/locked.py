"""Seal the selected validation checkpoint before materializing any test scenarios."""
import sys, csv, time
from common import *
def lock():
    meta=read('manifest/formal.json')
    assert meta['steps']==100000 and meta['passed'] and meta['seed']==11
    with (OUT/'logs/validation.csv').open() as f:points=list(csv.DictReader(f))
    assert [int(r['step']) for r in points]==list(range(10000,100001,10000))
    assert meta['best_step']==int(min(points,key=lambda r:float(r['mean']))['step'])
    models=[]
    for p in sorted((OUT/'models').glob('*.zip')):
        models.append(dict(file=p.as_posix(),sha256=sha(p),bytes=p.stat().st_size))
    assert len(models)==11
    for pt in points:assert pt['sha256']==sha(OUT/f"models/mask11_{pt['step']}.zip")
    path=f"outputs/models/mask11_{meta['best_step']}.zip"
    assert sha(path)==meta['sha256']
    dump('manifest/models.json',models)
    files=['config.json','engine.py','environment.py','policies.py','world.py','common.py','evaluation.py','train.py','outputs/manifest/greedy.json',path]
    assert not (OUT/'manifest/lock.json').exists()
    dump('manifest/lock.json',dict(checkpoint=path,hashes={f:sha(f) for f in files},sets=list(C['sets'])[2:]))

def test():
    import torch
    from train import predict_batch,MaskablePPO
    from evaluation import methods,world,NAMES,MODEL,EVENTS
    torch.set_num_threads(1)
    seal=read('manifest/lock.json')
    assert all(sha(f)==h for f,h in seal['hashes'].items())
    params=read('manifest/greedy.json')
    model=MaskablePPO.load(seal['checkpoint'],device='cpu')
    dev=world(8100,502)
    methods(dev,params)
    predict_batch(model,[dev])
    manifest=[]
    for label in seal['sets']:
        root,n=C['sets'][label]
        dest='results/'+label+'.csv'
        traces=[world(root,i) for i in range(n)]
        manifest.extend(dict(label=label,root=root,index=z.index,hash=z.digest,
           shock_seconds=int((z.hidden==2).sum()),outage_seconds=int((z.down!=0).sum()),
           concurrent_seconds=sum(int(x).bit_count()>1 for x in z.down)) for z in traces)
        if (OUT/dest).exists():
            with (OUT/dest).open() as f:prev=list(csv.DictReader(f))
            assert len(prev)==n*6 and all(r['hash']==traces[int(r['index'])].digest for r in prev)
            continue
        start=time.perf_counter()
        rows=[]
        for i,z in enumerate(traces):
            rows+=methods(z,params)
            if i%25==0:print(label,i+1,round(time.perf_counter()-start,1),flush=True)
        for i in range(0,n,50):
            rows+=predict_batch(model,traces[i:i+50],True)
        assert len(rows)==n*6
        table(dest,rows)
        print(label,{k:round(float(np.mean([r['total'] for r in rows if r['method']==k])),4) for k in NAMES+[MODEL]},flush=True)
        streams=[]
        for i in range(n):
            streams.append(np.stack([EVENTS.pop((root,i,k)) for k in NAMES+[MODEL]]))
        np.savez_compressed(OUT/f'logs/{label}.npz',events=np.stack(streams))
    table('manifest/test.csv',manifest)
if __name__=='__main__':{'lock':lock,'test':test}[sys.argv[1]]()
