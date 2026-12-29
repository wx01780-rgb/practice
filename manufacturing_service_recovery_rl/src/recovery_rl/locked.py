"""One pass on each test namespace after validation and model freeze."""
from . import C,OUT,read,table,sha,dump
from .evaluate import load_set,evaluate,quality
from .recurrent import run
import joblib,torch,sys
from sb3_contrib import RecurrentPPO

def lock():
    meta=read('manifests/rp11.json')
    assert not meta['extension_signal'],'Review extension rule before unlocking'
    assert not (OUT/'manifests/lock.json').exists()
    audit=read('manifests/audit.json')
    assert audit['config']==sha('configs/base.json') and audit['hist']==sha(OUT/'checkpoints/hist.joblib')
    assert audit['thresholds']==sha(OUT/'manifests/thresholds.json')
    steps=meta['best_step']
    ckpt=f'outputs/checkpoints/rp11_{steps}.zip'
    assert meta['best']==sha(ckpt)
    paths=['configs/base.json',ckpt,'outputs/checkpoints/hist.joblib','outputs/manifests/thresholds.json']
    dump('manifests/lock.json',dict(best=steps,files={p:sha(p) for p in paths},test=['ID','noise','false','overlap','abrupt']))

def test_group(label):
    torch.set_num_threads(1)
    info=read('manifests/lock.json')
    assert all(sha(p)==h for p,h in info['files'].items())
    step=info['best']
    traces=load_set(label)
    manifest=[dict(label=label,root=tr.root,index=tr.index,hash=tr.digest) for tr in traces]
    path='results/paired_'+label+'.csv'
    if (OUT/path).exists():
        import csv
        with (OUT/path).open() as f:prior=list(csv.DictReader(f))
        assert len(prior)==len(traces)*8
        assert all(r['hash']==traces[int(r['index'])].digest for r in prior)
        return manifest
    g=joblib.load(OUT/'checkpoints/hist.joblib')
    quality(g,traces,'forecast_'+label)
    rows,_=evaluate(traces,g,read('manifests/thresholds.json'),'base_'+label)
    m=RecurrentPPO.load(OUT/'checkpoints'/f'rp11_{step}.zip',device='cpu')
    scores=run(m,traces,'RP11',True)
    print(label,'RP11',len(scores),sum(r['loss'] for r in scores)/len(scores),flush=True)
    table(path,rows+scores)
    return manifest

def test():
    from concurrent.futures import ProcessPoolExecutor
    labels=read('manifests/lock.json')['test']
    with ProcessPoolExecutor(max_workers=3) as workers:
        batches=list(workers.map(test_group,labels))
    table('manifests/test.csv',sum(batches,[]))

def extra():
    # Replay only. Never change the selected checkpoint using these runs.
    torch.set_num_threads(1)
    traces=load_set('ID')
    for step in (5000,25000,50000):
        m=RecurrentPPO.load(OUT/'checkpoints'/f'rp11_{step}.zip',device='cpu')
        run(m,traces,'RP'+str(step),True)
        print('replay',step,flush=True)
if __name__=='__main__':
    {'lock':lock,'test':test,'extra':extra}[sys.argv[1]]()
