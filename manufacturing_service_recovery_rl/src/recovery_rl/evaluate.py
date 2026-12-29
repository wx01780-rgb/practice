import time,sys,itertools
import numpy as np
import joblib
from . import C,OUT,dump,read,table,sha
from .scenarios import scenario
from .predictor import predict,fit,quality
from .baselines import greedy,grids,score_grid,sample_search,oracle
from .simulator import initial,prepare,apply,legal
from .metrics import record,save,metrics

METHODS=['Reactive','Random-Legal','Static-Warm','Threshold','History-Greedy','Predictive-Rollout','Clairvoyant']
def load_set(label):
    root,n=C['roots'][label]
    return [scenario(root,i) for i in range(n)]

def tune(traces,g):
    result={}
    scores=[]
    for name,grid in zip(['Threshold','History-Greedy'],grids(C)):
        total=np.zeros(len(grid))
        for tr in traces:
            risk=tr.z[:,:,:3].mean(2) if name=='Threshold' else predict(g,tr.z,~tr.down)[:,:,1:9].sum(2)
            total+=score_grid(tr.down,risk,grid)
        result[name]=grid[total.argmin()].tolist()
        scores.extend(dict(method=name,on=x[0],off=x[1],min_stay=x[2],loss=v/len(traces)) for x,v in zip(grid,total))
    table('results/grid.csv',scores)
    dump('manifests/thresholds.json',result)
    return result

def baseline(tr,name,cfg,p,batch_us,ordinal):
    g=np.random.default_rng([994,ordinal])
    s=initial()
    rows=[]
    par=np.array(cfg['History-Greedy'])
    thr=np.array(cfg['Threshold'])
    for t in range(300):
        auto,ev=prepare(s,tr.down[t])
        a=0
        before=time.perf_counter_ns()
        if name=='Random-Legal':a=int(g.choice(np.flatnonzero(legal(s))))
        elif name=='Static-Warm':a=greedy(s,np.ones(4),np.array([0.,-1.,0.]))
        elif name=='Threshold':a=greedy(s,tr.z[t,:,:3].mean(1),thr)
        elif name=='History-Greedy':a=greedy(s,p[t,:,1:9].sum(1),par)
        elif name=='Predictive-Rollout':
            if legal(s).sum()>1:
                a=sample_search(s,p[t],g.random((16,4,2)),par,min(12,300-t))
        elif name=='Clairvoyant':a=oracle(s,tr.down[t:t+12],par)
        else:assert name=='Reactive'
        us=(time.perf_counter_ns()-before)/1000
        if name in ('History-Greedy','Predictive-Rollout'):us+=batch_us
        assert legal(s)[a]
        losses=apply(s,a,auto)
        info=dict(modes=s[:8],action=a,invalid=False,losses=losses,evicted=ev,auto=auto)
        rows.append(record(info,a,us,-sum(losses)/88))
    return save(tr,name,rows)

def evaluate(traces,g,cfg,file):
    rows=[]
    for i,tr in enumerate(traces):
        p=None
        if tr.root<3000 or not all((OUT/'raw'/str(tr.root)/name/f'{i}.npz').exists() for name in METHODS):
            start=time.perf_counter_ns()
            p=predict(g,tr.z,~tr.down)
            batch_us=(time.perf_counter_ns()-start)/300000
        for name in METHODS:
            path=OUT/'raw'/str(tr.root)/name/f'{i}.npz'
            if tr.root>=3000 and path.exists():
                rows.append(metrics(tr,np.load(path)['steps'],name))
            else:
                rows.append(baseline(tr,name,cfg,p,batch_us,i))
        if i%25==0:print(file,i+1,flush=True)
    table('results/'+file+'.csv',rows)
    result={name:float(np.mean([r['loss'] for r in rows if r['method']==name])) for name in METHODS}
    print(file,result,flush=True)
    return rows,result

def audit():
    val=load_set('validation')
    path=OUT/'checkpoints/hist.joblib'
    g=joblib.load(path) if path.exists() else fit()
    quality(g,val,'predictor')
    cfg=tune(val,g)
    print('selected',cfg,flush=True)
    tr=scenario(1200,0)
    for name in METHODS:baseline(tr,name,cfg,predict(g,tr.z,~tr.down),0,0)
    rows,means=evaluate(val,g,cfg,'audit')
    for name in cfg:
        import csv
        with (OUT/'results/grid.csv').open() as f:assert means[name]==min(float(x['loss']) for x in csv.DictReader(f) if x['method']==name)
    dump('manifests/audit.json',dict(means=means,hist=sha(path),config=sha('configs/base.json'),thresholds=sha(OUT/'manifests/thresholds.json')))
if __name__=='__main__':
    if sys.argv[1:]==['audit']:audit()
    else:raise SystemExit('use audit')
