"""Causal feature construction. Fit only on namespace 1100."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score,brier_score_loss
import joblib,time
from . import C,OUT,table
from .scenarios import scenario

def features(z):
    # time t row ends with z[t], including when computing many query rows at once
    x=sliding_window_view(np.pad(z,((11,0),(0,0),(0,0))),12,axis=0)
    slope=np.arange(-5.5,6,dtype=np.float32)/143
    return np.concatenate([x.reshape(len(z),4,-1),z,x.mean(-1),x.std(-1),x@slope],axis=2)

def examples(tr):
    y=sliding_window_view(tr.down[1:],12,axis=0)
    hit=np.where(y.any(-1),y.argmax(-1)+1,0)
    ok=~tr.down[:-12]
    return features(tr.z)[:-12][ok],hit[ok]

def predict(model,z,available):
    result=np.zeros((*available.shape,13))
    x=features(z)
    if available.any():result[available]=model.predict_proba(x[available])
    return result

def fit():
    cfg=C['hist'].copy()
    cfg.pop('window')
    g=HistGradientBoostingClassifier(**cfg,max_bins=128,early_stopping=False)
    root,n=C['roots']['supervised']
    manifest=[]
    xs,ys=[],[]
    for i in range(n):
        tr=scenario(root,i)
        manifest.append(dict(root=root,index=i,hash=tr.digest))
        x,y=examples(tr)
        xs.append(x)
        ys.append(y)
    table('manifests/supervised.csv',manifest)
    x,y=np.concatenate(xs),np.concatenate(ys)
    del xs,ys
    print('fit',x.shape,np.bincount(y),flush=True)
    start=time.perf_counter()
    g.fit(x,y)
    print('fit seconds',time.perf_counter()-start,flush=True)
    assert np.array_equal(g.classes_,np.arange(13))
    joblib.dump(g,OUT/'checkpoints/hist.joblib',compress=3)
    return g

def quality(g,traces,file):
    x,y=map(np.concatenate,zip(*(examples(t) for t in traces)))
    p=g.predict_proba(x)
    out=[]
    for h in [4,8,12]:
        pred=p[:,1:h+1].sum(1)
        label=(y>0)&(y<=h)
        bins=np.minimum((pred*10).astype(int),9)
        ece=sum(abs((pred-label)[bins==b].sum()) for b in range(10))/len(y)
        out.append(dict(root=traces[0].root,h=h,n=len(y),rate=label.mean(),mean=pred.mean(),
              brier=brier_score_loss(label,pred),pr_auc=average_precision_score(label,pred),ece=ece))
    table('results/'+file+'.csv',out)
    print(out,flush=True)
