from . import C,table,dump
from .simulator import initial,prepare,legal,apply
from .env import Recovery
from .scenarios import scenario
import numpy as np

def example(real,pre):
    s=initial()
    losses=np.zeros(3,int)
    for t in range(-8,21):
        auto,_=prepare(s,np.array([real and 0<=t<20,0,0,0]))
        a=0
        if pre:
            a={-8:1,-4:2}.get(t,0)
            if not real:a={0:9,1:10}.get(t,a)
        assert legal(s)[a]
        losses+=apply(s,a,auto)
    return losses.tolist()

def audit():
    rows=[]
    signal=[[],[]]
    e=Recovery()
    root,n=C['roots']['development']
    for i in range(n):
        tr=scenario(root,i)
        assert tr.digest==scenario(root,i).digest
        o,_=e.reset(options={'trace':tr})
        rng=np.random.default_rng([951,i])
        loss=full=blocked=evictions=0
        for t in range(300):
            assert e.observation_space.contains(o)
            modes=e.s[:8]
            full+=int(np.count_nonzero(modes)==4)
            blocked+=int(np.any((modes==0)&np.repeat(tr.down[t],2)))
            a=int(rng.choice(np.flatnonzero(o[99:]))) if i<100 else 0
            o,r,done,cut,b=e.step(a)
            assert not b['invalid'] and done==(t==299) and not cut
            assert (b['modes']==1).sum()<=1 and np.count_nonzero(b['modes'])<=4
            evictions+=int(b['evicted']>=0)
            loss+=sum(b['losses'])
        counts=np.bincount([x[1] for x in tr.events],minlength=3)
        overlap=np.bincount(tr.down.sum(1),minlength=5)
        d=[]
        for j,k,a,b,c in tr.events:
            if k!=2:
                signal[k].extend(tr.z[a:b,j,:3].mean(1))
                d.append(b-a)
        rows.append(dict(index=i,root=root,hash=tr.digest,method='Random-Legal' if i<100 else 'Reactive',
             gradual=counts[0],false=counts[1],sudden=counts[2],outages=int((tr.down[1:]&~tr.down[:-1]).sum()),
             warning_lengths=' '.join(map(str,d)),full=full,blocked=blocked,evicted=evictions,loss=loss,
             **{'concurrent'+str(j):v for j,v in enumerate(overlap)}))
    table('results/development.csv',rows)
    def total(k):return int(sum(r[k] for r in rows))
    h=[np.histogram(z,bins=50,range=(0,1))[0]/len(z) for z in signal]
    out=dict(examples=[example(True,False),example(True,True),example(False,True)],
             telemetry_histogram_overlap=float(np.minimum(*h).sum()),mean_warning=float(np.mean([int(s) for r in rows for s in r['warning_lengths'].split()])),
             simultaneous_seconds=[total('concurrent'+str(j)) for j in range(5)],
             ranges=[[min(x),max(x)] for x in [[r['loss'] for r in rows[a:a+100]] for a in (0,100)]],
             **{k:total(k) for k in ('gradual','false','sudden','outages','full','blocked','evicted')})
    print(out)
    dump('results/development.json',out)
if __name__=='__main__':audit()
