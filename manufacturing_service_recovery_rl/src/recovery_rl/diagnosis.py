"""Read-only validation diagnosis. Reconstruct every decision from its log."""
import numpy as np
import csv
from collections import Counter
from . import OUT,table,read,dump
from .simulator import initial,prepare,apply,observe
from .recurrent import run
from .scenarios import scenario

def diagnose():
    from sb3_contrib import RecurrentPPO
    import torch
    torch.set_num_threads(1)
    info=read('manifests/rp11.json')
    traces=[scenario(2000,i) for i in range(50)]
    for step in sorted({info['best_step'],50000}):
        model=RecurrentPPO.load(OUT/'checkpoints'/f'rp11_{step}.zip',device='cpu')
        tag='RP'+str(step)
        rows=run(model,traces,tag,True)
        with (OUT/f'results/val_{step}.csv').open() as f:
            orig=list(csv.DictReader(f))
        assert len(orig)==len(rows)
        tally=Counter()
        counts=Counter()
        valid=Counter()
        for tr,r,old in zip(traces,rows,orig):
            assert r['loss']==int(old['loss']) and tr.digest==old['hash']
            data=np.load(OUT/'raw'/'2000'/tag/f'{tr.index}.npz')['steps'].astype(int)
            s=initial()
            for t,x in enumerate(data):
                auto,evicted=prepare(s,tr.down[t])
                assert (auto,evicted)==(x[10],x[11])
                obs=observe(s,tr.z[t],t)
                assert (obs>=0).all() and (obs<=1).all()
                a,real=map(int,x[8:10])
                counts[a]+=1
                valid[real]+=1
                assert real==(a if obs[99+a] else 0)
                if obs[100:108].any():tally['can_pre']+=1
                if obs[108:].any():tally['can_release']+=1
                if real==0:
                    if a==0:reason='hold'
                    elif a>8:reason='release_not_warm'
                    elif not obs[4+6*((a-1)//2)]:reason='pre_down'
                    elif s[a-1]:reason='pre_already_occupied'
                    elif obs[97]>0:reason='pre_engine_busy'
                    elif obs[96]==0:reason='pre_full'
                    else:reason='pre_waiting'
                    tally[reason]+=1
                elif real<=8:tally['high_pre' if real%2 else 'ordinary_pre']+=1
                else:tally['release']+=1
                assert apply(s,real,auto)==tuple(x[12:15]) and np.array_equal(s[:8],x[:8])
        assert sum(counts.values())==15000
        summary=dict(steps=step,observations=15000,submitted=dict(counts),effective=dict(valid),reasons=dict(tally))
        dump(f'results/actions_{step}.json',summary)
        print(summary,flush=True)
if __name__=='__main__':diagnose()
