"""Replay archived actions in the common engine. Do not resample policies."""
from common import *
from engine import initial,prepare,apply,eligible,cost
from world import world

@njit(cache=True)
def replay_steps(stage,down,gain,jobs,early,rates,L,events):
    for method in range(6):
        x=initial()
        for t in range(300):
            event=events[method,t]
            auto,ev=prepare(x,down[t],stage[t],gain[t],rates,L)
            assert (auto==event[1]) and (ev==event[2])
            a=int(event[0])
            assert eligible(x,a)
            apply(x,a,L)
            f,u,b=cost(x,stage[t],jobs[t],early[t],auto,a)
            assert f==event[7] and abs(u-event[8])<1e-10 and b==event[9]

def main():
    import torch
    from train import MaskablePPO,predict_batch
    torch.set_num_threads(1)
    info=read('manifest/lock.json')
    assert all(sha(f)==h for f,h in info['hashes'].items())
    for model in read('manifest/models.json'):assert sha(model['file'])==model['sha256']
    chosen=MaskablePPO.load(info['checkpoint'],device='cpu')
    val=[world(8200,i) for i in range(50)]
    costs,_=predict_batch(chosen,val)
    with (OUT/'logs/validation_episodes.csv').open() as f:
        ref=[float(r['total']) for r in csv.DictReader(f) if int(r['step'])==read('manifest/formal.json')['best_step']]
    np.testing.assert_allclose(costs,ref,rtol=0,atol=1e-8)
    print('Selected model matches 50 validation losses')
    for key in info['sets']:
        root,n=C['sets'][key]
        events=np.load(OUT/f'logs/{key}.npz',allow_pickle=False)['events']
        for i in range(n):
            z=world(root,i)
            replay_steps(z.stage,z.down,z.gain,z.jobs,z.early,*z.spec[:2],events[i])
        print(key,n*6*300,'action records, cold dispatch, evictions and costs match')
if __name__=='__main__':main()
