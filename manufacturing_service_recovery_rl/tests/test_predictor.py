import numpy as np
from recovery_rl.predictor import features
from recovery_rl.scenarios import scenario
from recovery_rl.simulator import initial,legal,prepare
from recovery_rl.baselines import sample_search,oracle

def test_future_invariance():
    tr=scenario(1200,0)
    z=tr.z.copy()
    z[126:]=0
    np.testing.assert_allclose(features(z)[:126],features(tr.z[:126]))
    assert features(z).shape==(300,4,64)

def test_legal_and_common_samples():
    tr=scenario(1200,2)
    p=np.full((4,13),1/13)
    param=np.array([.45,.10,3])
    u=np.random.default_rng(11).random((16,4,2))
    s=initial()
    for t in range(300):
        prepare(s,tr.down[t])
        copy=s.copy()
        pick=sample_search(s,p,u,param,min(12,300-t))
        assert pick==sample_search(s,p,u,param,min(12,300-t)) and legal(s)[pick]
        assert legal(s)[oracle(s,tr.down[t:t+12],param)]
        assert np.array_equal(copy,s)
