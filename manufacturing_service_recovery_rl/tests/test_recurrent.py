from recovery_rl.scenarios import scenario
from recovery_rl.recurrent import reset_check,run
from recovery_rl.train import ExactPPO,TrainEnv
from recovery_rl import C

def test_reset_and_accounting():
    model=ExactPPO('MlpLstmPolicy',TrainEnv(),device='cpu',seed=11,policy_kwargs=C['policy'],**C['ppo'])
    tr=scenario(1200,4)
    reset_check(model,tr)
    rows=run(model,[tr,tr],'RP-test')
    assert rows[0]['loss']==rows[1]['loss']
