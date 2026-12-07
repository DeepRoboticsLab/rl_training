"""Fold measured command sensitivity into factory MLP weights (57 inputs).

This initializes existing factory walking behavior at low SI commands. PPO then
fine-tunes the native weights; no phase controller or residual layer is added.
"""
import json
from pathlib import Path
import sys
import torch
ROOT=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(ROOT))
from s10_policy import load_baseline

factory=load_baseline(ROOT/'sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx')
seed=torch.load(ROOT/'runs/round70_factory_last2/model_59.pt',map_location='cpu',weights_only=False)
state=seed['actor_state_dict']
for k,v in factory.state_dict().items():state[k]=v.clone()
# Factory scans locate lateral gait onset around .275 m/s. Gain 5.7 maps .05
# to .285, where that existing gait already produces about .06 m/s in Isaac.
state['mlp.0.weight'][:,7]*=5.7
seed['iter']=0
out=ROOT/'runs/round73_factory_seed';out.mkdir(parents=True,exist_ok=True)
torch.save(seed,out/'seed.pt')
(out/'initialization.json').write_text(json.dumps({'factory_source':'sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx',
    'weight_change':'First-layer command-Y column multiplied by 5.7; all other factory weights retained.',
    'justification':'Measured factory gain sweep, not a new policy architecture.','input_dimension':57},indent=2))
print('FACTORY_SEED',out/'seed.pt')
