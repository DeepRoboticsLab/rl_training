"""Fold measured factory locomotion command sensitivities into native MLP."""
from pathlib import Path
import json
import sys
import torch
ROOT=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(ROOT))
from s10_policy import load_baseline
factory=load_baseline(ROOT/'sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx')
seed=torch.load(ROOT/'runs/round70_factory_last2/model_59.pt',map_location='cpu',weights_only=False)
state=seed['actor_state_dict']
for key,value in factory.state_dict().items():state[key]=value.clone()
best=json.loads((ROOT/'runs/round74_factory_commands/best.json').read_text())
# Column i is the effective factory command when raw command i is +.05.
matrix=torch.tensor([[.075,best['parameters'][0],0.],
                     [0.,best['parameters'][1],0.],
                     [0.,best['parameters'][2],.385]])/.05
state['mlp.0.weight'][:,6:9]=factory.mlp[0].weight[:,6:9].detach()@matrix
seed['iter']=0
out=ROOT/'runs/round75_factory_walk_seed';out.mkdir(parents=True,exist_ok=True)
torch.save(seed,out/'seed.pt')
(out/'initialization.json').write_text(json.dumps({'source':'factory actor plus prewarmed critic; no actor weights from v59',
 'input_dimension':57,'command_matrix':matrix.tolist(),'lateral_cpu_optimization':best,
 'weight_change':'Only first-layer command columns folded into native MLP; same four-layer factory network.'},indent=2))
print('FACTORY_WALK_SEED',str(out/'seed.pt'),matrix.tolist())
