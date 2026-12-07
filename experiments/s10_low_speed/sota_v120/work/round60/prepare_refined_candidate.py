"""Materialize a physics-selected set of factory-derived network weights."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
p=argparse.ArgumentParser()
p.add_argument('--source',default=str(ROOT/'runs/round89_factory_phase_official_dt002/model_1079.pt'))
p.add_argument('--parameters_file',required=True);p.add_argument('--stage',type=int,choices=[2,3],default=3)
p.add_argument('--generation',type=int,default=-1)
p.add_argument('--output',required=True);p.add_argument('--forward_calibration',action='store_true')
p.add_argument('--recovery',choices=['strict','terrain'],default='terrain');a=p.parse_args()
if a.stage==3:from optimize_native_weights_stage3 import modify_arrays
else:from optimize_native_weights_stage2 import modify_arrays
source=Path(a.source);checkpoint=torch.load(source,map_location='cpu',weights_only=False)
best=json.loads(Path(a.parameters_file).read_text());state=checkpoint['actor_state_dict']
if a.generation>=0:best=best[a.generation]['best']
keys=['mlp.0.weight','mlp.0.bias','mlp.6.bias']
for key,array in zip(keys,modify_arrays(*(state[k].numpy() for k in keys),best['parameters'])):
    state[key]=torch.from_numpy(array.astype(np.float32))
result={'actor_state_dict':state,'phase_conditioned':True,'phase_reference':True,'recovery_profile':a.recovery,
    'native_weight_calibration':best['parameters'],'calibration_stage':a.stage,'source_checkpoint':str(source),
    'source_checkpoint_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
    'calibration_training_cases':'fixed 3 MuJoCo nominal/load/push cases; unseen and terrain tests held out',
    'factory_onnx_sha256':hashlib.sha256((ROOT/'sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx').read_bytes()).hexdigest()}
if a.forward_calibration:result['forward_calibration']=json.loads((ROOT/'runs/final_branches/calibration.json').read_text())
out=Path(a.output);out.mkdir(parents=True,exist_ok=True);torch.save(result,out/'candidate.pt')
(out/'selection.json').write_text(json.dumps({'parent':result['source_checkpoint'],'parent_sha256':result['source_checkpoint_sha256'],
    'stage':a.stage,'training_selection':best,'forward_calibration':a.forward_calibration,'recovery':a.recovery},indent=2))
print('PREPARED_REFINED',str(out/'candidate.pt'),flush=True)
