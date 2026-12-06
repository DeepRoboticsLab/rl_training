"""Write optimized weights back into the factory-derived PyTorch checkpoint."""
from pathlib import Path
import json
import argparse
import sys
import torch
import numpy as np
import onnxruntime as ort
ROOT=Path(__file__).resolve().parent.parent
from optimize_native_weights import modify_arrays,modified_model
parser=argparse.ArgumentParser();parser.add_argument('--source',default=str(ROOT/'runs/round89_factory_phase_official_dt002/model_400.pt'))
parser.add_argument('--source_onnx',default='');parser.add_argument('--output',default=str(ROOT/'runs/round92_native_candidate'))
parser.add_argument('--parameters',type=float,nargs=5);args=parser.parse_args()
best=json.loads((ROOT/'runs/round91_native_weight_cem/best.json').read_text())
if args.parameters:best['parameters']=args.parameters
source=Path(args.source)
checkpoint=torch.load(source,map_location='cpu',weights_only=False);state=checkpoint['actor_state_dict']
keys=['mlp.0.weight','mlp.0.bias','mlp.6.bias']
arrays=[state[k].numpy() for k in keys]
for key,array in zip(keys,modify_arrays(*arrays,best['parameters'])):state[key]=torch.from_numpy(array.astype(np.float32))
checkpoint.update(native_weight_calibration=best['parameters'],native_weight_parent=str(source),
    calibration_scenarios='nominal/load/push initial40s; independent validation still required')
out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
torch.save(checkpoint,out/'candidate.pt');(out/'calibration.json').write_text(json.dumps(best,indent=2))
model=modified_model(best['parameters'],args.source_onnx or None);(out/'optimizer_model.onnx').write_bytes(model.SerializeToString())
print('NATIVE_CANDIDATE',out/'candidate.pt',best['parameters'])
