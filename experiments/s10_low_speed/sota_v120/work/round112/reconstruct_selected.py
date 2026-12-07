"""Reconstruct the final native weights from archived parents, then export."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import torch
ROOT=Path(__file__).resolve().parent.parent
p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args()
out=Path(a.output);out.mkdir(exist_ok=True,parents=True)
old=torch.load(ROOT/'training/v110_parent.pt',map_location='cpu',weights_only=False)
trained=torch.load(ROOT/'training/model_300.pt',map_location='cpu',weights_only=False)
for name,value in list(trained['actor_state_dict'].items()):
    if name.startswith('mlp.'):trained['actor_state_dict'][name]=old['actor_state_dict'][name]+.75*(value-old['actor_state_dict'][name])
trained.update(protected_checkpoint_state=old,lateral_only=True,continuation_weight_fraction=.75,
    continuation_period_scale=1.,deployment_metadata=json.loads((ROOT/'model/deployment_metadata.json').read_text()))
torch.save(trained,out/'reconstructed.pt')
subprocess.run([sys.executable,str(ROOT/'code/export_model.py'),'--checkpoint',str(out/'reconstructed.pt'),
    '--baseline',str(ROOT/'model/original_policy.onnx'),'--tag','round113_period100','--output',str(out)],check=True)
expected=hashlib.sha256((ROOT/'model/policy.onnx').read_bytes()).hexdigest()
actual=hashlib.sha256((out/'policy.onnx').read_bytes()).hexdigest()
assert actual==expected,(actual,expected)
print(json.dumps({'source_weights_reconstructed':True,'reexport_byte_identical':True,'sha256':actual}))
