"""Apply a selected tiny output-bias update with full parent provenance."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from optimize_joint_balance import bias_delta
p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--parameters_file',required=True)
p.add_argument('--output',required=True);a=p.parse_args()
parent=Path(a.checkpoint);state=torch.load(parent,map_location='cpu',weights_only=False)
best=json.loads(Path(a.parameters_file).read_text())
state['actor_state_dict']['mlp.6.bias']+=torch.from_numpy(bias_delta(best['parameters']))
state.update(joint_balance_parameters=best['parameters'],joint_balance_parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest())
out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);torch.save(state,out)
(out.parent/'joint_balance_selection.json').write_text(json.dumps(best,indent=2))
print('JOINT_BALANCED_PREPARED',out,best['parameters'],flush=True)
