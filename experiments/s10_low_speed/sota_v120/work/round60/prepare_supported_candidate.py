"""Attach the measured-state support estimator to the factory fine-tuning."""
import argparse
import hashlib
from pathlib import Path
import torch
p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--estimator',required=True)
p.add_argument('--output',required=True);a=p.parse_args()
parent=Path(a.checkpoint);path=Path(a.estimator);state=torch.load(parent,map_location='cpu',weights_only=False)
estimator=torch.load(path,map_location='cpu',weights_only=False)
state.update(support_state_dict=estimator['state_dict'],support_estimator_validation=estimator['validation'],
    support_parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),support_estimator_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    recovery_profile='terrain')
out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);torch.save(state,out)
print('SUPPORTED_PREPARED',out,estimator['validation'],flush=True)
