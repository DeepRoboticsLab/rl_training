import argparse
import hashlib
from pathlib import Path
import torch
p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--estimator',required=True);p.add_argument('--output',required=True);a=p.parse_args()
parent=Path(a.checkpoint);path=Path(a.estimator);state=torch.load(parent,map_location='cpu',weights_only=False)
estimator=torch.load(path,map_location='cpu',weights_only=False)
state.update(eligibility_state_dict=estimator['state_dict'],eligibility_validation=estimator['validation'],
    eligibility_parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),eligibility_estimator_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),recovery_profile='terrain')
out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);torch.save(state,out)
print('ELIGIBLE_PREPARED',out,estimator['validation'],flush=True)
