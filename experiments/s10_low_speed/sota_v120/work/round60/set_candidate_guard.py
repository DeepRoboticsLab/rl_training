"""Change only measured-tilt startup/recovery guards, never terrain labels."""
import argparse
import hashlib
from pathlib import Path
import torch
p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True)
p.add_argument('--start',type=float,default=.10);p.add_argument('--stop',type=float,default=.16)
p.add_argument('--recovery',choices=['strict','terrain','cautious','filtered'],default='cautious');a=p.parse_args()
assert 0.<=a.start<a.stop<=.35
source=Path(a.checkpoint);state=torch.load(source,map_location='cpu',weights_only=False)
state.update(tilt_guard=(a.start,a.stop),recovery_profile=a.recovery,
    guard_parent_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);torch.save(state,out)
print('GUARD_PREPARED',str(out),state['tilt_guard'],a.recovery,flush=True)
