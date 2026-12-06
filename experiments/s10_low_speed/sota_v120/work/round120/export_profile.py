"""Attach an explicitly calibrated recovery profile to a reproducible checkpoint."""
import argparse
from pathlib import Path
import sys
import subprocess
import torch
import onnx
ROOT=Path(__file__).resolve().parent.parent
p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--tag',required=True)
p.add_argument('--profile',default='round120_y27_r22');a=p.parse_args()
cp=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
metadata={p.key:p.value for p in onnx.load(str(ROOT/'artifacts'/a.profile/'policy.onnx')).metadata_props}
keys=['trigger_tilt','settle_tilt','yaw_trigger_tilt','yaw_settle_tilt','raw_blend_margin','soft_blend_start','soft_blend_stop']
cp['deployment_metadata']=dict(cp['deployment_metadata'])
for key in keys:cp['deployment_metadata']['recovery_'+key]=metadata['recovery_'+key]
cp.update(recovery_transition_profile=a.profile,publication_hold=True)
out=ROOT/'runs'/a.tag;out.mkdir(exist_ok=True,parents=True);torch.save(cp,out/'candidate.pt')
subprocess.run([sys.executable,str(ROOT/'round116/export_history.py'),'--checkpoint',str(out/'candidate.pt'),'--tag',a.tag],check=True)
