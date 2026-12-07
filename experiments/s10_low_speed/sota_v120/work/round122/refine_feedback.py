"""Paired development tuning after posture correction; not independent evidence."""
import subprocess
import sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parent.parent
for gain in [0.,.5,1.5,2.]:
    tag=f'round122_fr60_feedback{int(gain*100):03d}'
    cp=torch.load(ROOT/'runs/round122_fr60_other00/candidate.pt',map_location='cpu',weights_only=False)
    cp['actor_state_dict']['mlp.0.weight'][:,82].mul_(gain)
    cp['posture_feedback_gain_x']=gain
    folder=ROOT/'runs'/tag;folder.mkdir(exist_ok=True,parents=True)
    torch.save(cp,folder/'candidate.pt')
    subprocess.run([sys.executable,str(ROOT/'round116/export_history.py'),'--checkpoint',str(folder/'candidate.pt'),'--tag',tag],check=True)
