import subprocess
import sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parent.parent
for fr in [.15,.30,.45,.60]:
    for other in [0.,.15]:
        tag=f'round122_fr{int(fr*100):02d}_other{int(other*100):02d}'
        cp=torch.load(ROOT/'runs/round120_selected/candidate.pt',map_location='cpu',weights_only=False)
        cp['posture_projection']={'front_right_gain':fr,'other_gain':other}
        path=ROOT/'runs'/tag;path.mkdir(exist_ok=True,parents=True)
        torch.save(cp,path/'candidate.pt')
        subprocess.run([sys.executable,str(ROOT/'round116/export_history.py'),'--checkpoint',str(path/'candidate.pt'),'--tag',tag],check=True)
