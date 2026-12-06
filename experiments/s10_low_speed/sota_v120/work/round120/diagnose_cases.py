from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/'round114'),str(ROOT/'round112'),str(ROOT/'round60'),str(ROOT)]
from screen_models import run
from validate_final import cases
out=ROOT/'results/round120_diagnosis';out.mkdir(exist_ok=True,parents=True)
policy=ROOT/'artifacts/round118_selected/policy.onnx'
tasks=[('y_377048',[0.,.05,0.],dict(cases(330000,100))['unseen_377048']),
    ('yaw_387005',[0.,0.,.05],dict(cases(340000,30))['unseen_387005'])]
rows=[]
for name,command,physics in tasks:
    row=run(('candidate',str(policy),name,command,physics,60.,None,str(out)));rows.append(row)
    (out/'metrics.json').write_text(json.dumps(rows,indent=2))
    print(name,json.dumps(physics),'fall',row['metrics']['fall_detected'],'time',row['metrics']['first_fall_time_s'],flush=True)
