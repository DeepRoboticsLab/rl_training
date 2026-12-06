"""Matched, nonfallen Y metrics for the expanded development set."""
import argparse
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
p=argparse.ArgumentParser();p.add_argument('--directory',default='round115_screen');a=p.parse_args()
rows=json.loads((ROOT/'results'/a.directory/'metrics.json').read_text())
result={}
for tag in sorted({r['tag'] for r in rows}):
    if tag in ['original','v110','v113']:continue
    group={r['scenario']:r for r in rows if r['tag']==tag and r['schedule'] is None and r['command']==[0.,.05,0.]}
    item={}
    for ref in ['v110','round114_smooth199']:
        old={r['scenario']:r for r in rows if r['tag']==ref}
        names=[name for name,r in group.items() if name in old and not r['metrics']['fall_detected'] and not old[name]['metrics']['fall_detected']]
        if not names:continue
        measure=lambda r:np.array([r['steady_std'][1],abs(r['steady_mean'][0]),r['metrics']['torque_squared_sum_physics_mean']])
        current=np.array([measure(group[n]) for n in names]);baseline=np.array([measure(old[n]) for n in names])
        motor=np.array([np.array(group[n]['metrics']['joint_torque_physics_rms_nm'])-np.array(old[n]['metrics']['joint_torque_physics_rms_nm']) for n in names])
        item[ref]={'n':len(names),'metrics_order':['Y_std_mps','abs_X_drift_mps','torque2_nm2'],
            'candidate_means':current.mean(0).tolist(),'reference_means':baseline.mean(0).tolist(),
            'paired_delta':(current-baseline).mean(0).tolist(),'max_single_case_motor_rms_increase_nm':float(motor.max())}
    result[tag]=item
(ROOT/'results'/a.directory/'paired_y.json').write_text(json.dumps(result,indent=2))
for tag,r in result.items():print(tag,json.dumps(r))
