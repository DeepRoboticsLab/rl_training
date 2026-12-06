"""Locate target jumps and joint-load tails before changing the policy."""
from pathlib import Path
import json
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
out=ROOT/'results/round112_diagnosis';out.mkdir(parents=True,exist_ok=True)
directory=ROOT/'results/round110_final_transitions'
names=[leg+'_'+joint for leg in ['fl','fr','hl','hr'] for joint in ['hipx','hipy','knee']]
rows=json.loads((directory/'metrics.json').read_text());schedule=next(r['schedule'] for r in rows if r['name']=='candidate_transitions')
boundaries=np.array([entry[0] for entry in schedule])
result={}
for tag in ['candidate','v59','original']:
    a=np.load(directory/(tag+'_transitions_actions.npy'));delta=np.diff(a[:,1:],axis=0);t=a[1:,0]
    leg=np.abs(delta[:,:12]*np.array([.125,.25,.25]*4));wheel=np.abs(delta[:,12:]*5.)
    near=np.min(np.abs(t[:,None]-boundaries[None,:]),axis=1)<1.
    selected=t>=4.;steady=selected&~near
    top=np.argsort(leg.max(-1))[-10:][::-1]
    result[tag]={'near_switch_leg_p99':float(np.quantile(leg[selected&near],.99)),
        'steady_leg_p99':float(np.quantile(leg[steady],.99)),
        'near_switch_wheel_p99':float(np.quantile(wheel[selected&near],.99)),
        'steady_wheel_p99':float(np.quantile(wheel[steady],.99)),
        'largest_leg_jumps':[{'time_s':float(t[k]),'joint':names[int(leg[k].argmax())],
            'step_rad':float(leg[k].max()),'distance_to_switch_s':float(np.min(abs(t[k]-boundaries)))} for k in top]}
y=json.loads((ROOT/'results/round110_final_y/metrics.json').read_text())
reference={r['scenario']:r for r in y if r['tag']=='v59'};worst=[]
for r in y:
    if r['tag']!='eligible109':continue
    diff=np.array(r['metrics']['joint_torque_physics_rms_nm'])-np.array(reference[r['scenario']]['metrics']['joint_torque_physics_rms_nm'])
    i=int(diff.argmax());worst.append({'scenario':r['scenario'],'joint':(names+['fl_wheel','fr_wheel','hl_wheel','hr_wheel'])[i],
        'rms_increase_nm':float(diff[i]),'candidate_rms_nm':r['metrics']['joint_torque_physics_rms_nm'][i],
        'v59_rms_nm':reference[r['scenario']]['metrics']['joint_torque_physics_rms_nm'][i]})
result['worst_joint_cases']=sorted(worst,key=lambda x:x['rms_increase_nm'],reverse=True)[:12]
(out/'diagnosis.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
