import json
from pathlib import Path
import numpy as np
import argparse
ROOT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser();parser.add_argument('--long_dir',default=str(ROOT/'runs/phase_v47_wheel_heading'))
parser.add_argument('--gpu_dir',default=str(ROOT/'runs/phase_v48_heading_screen'));args=parser.parse_args()
long=json.loads((Path(args.long_dir)/'all.json').read_text())
refs=json.loads((ROOT/'results/phase_v46_long600/validation.json').read_text())['cases']
refs={r['name']:r['original'] for r in refs};names=['long_nominal','long_load_com_plus','long_repeated_push']
gpu=json.loads((Path(args.gpu_dir)/'screen.json').read_text())['results']
gpu={r['name']:r for r in gpu};rows=[]
for row in long:
    gain=row['parameters'][-1];g=gpu[f'heading_{float(gain)}'];gate=True
    for result,name in zip(row['outcomes'],names):
        m=result['metrics'];b=refs[name]
        result['heat_ratio']=m['torque_squared_sum_physics_mean']/b['torque_squared_sum_physics_mean']
        result['maximum_joint_ratio']=max(m['joint_torque_physics_rms_nm'])/max(b['joint_torque_physics_rms_nm'])
        gate &= not m['fall_detected'] and m['velocity_mean'][1]>.015 and m['heading_error_rms_rad']<.1 and result['heat_ratio']<=1. and result['maximum_joint_ratio']<=1.
    gate &= not any(g['isaac']['failed']) and np.min(np.array(g['isaac']['velocity'])[:,1])>.012 and max(g['heat_ratio'])<=1.
    maxjoint=np.max(g['isaac']['joint_rms'],axis=-1)/np.max(g['baseline']['joint_rms'],axis=-1);gate &= maxjoint.max()<=1.
    row['common_pass']=bool(gate);row['gpu']=g;row['combined_cost']=row['cost']+g['cost'];rows.append(row)
rows.sort(key=lambda r:(not r['common_pass'],r['combined_cost']))
out=Path(args.gpu_dir)
(out/'selection.json').write_text(json.dumps(rows,indent=2))
for r in rows:
    print('gain',r['parameters'][-1],'pass',r['common_pass'],'cost',round(r['combined_cost'],2),'cpu_v_yaw_heat',[(round(x['metrics']['velocity_mean'][1],4),round(x['metrics']['heading_error_rms_rad'],3),round(x['heat_ratio'],3)) for x in r['outcomes']],
        'GPUv',np.round(np.mean(r['gpu']['isaac']['velocity'],axis=0),4).tolist(),'success',r['gpu']['direction_success'],flush=True)
if rows[0]['common_pass']:(out/'best.json').write_text(json.dumps(rows[0],indent=2))
