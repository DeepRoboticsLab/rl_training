import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
cpu=json.loads((ROOT/'runs/phase_v57_finishing_bias/all.json').read_text())
gpu=json.loads((ROOT/'runs/phase_v58_finishing_bias_screen/screen.json').read_text())['results'];gpu={r['name']:r for r in gpu}
refs=json.loads((ROOT/'results/phase_v46_long600/validation.json').read_text())['cases'];refs={r['name']:r['original'] for r in refs}
names=['long_nominal','long_load_com_plus','long_repeated_push'];rows=[]
for r in cpu:
    g=gpu[r['name']];v=np.array(g['isaac']['velocity']);maximum=np.max(g['isaac']['joint_rms'],axis=-1)/np.max(g['baseline']['joint_rms'],axis=-1)
    gate=not any(g['isaac']['failed']) and v[:,1].min()>.012 and abs(v[:,0].mean())<.01 and max(g['heat_ratio'])<=1. and maximum.max()<=1.
    costs=[]
    for result,name in zip(r['outcomes'],names):
        m=result['metrics'];b=refs[name];a=np.array(m['velocity_mean']);s=np.array(result['velocity_std'])
        ratio=m['torque_squared_sum_physics_mean']/b['torque_squared_sum_physics_mean'];joint=max(m['joint_torque_physics_rms_nm'])/max(b['joint_torque_physics_rms_nm'])
        result['heat_ratio']=ratio;result['maximum_joint_ratio']=joint
        gate &= not m['fall_detected'] and a[1]>.015 and abs(a[0])<.01 and m['heading_error_rms_rad']<.15 and ratio<=1. and joint<=1.
        costs.append(3.*((a[1]-.05)/.035)**2+(a[0]/.01)**2+(s[0]/.05)**2+(s[1]/.08)**2+(m['heading_error_rms_rad']/.15)**2)
    r['gpu']=g;r['common_gates_pass']=bool(gate);r['score']=float(.5*np.mean(costs)+.5*max(costs)+g['cost']);rows.append(r)
rows.sort(key=lambda r:(not r['common_gates_pass'],r['score']))
out=ROOT/'runs/phase_v59_selected';out.mkdir(exist_ok=True)
(out/'selection.json').write_text(json.dumps(rows,indent=2))
for r in rows:print(r['name'],'pass',r['common_gates_pass'],'score',round(r['score'],2),'GPUv',np.round(np.mean(r['gpu']['isaac']['velocity'],axis=0),4).tolist(),'CPUv',[np.round(x['metrics']['velocity_mean'],4).tolist() for x in r['outcomes']],flush=True)
if rows[0]['common_gates_pass']:(out/'best.json').write_text(json.dumps(rows[0],indent=2))
