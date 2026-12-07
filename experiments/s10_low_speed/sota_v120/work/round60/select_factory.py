"""Compare saved factory fine-tunes against v59 on identical CPU holdouts.

These are engineering selection rules, not official acceptance thresholds.
"""
from pathlib import Path
import json
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
reference=json.loads((ROOT/'results/round60_100_cpu/metrics.json').read_text())
v59={r['scenario']:r for r in reference if r['tag']=='v59'}
original={r['scenario']:r for r in reference if r['tag']=='original'}
rows=[]
for path in sorted((ROOT/'results').glob('round[7-9]*_cpu/metrics.json')):
    trials=json.loads(path.read_text());details=[];eligible=True
    for r in trials:
        old=v59[r['scenario']];factory=original[r['scenario']]
        mean=np.array(r['steady_mean']);std=np.array(r['steady_std']);refstd=np.array(old['steady_std'])
        rms=np.array(r['metrics']['joint_torque_physics_rms_nm'])
        oldrms=np.array(old['metrics']['joint_torque_physics_rms_nm'])
        factoryrms=np.array(factory['metrics']['joint_torque_physics_rms_nm'])
        response=.025<=mean[1]<=.075 and abs(mean[0])<=.01 and abs(mean[2])<=.01
        motion=std[1]<=refstd[1]*.9
        no_fall=not r['metrics']['fall_detected']
        load=np.square(rms).sum()<=np.square(oldrms).sum()*1.02
        load=bool(load and np.max(rms-oldrms)<=.25)
        eligible&=response and motion and no_fall and load
        details.append({'scenario':r['scenario'],'response':bool(response),'y_jitter_improved_10pct':bool(motion),
            'no_fall':no_fall,'per_joint_load_gate':load,'mean':mean.tolist(),'std':std.tolist(),
            'largest_joint_increase_vs_v59_nm':float(np.max(rms-oldrms)),
            'largest_joint_increase_vs_factory_nm':float(np.max(rms-factoryrms)),
            'torque_squared_ratio_v59':float(np.square(rms).sum()/np.square(oldrms).sum())})
    row={'tag':path.parent.name,'eligible_on_initial_three_holdouts':bool(eligible),'details':details}
    rows.append(row);print(json.dumps(row),flush=True)
(ROOT/'round60/factory_selection.json').write_text(json.dumps(rows,indent=2))
