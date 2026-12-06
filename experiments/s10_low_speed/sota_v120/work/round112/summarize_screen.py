import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
out=ROOT/'results/round112_weight_screen'
rows=json.loads((out/'metrics.json').read_text())
result={}
for prefix in ['fresh_','regression_','nominal']:
    reference={r['scenario']:r for r in rows if r['tag']=='v110' and r['scenario'].startswith(prefix)}
    for tag in sorted(set(r['tag'] for r in rows)):
        group=[r for r in rows if r['tag']==tag and r['scenario'] in reference]
        if not group:continue
        rms=np.array([r['metrics']['joint_torque_physics_rms_nm'] for r in group])
        old=np.array([reference[r['scenario']]['metrics']['joint_torque_physics_rms_nm'] for r in group])
        mean=np.array([r['steady_mean'] for r in group]);std=np.array([r['steady_std'] for r in group])
        result.setdefault(prefix,{})[tag]={'n':len(group),'falls':[r['scenario'] for r in group if r['metrics']['fall_detected']],
            'mean_y':float(mean[:,1].mean()),'min_y':float(mean[:,1].min()),
            'abs_x_drift':float(abs(mean[:,0]).mean()),'y_std':float(std[:,1].mean()),
            'torque2':float(np.square(rms).sum(1).mean()),'largest_motor_increase_v110':float((rms-old).max()),
            'mean_motor_change_v110':(rms-old).mean(0).tolist()}
if (out/'transitions.json').exists():
    transitions=json.loads((out/'transitions.json').read_text())
    for tag in sorted(set(r['tag'] for r in transitions)):
        group=[r for r in transitions if r['tag']==tag]
        result.setdefault('stress',{})[tag]={'n':len(group),
            'falls':[(r['scenario'],r['metrics']['first_fall_time_s']) for r in group if r['metrics']['fall_detected']],
            'leg_max_worst':max(r['leg_step_max'] for r in group),
            'leg99':float(np.mean([r['leg_step_p99'] for r in group])),
            'wheel_max_worst':max(r['wheel_step_max'] for r in group),
            'torque2':float(np.mean([r['metrics']['torque_squared_sum_physics_mean'] for r in group]))}
(out/'summary.json').write_text(json.dumps(result,indent=2))
# Keep console compact; per-motor detail remains in the file.
for obj in result.values():
    for val in obj.values():val.pop('mean_motor_change_v110',None)
print(json.dumps(result,indent=2))
