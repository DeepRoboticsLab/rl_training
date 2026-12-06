"""Summarize paired test cases without conflating torque proxies and temperature."""
import argparse
import json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('directory');p.add_argument('--reference_directory');p.add_argument('--brief',action='store_true');a=p.parse_args()
directory=Path(a.directory);rows=json.loads((directory/'metrics.json').read_text())
if a.reference_directory:
    rows += [r for r in json.loads((Path(a.reference_directory)/'metrics.json').read_text()) if r['tag'] in ['original','v59']]
result={};groups={}
for r in rows:groups.setdefault(r['tag'],[]).append(r)
for tag,group in groups.items():
    mean=np.array([r['steady_mean'] for r in group]);std=np.array([r['steady_std'] for r in group])
    rms=np.array([r['metrics']['joint_torque_physics_rms_nm'] for r in group])
    result[tag]={'cases':len(group),'falls':sum(r['metrics']['fall_detected'] for r in group),
        'mean_velocity':mean.mean(0).tolist(),'mean_absolute_cross_drift_x':float(np.abs(mean[:,0]).mean()),
        'p90_absolute_cross_drift_x':float(np.quantile(np.abs(mean[:,0]),.9)),
        'min_mean_y':float(mean[:,1].min()),'mean_temporal_std':std.mean(0).tolist(),
        'mean_reverse_fraction':float(np.mean([r['reverse_y_fraction'] for r in group])),
        'pooled_joint_rms_nm':np.sqrt((rms*rms).mean(0)).tolist(),
        'mean_torque_squared_sum':float(np.square(rms).sum(-1).mean())}
    if 'v59' in groups:
        reference={r['scenario']:r for r in groups['v59']};paired=[r for r in group if r['scenario'] in reference]
        if paired:
            changes=np.array([np.array(r['metrics']['joint_torque_physics_rms_nm'])-
                np.array(reference[r['scenario']]['metrics']['joint_torque_physics_rms_nm']) for r in paired])
            result[tag]['paired_v59']={'cases':len(paired),'largest_joint_rms_increase_nm':float(changes.max()),
                'mean_joint_rms_change_nm':changes.mean(0).tolist(),
                'y_std_improved_cases':sum(r['steady_std'][1]<=reference[r['scenario']]['steady_std'][1] for r in paired),
                'cross_drift_x_improved_cases':sum(abs(r['steady_mean'][0])<=abs(reference[r['scenario']]['steady_mean'][0]) for r in paired)}
(directory/'summary.json').write_text(json.dumps(result,indent=2))
if a.brief:
    brief={}
    for tag,r in result.items():
        brief[tag]={k:r[k] for k in ['cases','falls','mean_velocity','mean_absolute_cross_drift_x','min_mean_y','mean_temporal_std','mean_torque_squared_sum']}
        if 'paired_v59' in r:
            brief[tag]['paired_v59']={k:v for k,v in r['paired_v59'].items() if k!='mean_joint_rms_change_nm'}
            brief[tag]['max_average_joint_rms_increase_nm']=max(r['paired_v59']['mean_joint_rms_change_nm'])
    print(json.dumps(brief,indent=2))
else:print(json.dumps(result,indent=2))
