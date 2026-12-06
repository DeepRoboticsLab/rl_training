"""Summarize paired development data without counting post-fall loads as gains."""
import argparse
import json
from pathlib import Path
import numpy as np


def summarize(rows):
    result={}
    for tag in sorted({r['tag'] for r in rows}):
        subset=[r for r in rows if r['tag']==tag]
        item={'n':len(subset),'falls':[r['scenario'] for r in subset if r['metrics']['fall_detected']],
            'nonresponses':[r['scenario'] for r in subset if r['schedule'] is None and not r['engineering_response_above_001']],
            'axes':{}}
        for axis,index in [('x',0),('y',1),('yaw',2)]:
            group=[r for r in subset if r['schedule'] is None and int(np.argmax(np.abs(r['command'])))==index]
            if not group:continue
            safe=[r for r in group if not r['metrics']['fall_detected']]
            axes={'n':len(group),'falls':[r['scenario'] for r in group if r['metrics']['fall_detected']],
                'requested_axis_min_mean':min(r['steady_mean'][index] for r in group),
                'engineering_response_count':sum(r['engineering_response_above_001'] for r in group)}
            if safe:
                axes.update(mean_velocity=np.mean([r['steady_mean'] for r in safe],0).tolist(),
                    mean_temporal_std=np.mean([r['steady_std'] for r in safe],0).tolist(),
                    mean_absolute_drift=np.mean(np.abs([r['steady_mean'] for r in safe]),0).tolist(),
                    torque2_no_falls=float(np.mean([r['metrics']['torque_squared_sum_physics_mean'] for r in safe])),
                    pooled_motor_rms_nm=np.sqrt(np.mean(np.square([r['metrics']['joint_torque_physics_rms_nm'] for r in safe]),0)).tolist(),
                    leg_step_p99_mean=float(np.mean([r['leg_step_p99'] for r in safe])),
                    wheel_step_p99_mean=float(np.mean([r['wheel_step_p99'] for r in safe])),
                    leg_curvature_rms_mean=float(np.mean([r['leg_curvature_rms'] for r in safe])))
            item['axes'][axis]=axes
        paired={r['scenario']:r for r in rows if r['tag']=='v110'}
        valid=[r for r in subset if not r['metrics']['fall_detected'] and r['scenario'] in paired
            and not paired[r['scenario']]['metrics']['fall_detected']]
        item['vs_v110_same_case_no_fall']={'n':len(valid)}
        if valid:
            deltas=np.array([np.array(r['metrics']['joint_torque_physics_rms_nm'])-
                np.array(paired[r['scenario']]['metrics']['joint_torque_physics_rms_nm']) for r in valid])
            item['vs_v110_same_case_no_fall'].update(
                max_individual_motor_rms_increase_nm=float(deltas.max()),
                increased_case_motor_count=int((deltas>1.e-5).sum()),
                mean_motor_rms_delta_nm=deltas.mean(0).tolist())
        result[tag]=item
    return {'model_selection_data':True,'official_acceptance':False,'temperature_observed':False,
        'load_comparisons_exclude_fallen_pairs':True,'policies':result}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory');a=p.parse_args();directory=Path(a.directory)
    rows=json.loads((directory/'metrics.json').read_text());result=summarize(rows)
    (directory/'audit.json').write_text(json.dumps(result,indent=2))
    for tag,r in result['policies'].items():
        print(tag,'n',r['n'],'falls',r['falls'],'nonresponse',r['nonresponses'])
        for axis,v in r['axes'].items():
            print(' ',axis,'mean',v.get('mean_velocity'),'std',v.get('mean_temporal_std'),
                'load',v.get('torque2_no_falls'),'legP99',v.get('leg_step_p99_mean'))
