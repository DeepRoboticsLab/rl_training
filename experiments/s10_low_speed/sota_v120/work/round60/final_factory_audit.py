"""Audit the frozen candidate against held-out data and exact terrain cases."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'results/round110_audit';OUT.mkdir(parents=True,exist_ok=True)
JOINTS=[leg+'_'+joint+'_joint' for leg in ['fl','fr','hl','hr'] for joint in ['hipx','hipy','knee']]+[leg+'_wheel_joint' for leg in ['fl','fr','hl','hr']]


def summarize(rows):
    result={}
    for tag in sorted(set(r['tag'] for r in rows)):
        for axis,axis_name in enumerate(['x','y','yaw']):
            group=[r for r in rows if r['tag']==tag and int(np.argmax(np.abs(r['command'])))==axis]
            if not group:continue
            mean=np.array([r['steady_mean'] for r in group]);std=np.array([r['steady_std'] for r in group])
            rms=np.array([r['metrics']['joint_torque_physics_rms_nm'] for r in group])
            result.setdefault(tag,{})[axis_name]={'cases':len(group),'falls':sum(r['metrics']['fall_detected'] for r in group),
                'responding_cases':int((mean[:,axis]>.01).sum()),'mean_velocity':mean.mean(0).tolist(),
                'min_requested_axis_mean':float(mean[:,axis].min()),'mean_temporal_std':std.mean(0).tolist(),
                'mean_abs_cross_velocity':np.abs(mean[:,[j for j in range(3) if j!=axis]]).mean(0).tolist(),
                'pooled_joint_rms_nm':np.sqrt(np.square(rms).mean(0)).tolist(),
                'torque_squared_sum_mean':float(np.square(rms).sum(-1).mean())}
    return result


y=json.loads((ROOT/'results/round110_final_y/metrics.json').read_text());assert len(y)==309,len(y)
axes=json.loads((ROOT/'results/round110_final_axes/metrics.json').read_text());assert len(axes)==297,len(axes)
transitions=json.loads((ROOT/'results/round110_final_transitions/metrics.json').read_text());assert len(transitions)==15,len(transitions)
reference=json.loads((ROOT/'results/round96_native_terrain/matrix.json').read_text())
candidate=json.loads((ROOT/'results/round109_eligible_matrix/matrix.json').read_text())['candidate']
assert candidate['initial_hashes']==reference['original']['initial_hashes']
old=reference['original']['cases'];new=candidate['cases']
lost=[i for i,(a,b) in enumerate(zip(old,new)) if a['crossed'] and not b['crossed']]
extra=[i for i,(a,b) in enumerate(zip(old,new)) if not a['failed'] and b['failed']]
terrain={tag:{k:sum(bool(r[k]) for r in obj['cases']) for k in ['crossed','finished','failed']} for tag,obj in reference.items() if tag!='candidate'}
terrain['candidate']={k:sum(bool(r[k]) for r in new) for k in ['crossed','finished','failed']}
terrain.update(lost_original_crossing_case_ids=lost,new_failure_case_ids=extra,initial_physical_hashes_equal=True)
ys=summarize(y);ax=summarize(axes)
native={r['scenario']:r for r in y if r['tag']=='eligible109'};previous={r['scenario']:r for r in y if r['tag']=='v59'}
difference=np.array([np.array(r['metrics']['joint_torque_physics_rms_nm'])-np.array(previous[s]['metrics']['joint_torque_physics_rms_nm']) for s,r in native.items()])
paired={'cases':len(native),'y_std_improved_cases':sum(r['steady_std'][1]<=previous[s]['steady_std'][1] for s,r in native.items()),
    'cross_x_drift_improved_cases':sum(abs(r['steady_mean'][0])<=abs(previous[s]['steady_mean'][0]) for s,r in native.items()),
    'largest_joint_rms_increase_nm':float(difference.max()),'mean_joint_rms_change_nm':difference.mean(0).tolist()}
verification=json.loads((ROOT/'artifacts/round109_eligible/verification.json').read_text())
initial=json.loads((ROOT/'runs/round87_factory_phase_reference/factory_initialization.json').read_text())
sdk=json.loads((ROOT/'artifacts/round109_eligible/sdk_trace_verification.json').read_text())
checks={'factory_initial_output_exact':initial['initial_output_max_error']==0.,
    'onnx_jit_consistent':verification['onnx_jit_max_error']<2.e-5,'protected_original_exact':verification['protected_mode_max_error']==0.,
    'sdk_trace_consistent':sdk['sdk_joint_target_max_abs_error']<2.e-4,
    'all_held_out_y_respond_and_no_fall':ys['eligible109']['y']['responding_cases']==103 and ys['eligible109']['y']['falls']==0,
    'all_held_out_axes_respond_and_no_fall':all(r['responding_cases']==r['cases'] and r['falls']==0 for r in ax['eligible109'].values()),
    'no_new_terrain_failures':not extra,'all_original_crossings_retained':not lost,
    'long_small_step_transitions_no_fall':not any(r['metrics']['fall_detected'] for r in transitions if r['name'].startswith('candidate'))}
report={'candidate':'factory_finetune_v110 (frozen round109 weights)','model_sha256':hashlib.sha256((ROOT/'artifacts/round109_eligible/policy.onnx').read_bytes()).hexdigest(),
    'engineering_checks':checks,'engineering_passed':all(checks.values()),'factory_initialization':initial,
    'export_verification':verification,'sdk_verification':sdk,'official_terrain_matrix':terrain,
    'y_103_case_summary':ys,'three_axes_33_cases_each':ax,'paired_y_v59':paired,'transition_and_long_cases':transitions,
    'joint_names_policy_order':JOINTS,'physical_temperature_measured':False,'official_acceptance':False,
    'limits':['Engineering response screen >0.01 SI is not an official tracking-error tolerance.',
        'Some individual motor RMS values increase; these are torque proxies, not calibrated temperatures.',
        'Real-robot temperature, gait appearance, obstacle validation and ARM execution remain pending.']}
(OUT/'audit.json').write_text(json.dumps(report,indent=2))
with (OUT/'joint_rms_y.csv').open('w',newline='') as stream:
    writer=csv.writer(stream);writer.writerow(['joint','original_pooled_rms_Nm','v59_pooled_rms_Nm','factory_finetune_pooled_rms_Nm','mean_paired_increase_v59_Nm','max_paired_increase_v59_Nm'])
    for i,name in enumerate(JOINTS):writer.writerow([name,ys['original']['y']['pooled_joint_rms_nm'][i],ys['v59']['y']['pooled_joint_rms_nm'][i],ys['eligible109']['y']['pooled_joint_rms_nm'][i],difference.mean(0)[i],difference[:,i].max()])
print(json.dumps({'checks':checks,'terrain':terrain,'y':{tag:{k:v for k,v in values['y'].items() if k!='pooled_joint_rms_nm'} for tag,values in ys.items()},
    'axes':{axis:{k:v for k,v in values.items() if k not in ['pooled_joint_rms_nm','mean_abs_cross_velocity','mean_temporal_std']} for axis,values in ax['eligible109'].items()},
    'paired_y':paired,'transition_steps':[{'name':r['name'],'leg_step':r['leg_target_step_rad'],'wheel_step':r['wheel_velocity_target_step_rad_s']} for r in transitions if r['name'].endswith('transitions')]},indent=2))
