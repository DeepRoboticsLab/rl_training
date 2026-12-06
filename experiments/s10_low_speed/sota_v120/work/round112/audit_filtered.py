"""Report official criteria separately from internal simulation screens."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent;out=ROOT/'results/round113_final'


def summarize(rows):
    result={}
    for tag in ['original','v110','candidate']:
        for axis,name in enumerate(['x','y','yaw']):
            group=[r for r in rows if r['tag']==tag and np.argmax(np.abs(r['command']))==axis]
            if not group:continue
            m=np.array([r['steady_mean'] for r in group]);s=np.array([r['steady_std'] for r in group])
            rms=np.array([r['metrics']['joint_torque_physics_rms_nm'] for r in group])
            result.setdefault(tag,{})[name]={'n':len(group),'falls':[r['scenario'] for r in group if r['metrics']['fall_detected']],
                'engineering_response_above_001':int((m[:,axis]>.01).sum()),'requested_axis_min_mean':float(m[:,axis].min()),
                'mean_velocity':m.mean(0).tolist(),'mean_temporal_std':s.mean(0).tolist(),
                'abs_cross_mean':np.abs(m[:,[j for j in range(3) if j!=axis]]).mean(0).tolist(),
                'torque2':float(np.square(rms).sum(1).mean()),'pooled_motor_rms_nm':np.sqrt(np.square(rms).mean(0)).tolist()}
    return result


y=json.loads((out/'y/metrics.json').read_text());axes=json.loads((out/'axes/metrics.json').read_text())
ys=summarize(y);ax=summarize(axes)
matrix=json.loads((ROOT/'results/round113_filtered_lateral_matrix/matrix.json').read_text())['candidate']
reference=json.loads((ROOT/'results/round96_native_terrain/matrix.json').read_text())
v110=json.loads((ROOT/'results/round109_eligible_matrix/matrix.json').read_text())['candidate']
assert matrix['initial_hashes']==reference['original']['initial_hashes']
terrain={tag:{key:sum(r[key] for r in obj['cases']) for key in ['crossed','finished','failed']}
    for tag,obj in [('original',reference['original']),('v110',v110),('candidate',matrix)]}
terrain.update(physical_hashes_equal=True,
    lost_original_crossings=[i for i,(a,b) in enumerate(zip(reference['original']['cases'],matrix['cases'])) if a['crossed'] and not b['crossed']],
    newly_failed_vs_original=[i for i,(a,b) in enumerate(zip(reference['original']['cases'],matrix['cases'])) if not a['failed'] and b['failed']],
    lost_v110_crossings=[i for i,(a,b) in enumerate(zip(v110['cases'],matrix['cases'])) if a['crossed'] and not b['crossed']])
candidate={r['scenario']:r for r in y if r['tag']=='candidate'}
old={r['scenario']:r for r in y if r['tag']=='v110'}
changes=np.array([np.array(r['metrics']['joint_torque_physics_rms_nm'])-np.array(old[name]['metrics']['joint_torque_physics_rms_nm']) for name,r in candidate.items()])
paired={'largest_individual_motor_RMS_increase_vs_v110_Nm':float(changes.max()),
    'pooled_motors_lower_than_v110':int((np.array(ys['candidate']['y']['pooled_motor_rms_nm'])<np.array(ys['v110']['y']['pooled_motor_rms_nm'])).sum()),
    'mean_paired_motor_change_Nm':changes.mean(0).tolist(),'max_paired_motor_change_Nm':changes.max(0).tolist()}
dynamics=json.loads((out/'dynamics/metrics.json').read_text()) if (out/'dynamics/metrics.json').exists() else []
visual=json.loads((out/'visual/metrics.json').read_text()) if (out/'visual/metrics.json').exists() else []
verification=json.loads((ROOT/'artifacts/round113_filtered_lateral/verification.json').read_text())
sdk=json.loads((ROOT/'artifacts/round113_filtered_lateral/sdk_v110_trace_verification.json').read_text())
checks={'all103_y_engineering_response_and_no_fall':ys['candidate']['y']['engineering_response_above_001']==103 and not ys['candidate']['y']['falls'],
    'all99_three_axes_engineering_response_and_no_fall':all(v['n']==33 and v['engineering_response_above_001']==33 and not v['falls'] for v in ax['candidate'].values()),
    'same_official_matrix_physics':terrain['physical_hashes_equal'],
    'all_original_crossings_retained':not terrain['lost_original_crossings'],
    'no_new_failure_vs_original':not terrain['newly_failed_vs_original'],
    'native_sdk_target_parity':sdk['sdk_joint_target_max_abs_error']<2.e-4,
    'protected_v110_mapping_exact_in_torch':verification['protected_modes_torch_error']==0.}
report={'selected_tag':'round113_filtered_lateral','publication_hold':True,
    'primary_baseline':'official factory policy; v110 supplementary',
    'model_sha256':hashlib.sha256((ROOT/'artifacts/round113_filtered_lateral/policy.onnx').read_bytes()).hexdigest(),
    'y103':ys,'three_axes33_each':ax,'official_terrain300':terrain,'paired_y_v110':paired,
    'engineering_checks':checks,'dynamics':dynamics,'visual_clips':visual,'export':verification,'sdk':sdk,
    'official_acceptance':False,'physical_temperature_measured':False,
    'limits':['The >0.01 engineering response screen is not an official tolerance.',
        'Torque/current proxies cannot establish the required temperature criterion.',
        'Simulation gait/obstacles do not replace official physical robot verification.',
        'Additional extreme mixed-push mode-switching tests still contain failures; retain raw rejected experiments.']}
(out/'audit.json').write_text(json.dumps(report,indent=2))
names=[leg+'_'+joint+'_joint' for leg in ['fl','fr','hl','hr'] for joint in ['hipx','hipy','knee']]+[leg+'_wheel_joint' for leg in ['fl','fr','hl','hr']]
with (out/'joint_rms.csv').open('w',newline='') as f:
    writer=csv.writer(f);writer.writerow(['joint','factory_pooled_RMS_Nm','v110_pooled_RMS_Nm','candidate_pooled_RMS_Nm','largest_paired_increase_v110_Nm'])
    for i,name in enumerate(names):writer.writerow([name,ys['original']['y']['pooled_motor_rms_nm'][i],ys['v110']['y']['pooled_motor_rms_nm'][i],ys['candidate']['y']['pooled_motor_rms_nm'][i],changes[:,i].max()])
compact={'checks':checks,'terrain':terrain,'paired':paired,
    'y':{tag:{k:v for k,v in obj['y'].items() if k!='pooled_motor_rms_nm'} for tag,obj in ys.items()},
    'axes':{name:{k:v for k,v in obj.items() if k not in ['pooled_motor_rms_nm','mean_temporal_std','abs_cross_mean']} for name,obj in ax['candidate'].items()},
    'dynamics_falls':[(r['name'],r['metrics']['first_fall_time_s']) for r in dynamics if r['metrics']['fall_detected']]}
print(json.dumps(compact,indent=2))
