"""Independent SOTA regression audit; official criteria remain physical tests."""
import csv
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'results/round114_final';TAG='round114_smooth199'


def summarize(rows):
    result={}
    for tag in ['original','v110','candidate']:
        result[tag]={}
        for index,axis in enumerate(['x','y','yaw']):
            group=[r for r in rows if r['tag']==tag and int(np.argmax(np.abs(r['command'])))==index]
            if not group:continue
            m=np.array([r['steady_mean'] for r in group]);s=np.array([r['steady_std'] for r in group])
            safe=[r for r in group if not r['metrics']['fall_detected']]
            record={'n':len(group),'falls':[r['scenario'] for r in group if r['metrics']['fall_detected']],
                'engineering_response_above_001':int((m[:,index]>.01).sum()),
                'positive_requested_direction':int((m[:,index]>0.).sum()),
                'requested_axis_min_mean':float(m[:,index].min()),'mean_velocity':m.mean(0).tolist(),
                'mean_temporal_std':s.mean(0).tolist(),'abs_mean_velocity':np.abs(m).mean(0).tolist()}
            if safe:
                rms=np.array([r['metrics']['joint_torque_physics_rms_nm'] for r in safe])
                record.update(torque2_no_falls=float(np.square(rms).sum(-1).mean()),
                    pooled_motor_rms_nm=np.sqrt(np.square(rms).mean(0)).tolist())
            result[tag][axis]=record
    return result


def bootstrap(difference):
    rng=np.random.default_rng(264114)
    means=difference[rng.integers(len(difference),size=(10000,len(difference)))].mean(1)
    return {'paired_mean_delta':float(difference.mean()),'bootstrap_95pct_mean_delta':np.quantile(means,[.025,.975]).tolist(),
        'n':len(difference),'bootstrap_resamples':10000}


def main():
    global OUT,TAG
    p=argparse.ArgumentParser();p.add_argument('--tag',default=TAG);p.add_argument('--output',default=str(OUT))
    a=p.parse_args();TAG=a.tag;OUT=Path(a.output)
    y=json.loads((OUT/'y/metrics.json').read_text());axes=json.loads((OUT/'axes/metrics.json').read_text())
    dynamics=json.loads((OUT/'dynamics/metrics.json').read_text());visual=json.loads((OUT/'visual/metrics.json').read_text())
    assert len(y)==309 and len(axes)==297 and len(dynamics)==21 and len(visual)==10
    ys=summarize(y);ax=summarize(axes)
    candidate={r['scenario']:r for r in y if r['tag']=='candidate'}
    v110={r['scenario']:r for r in y if r['tag']=='v110'}
    original={r['scenario']:r for r in y if r['tag']=='original'}
    names=[n for n,r in candidate.items() if not r['metrics']['fall_detected']
        and not v110[n]['metrics']['fall_detected'] and not original[n]['metrics']['fall_detected']]
    changes=np.array([np.array(candidate[n]['metrics']['joint_torque_physics_rms_nm'])-
        np.array(v110[n]['metrics']['joint_torque_physics_rms_nm']) for n in names])
    factory_changes=np.array([np.array(candidate[n]['metrics']['joint_torque_physics_rms_nm'])-
        np.array(original[n]['metrics']['joint_torque_physics_rms_nm']) for n in names])
    paired={'same_nonfallen_pairs':len(names),'max_individual_motor_rms_increase_v110_nm':float(changes.max()),
        'max_individual_motor_rms_increase_factory_nm':float(factory_changes.max()),
        'mean_motor_rms_delta_v110_nm':changes.mean(0).tolist(),
        'mean_motor_rms_delta_factory_nm':factory_changes.mean(0).tolist(),
        'maximum_case_delta_by_motor_v110_nm':changes.max(0).tolist(),
        'maximum_case_delta_by_motor_factory_nm':factory_changes.max(0).tolist()}
    random=[n for n in names if n.startswith('unseen_')]
    effects={}
    for title,measure in [('Y_velocity_std_mps',lambda r:r['steady_std'][1]),
        ('abs_X_drift_mps',lambda r:abs(r['steady_mean'][0])),
        ('torque_squared_sum_nm2',lambda r:r['metrics']['torque_squared_sum_physics_mean'])]:
        effects[title]=bootstrap(np.array([measure(candidate[n])-measure(v110[n]) for n in random]))
    matrix=json.loads((ROOT/'round114/matrix_audit.json').read_text())['models'][TAG]
    exported=json.loads((ROOT/'artifacts'/TAG/'verification.json').read_text())
    sdk=json.loads((ROOT/'artifacts'/TAG/'sdk_v110_trace_verification.json').read_text())
    common={}
    for mode in ['common_x','common_y']:
        common[mode]=float(np.max(np.abs(np.load(OUT/'dynamics'/('candidate_'+mode+'.npy'))-
            np.load(OUT/'dynamics'/('original_'+mode+'.npy')))))
    checks={'103_y_response_and_no_fall':ys['candidate']['y']['engineering_response_above_001']==103 and not ys['candidate']['y']['falls'],
        '99_axes_response_and_no_fall':all(v['n']==33 and v['engineering_response_above_001']==33 and not v['falls'] for v in ax['candidate'].values()),
        'official300_same_initial_physics':matrix['same_physical_hashes'],
        'all_factory_crossings_retained':not matrix['lost_factory_crossings'],
        'no_new_terrain_failure_vs_factory':not matrix['new_failures_vs_factory'],
        'all_candidate_dynamic_cases_no_fall':not any(r['metrics']['fall_detected'] for r in dynamics if r['name'].startswith('candidate_')),
        'common_speed_factory_trace_exact':max(common.values())==0.,
        'onnx_jit_parity':exported['onnx_jit_max_error']<2.e-5,
        'native_sdk_parity':sdk['sdk_joint_target_max_abs_error']<2.e-4}
    report={'selected_tag':TAG,'model_sha256':hashlib.sha256((ROOT/'artifacts'/TAG/'policy.onnx').read_bytes()).hexdigest(),
        'publication_hold':True,'primary_baseline':'official unmodified factory','y103':ys,'axes33_each':ax,
        'paired_single_motor_load':paired,'paired_random_seed_effects_vs_v110':effects,'terrain300':matrix,
        'dynamics':dynamics,'visual':visual,'protected_common_speed_trace_max_error':common,
        'export':exported,'sdk':sdk,'engineering_checks':checks,
        'official_acceptance':False,'physical_temperature_measured':False,
        'limitations':['Real positive response, terrain capability, gait appearance and recorded joint temperature require official physical robot verification.',
            'No uniform per-motor RMS improvement; torque is not temperature.',
            'Only one training seed was used for the three controlled ablations.',
            'Some proxy deltas are small; use paired uncertainty instead of claiming universal gains.']}
    (OUT/'audit.json').write_text(json.dumps(report,indent=2))
    joint_names=[leg+'_'+joint+'_joint' for leg in ['fl','fr','hl','hr'] for joint in ['hipx','hipy','knee']]+[leg+'_wheel_joint' for leg in ['fl','fr','hl','hr']]
    with (OUT/'joint_loads.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['joint','factory_pooled_RMS_Nm','v110_pooled_RMS_Nm','candidate_pooled_RMS_Nm','largest_paired_increase_factory_Nm','largest_paired_increase_v110_Nm'])
        for i,name in enumerate(joint_names):w.writerow([name,ys['original']['y']['pooled_motor_rms_nm'][i],ys['v110']['y']['pooled_motor_rms_nm'][i],ys['candidate']['y']['pooled_motor_rms_nm'][i],factory_changes[:,i].max(),changes[:,i].max()])
    print(json.dumps({'checks':checks,'candidate_y':ys['candidate']['y'],'candidate_axes':ax['candidate'],
        'paired_effects':effects,'max_motor_increase_v110_nm':paired['max_individual_motor_rms_increase_v110_nm']},indent=2))


if __name__=='__main__':main()
