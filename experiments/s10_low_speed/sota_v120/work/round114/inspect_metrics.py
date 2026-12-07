"""Merge development receipts for transparent candidate selection."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'round114'))
from audit_screen import summarize

if __name__=='__main__':
    rows=[]
    for name in ['round114_screen','round114_mid','round114_combined_mid']:
        p=ROOT/'results'/name/'metrics.json'
        if p.exists():rows.extend(json.loads(p.read_text()))
    audit=summarize(rows)
    p=ROOT/'results/round114_stress/metrics.json'
    stress=json.loads(p.read_text()) if p.exists() else []
    compact={}
    for tag,item in audit['policies'].items():
        y=item['axes'].get('y',{})
        if 'mean_velocity' not in y:continue
        tested=[r for r in stress if r['tag']==tag]
        compact[tag]={'development_cases':item['n'],'development_falls':item['falls'],
            'stress_cases':len(tested),'stress_falls':[r['scenario'] for r in tested if r['metrics']['fall_detected']],
            'Y_mean':y['mean_velocity'][1],'Y_std':y['mean_temporal_std'][1],
            'abs_X_drift':y['mean_absolute_drift'][0],'torque2':y['torque2_no_falls'],
            'largest_pooled_motor_rms':max(y['pooled_motor_rms_nm']),
            'leg_p99':y['leg_step_p99_mean'],
            'max_paired_motor_increase_v110':item['vs_v110_same_case_no_fall'].get('max_individual_motor_rms_increase_nm')}
    (ROOT/'round114/development_selection_metrics.json').write_text(json.dumps(compact,indent=2))
    for tag,r in compact.items():print(tag,json.dumps(r))
