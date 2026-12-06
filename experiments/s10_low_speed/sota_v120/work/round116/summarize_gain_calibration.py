import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
out=ROOT/'results/round118_calibration'
rows=json.loads((out/'metrics.json').read_text());ranking=json.loads((out/'ranking.json').read_text())
references={r['scenario']:r for r in json.loads((ROOT/'results/round115_screen/metrics.json').read_text()) if r['tag']=='v110'}
report=[]
for item in ranking:
    ys=[r for r in rows if r['tag']==item['tag'] and r['scenario'].startswith('y_')]
    names=[r['scenario'] for r in ys];old=[references[n] for n in names]
    array=lambda group:np.array([[r['steady_std'][1],abs(r['steady_mean'][0]),r['metrics']['torque_squared_sum_physics_mean']] for r in group])
    current=array(ys);base=array(old)
    changes=np.array([np.array(r['metrics']['joint_torque_physics_rms_nm'])-np.array(references[r['scenario']]['metrics']['joint_torque_physics_rms_nm']) for r in ys])
    record={**item,'paired_metrics_order':['Y_std','abs_X_drift','torque2'],
        'reference_mean':base.mean(0).tolist(),'paired_mean_delta':(current-base).mean(0).tolist(),
        'all_three_means_lower_than_v110':bool(((current-base).mean(0)<0).all()),
        'max_individual_motor_rms_increase_nm':float(changes.max()),
        'min_Y_response':min(r['steady_mean'][1] for r in ys)}
    report.append(record)
(out/'paired_ranking.json').write_text(json.dumps(report,indent=2))
for r in report[:8]:print(r['tag'],'fails',r['failures'],'minY',r['min_Y_response'],'delta',r['paired_mean_delta'],'motor',r['max_individual_motor_rms_increase_nm'])
