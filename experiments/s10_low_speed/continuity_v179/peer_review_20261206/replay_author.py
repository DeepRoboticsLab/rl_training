"""Run unchanged coordination author functions using the declared package versions."""
import csv
import hashlib
import json
from pathlib import Path
import platform
import sys

import mujoco
import numpy as np
import onnxruntime
import scipy

HERE=Path(__file__).resolve().parent
TRIAL=HERE/'coordination/s10_lateral_sim_trial'
sys.path.insert(0,str(TRIAL))
import compare

out=HERE/'author_replay';out.mkdir(exist_ok=True)
stamp={'python':platform.python_version(),'platform':platform.platform(),'mujoco':mujoco.__version__,
    'onnxruntime':onnxruntime.__version__,'numpy':np.__version__,'scipy':scipy.__version__,
    'policy_sha256':hashlib.sha256(compare.POLICY_PATH.read_bytes()).hexdigest(),
    'source_compare_sha256':hashlib.sha256((TRIAL/'compare.py').read_bytes()).hexdigest(),
    'source_coordinator_sha256':hashlib.sha256((TRIAL/'coordinator.py').read_bytes()).hexdigest(),
    'qualification':'Author functions and package versions unchanged; Linux/Python3.11 instead of author Windows/Python3.12.7.'}
assert (mujoco.__version__,onnxruntime.__version__,np.__version__,scipy.__version__)==('3.5.0','1.31.1','2.4.2','1.17.1')
model,session=compare.load_simulation()
rows=[]
for axis in range(3):
    command=np.zeros(3);command[axis]=.05
    name=['forward','lateral','yaw'][axis]
    reference_dir=TRIAL/['results_forward','results','results_yaw'][axis]
    ref=json.loads((reference_dir/'summary.json').read_text())
    for mode in ['baseline','coordinated']:
        trace,metrics,_=compare.run_trial(model,session,command,mode,False)
        reference=np.loadtxt(reference_dir/(mode+'.csv'),delimiter=',',skiprows=1)
        assert trace.shape==reference.shape
        np.save(out/(name+'_'+mode+'.npy'),trace)
        measured=metrics['mean_body_yaw_rad_s'] if axis==2 else metrics['mean_body_velocity_m_s'][axis]
        expected=ref[mode]['mean_body_yaw_rad_s'] if axis==2 else ref[mode]['mean_body_velocity_m_s'][axis]
        row={'axis':name,'mode':mode,'speed_SI':.05,'metrics':metrics,'author_corresponding_mean':expected,
            'replayed_corresponding_mean':measured,'mean_abs_error':abs(measured-expected),
            'all_CSV_columns_max_abs_error_vs_rounded_reference':float(np.abs(trace-reference).max())}
        rows.append(row);print('AUTHOR_REPLAY',name,mode,measured,'author',expected,'difference',row['mean_abs_error'],flush=True)
sweep=list(csv.DictReader((TRIAL/'speed-sweep.csv').open()))
for axis in range(3):
    for speed in [.075,.076]:
        command=np.zeros(3);command[axis]=speed
        reference=next(r for r in sweep if r['axis']==['linear_x','linear_y','angular_yaw'][axis] and float(r['target'])==speed)
        for mode in ['baseline','coordinated']:
            trace,metrics,_=compare.run_trial(model,session,command,mode,False)
            measured=metrics['mean_body_yaw_rad_s'] if axis==2 else metrics['mean_body_velocity_m_s'][axis]
            expected=float(reference[mode+'_mean'])
            row={'axis':['forward','lateral','yaw'][axis],'mode':mode,'speed_SI':speed,'metrics':metrics,
                'author_corresponding_mean':expected,'replayed_corresponding_mean':measured,'mean_abs_error':abs(measured-expected)}
            rows.append(row);np.save(out/(row['axis']+'_'+str(speed)+'_'+mode+'.npy'),trace)
            print('AUTHOR_THRESHOLD',row['axis'],speed,mode,measured,'author',expected,flush=True)
command=np.array([1.,0.,0.]);bypass=[]
for mode in ['baseline','coordinated']:
    trace,metrics,_=compare.run_trial(model,session,command,mode,False)
    bypass.append(trace);rows.append({'axis':'forward','mode':mode,'speed_SI':1.,'metrics':metrics})
assert np.array_equal(*bypass)
report={'environment':stamp,'simulation_runs':len(rows),'rows':rows,'common_1mps_sampled_trace_exact':True,
    'max_corresponding_mean_error_vs_author':max(r.get('mean_abs_error',0.) for r in rows),'official_acceptance':False}
(out/'verification.json').write_text(json.dumps(report,indent=2))
print('AUTHOR_REPLAY_COMPLETE',len(rows),report['max_corresponding_mean_error_vs_author'],flush=True)
