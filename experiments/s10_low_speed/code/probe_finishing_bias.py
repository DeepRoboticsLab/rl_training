"""Calibrate a small constant wheel term around a common passing controller."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
from probe_wheel_heading import trial
ROOT=Path(__file__).resolve().parent
if __name__=='__main__':
    rows=json.loads((ROOT/'runs/phase_v56_selected/selection.json').read_text())
    row=next(r for r in rows if r['name']=='heading0.5_forward0.0');assert row['common_gates_pass']
    p=row['parameters'][:25];candidates=[]
    for bias in [0.,-.015,-.03,-.045]:
        parameters=p.copy();parameters[23]=bias
        candidates.append({'name':f'bias{bias}','parameters':parameters})
    (ROOT/'finishing_bias_candidates.json').write_text(json.dumps({'candidates':candidates},indent=2))
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:
        results=[]
        for result,candidate in zip(pool.map(trial,[(c['parameters'],True) for c in candidates]),candidates):
            result['name']=candidate['name'];results.append(result)
            print(result['name'],[(r['metrics']['velocity_mean'],r['metrics']['heading_error_rms_rad'],r['metrics']['fall_detected'],r['metrics']['torque_squared_sum_physics_mean']) for r in result['outcomes']],flush=True)
    out=ROOT/'runs/phase_v57_finishing_bias';out.mkdir(parents=True,exist_ok=True)
    (out/'all.json').write_text(json.dumps(results,indent=2))
