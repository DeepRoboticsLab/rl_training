import hashlib
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort
ROOT=Path(__file__).resolve().parent.parent
tag='round120_selected';profile='round120_y27_r22'
rows=json.loads((ROOT/'results/round119_screen/metrics.json').read_text());regular=[r for r in rows if r['tag']==tag]
stress=json.loads((ROOT/'results/round120_stress/metrics.json').read_text());hard=[r for r in stress if r['tag']==profile]
assert len(regular)==25 and len(hard)==13
assert not any(r['metrics']['fall_detected'] for r in regular+hard)
assert all(r.get('engineering_response_above_001',True) for r in regular)
options=ort.SessionOptions();options.intra_op_num_threads=1
a=ort.InferenceSession(str(ROOT/'artifacts'/tag/'policy.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
b=ort.InferenceSession(str(ROOT/'artifacts'/profile/'policy.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
error=0.;count=0
for name in ['y_nominal','Ynew_377048','yawnew_387005']:
    data=np.load(ROOT/'results/round120_calibration'/(profile+'_'+name+'.npz'))
    for x in data['inputs'][::10]:
        error=max(error,float(np.abs(a.run(None,{'obs':x[None]})[0]-b.run(None,{'obs':x[None]})[0]).max()));count+=1
assert error<2.e-5,error
receipt={'tag':tag,'sha256':hashlib.sha256((ROOT/'artifacts'/tag/'policy.onnx').read_bytes()).hexdigest(),
    'stage':'frozen for new independent validation; not official acceptance',
    'regular_cases':25,'exposed_pressure_cases':13,'overlap_regular_and_pressure_cases':2,
    'reconstructed_profile_output_max_error':error,'reconstruction_samples':count,
    'new_Y_seeds':[397001,397100],'new_axes_seeds':[407001,407030],'new_long_seed':397203,
    'selection':'Passed all exposed response/fall cases with continuous recovery; new single-motor training variants retained as experiments pending validation.',
    'publication_hold':True,'physical_temperature_measured':False,'official_acceptance':False}
(ROOT/'round120/selected_candidate.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt,indent=2))
