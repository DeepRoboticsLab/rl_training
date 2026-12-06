"""Reconstruct the calibrated controller, freeze it, then validate fresh seeds."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import onnxruntime as ort
import torch
ROOT=Path(__file__).resolve().parent.parent
tag='round118_selected';development_tag='round118_xm10_ym10'
rows=json.loads((ROOT/'results/round118_fullscreen/metrics.json').read_text())
stress=json.loads((ROOT/'results/round118_stress/metrics.json').read_text())
regular=[r for r in rows if r['tag']==development_tag];hard=[r for r in stress if r['tag']==development_tag]
assert len(regular)==23 and len(hard)==13
assert not any(r['metrics']['fall_detected'] for r in regular+hard)
assert all(r.get('engineering_response_above_001',True) for r in regular)
parent_path=ROOT/'runs/round117_velocity_error/model_259.pt'
cp=torch.load(parent_path,map_location='cpu',weights_only=False)
cp['actor_state_dict']['mlp.0.weight'][:,82:84].mul_(-1.)
cp.update(lateral_only_velocity_feedback=True,adapter_gain_xy=[-1.,-1.],publication_hold=True)
cp['deployment_metadata'].update(adapter_gain_xy='[-1.0,-1.0]',lateral_only_velocity_feedback='1')
out=ROOT/'runs'/tag;out.mkdir(exist_ok=True,parents=True);torch.save(cp,out/'candidate.pt')
subprocess.run([sys.executable,str(ROOT/'round116/export_history.py'),'--checkpoint',str(out/'candidate.pt'),'--tag',tag],check=True)
options=ort.SessionOptions();options.intra_op_num_threads=1
original=ort.InferenceSession(str(ROOT/'artifacts'/development_tag/'policy.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
reconstructed=ort.InferenceSession(str(ROOT/'artifacts'/tag/'policy.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
error=0.;count=0
for name in ['y_nominal','y_load3kg','y_exposed_unseen_337002','switch_known_264002']:
    data=np.load(ROOT/'results/round118_fullscreen'/(development_tag+'_'+name+'.npz'))
    for x in data['inputs'][::10]:
        expected=original.run(None,{'obs':x[None]})[0];actual=reconstructed.run(None,{'obs':x[None]})[0]
        error=max(error,float(np.abs(expected-actual).max()));count+=1
assert error<2.e-5,error
receipt={'tag':tag,'development_tag':development_tag,'stage':'frozen before new independent validation',
    'sha256':hashlib.sha256((ROOT/'artifacts'/tag/'policy.onnx').read_bytes()).hexdigest(),
    'source_checkpoint_sha256':hashlib.sha256(parent_path.read_bytes()).hexdigest(),
    'reconstructed_real_state_max_error':error,'reconstructed_real_state_samples':count,
    'development_cases':23,'exposed_pressure_cases':13,'new_Y_seeds':[377001,377100],
    'new_axes_seeds':[387001,387030],'new_long_seed':377203,
    'selection_reason':'All23 development cases and13 exposed switches without falls/low response; on matched safe Y development cases, mean ripple, absolute drift and total squared torque all lower than v110.',
    'old_native_weights_frozen':True,'velocity_estimator_frozen':True,
    'publication_hold':True,'official_acceptance':False,'temperature_observed':False,
    'remaining_limits':['Individual motor RMS not uniformly improved','No physical temperature data','Calibration is development selection; validate on new independent seeds']}
(ROOT/'round116/selected_candidate.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt,indent=2))
