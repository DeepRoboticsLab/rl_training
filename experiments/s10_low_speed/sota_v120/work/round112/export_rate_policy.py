import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
import onnx
import onnxruntime as ort
from rate_policy import TargetRatePolicy
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT));sys.path.append(str(ROOT/'round60'))
from factory_phase_policy import FactoryPhaseActor,PhaseComposite
from s10_policy import load_baseline
p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--leg_step',type=float,default=.06)
p.add_argument('--wheel_step',type=float,default=.8);p.add_argument('--tilt_start',type=float,default=.2)
p.add_argument('--tilt_stop',type=float,default=.3);p.add_argument('--gyro_stop',type=float,default=2.);a=p.parse_args()
torch.set_num_threads(2);source=ROOT/'artifacts/round109_eligible'
checkpoint=torch.load(ROOT/'runs/round109_eligible/candidate.pt',map_location='cpu',weights_only=False)
low=FactoryPhaseActor();low.load_state_dict({k:v for k,v in checkpoint['actor_state_dict'].items() if k.startswith('mlp.')})
base=PhaseComposite(load_baseline(ROOT/'sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx'),low,
    checkpoint.get('forward_calibration'),checkpoint.get('tilt_guard',(.25,.35)),None,checkpoint.get('eligibility_state_dict')).eval()
model=TargetRatePolicy(base,a.leg_step,a.wheel_step,a.tilt_start,a.tilt_stop,a.gyro_stop).eval()
for parameter in model.parameters():parameter.requires_grad_(False)
out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
x=torch.zeros(1,76);x[:,5]=-1.;x[:,7]=.05;x[:,58]=1.
traced=torch.jit.trace(model,x);traced.save(str(out/'policy_jit.pt'))
torch.onnx.export(model,x,str(out/'policy.onnx'),input_names=['obs'],output_names=['actions'],opset_version=17,dynamo=False)
graph=onnx.load(str(out/'policy.onnx'));metadata={m.key:m.value for m in onnx.load(str(source/'policy.onnx')).metadata_props}
metadata.update(low_speed_target_rate='leg_rad_per_tick='+str(a.leg_step)+';wheel_rad_s_per_tick='+str(a.wheel_step),
    protected_modes='original common-speed mapping; low-speed transients intentionally rate-limited')
onnx.helper.set_model_props(graph,metadata);onnx.checker.check_model(graph);onnx.save(graph,str(out/'policy.onnx'))
options=ort.SessionOptions();options.intra_op_num_threads=1
session=ort.InferenceSession(str(out/'policy.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
rng=np.random.default_rng(21112);maximum=0.;common=0.
for i in range(100):
    obs=rng.normal(0.,.1,(1,76)).astype(np.float32);obs[:,5]=-1.;obs[:,58]=1.
    obs[:,6:9]=[[0,.05,0],[0,0,.05],[0,0,0],[0,-.05,0],[.5,0,0],[0,.3,0]][i%6]
    with torch.no_grad():expected=model(torch.from_numpy(obs)).numpy();original=base(torch.from_numpy(obs)).numpy()
    actual=session.run(None,{'obs':obs})[0];maximum=max(maximum,float(abs(expected-actual).max()))
    if i%6>=4:common=max(common,float(abs(original-actual).max()))
assert maximum<2.e-5 and common<2.e-5,(maximum,common)
report={'parameters':vars(a),'onnx_max_error':maximum,'common_mapping_max_error':common,
    'sha256':hashlib.sha256((out/'policy.onnx').read_bytes()).hexdigest(),'publication':'hold; local experiment only'}
(out/'verification.json').write_text(json.dumps(report,indent=2));print('RATE_EXPORTED',report,flush=True)
