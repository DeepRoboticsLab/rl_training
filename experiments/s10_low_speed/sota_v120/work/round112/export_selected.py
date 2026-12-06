"""Export an isolated continuation checkpoint and verify its SDK contract."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import onnx
import onnxruntime as ort
import torch
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'round112'),str(ROOT/'round60')]
from factory_phase_policy import FactoryPhaseActor,PhaseComposite
from s10_policy import load_baseline
from refine_weights import bias_delta
from stop_policy import StopTransitionPolicy

p=argparse.ArgumentParser();p.add_argument('--parameters');p.add_argument('--tag',required=True)
p.add_argument('--stop_leg',type=float);p.add_argument('--stop_wheel',type=float,default=3.)
p.add_argument('--guard_start',type=float,default=.25);p.add_argument('--guard_stop',type=float,default=.35)
a=p.parse_args();torch.set_num_threads(2)
parent=ROOT/'runs/round109_eligible/candidate.pt';cp=torch.load(parent,map_location='cpu',weights_only=False)
parameters=np.r_[np.zeros(8),np.ones(4)] if not a.parameters else np.array(json.loads(Path(a.parameters).read_text())['parameters'])
state=cp['actor_state_dict'];state['mlp.6.bias']+=torch.from_numpy(bias_delta(parameters))
for k,g in enumerate(parameters[8:12]):state['mlp.0.weight'][:,57+2*k:59+2*k]*=g
cp.update(continuation_parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),
    round112_parameters=parameters.tolist(),round112_stop_leg=a.stop_leg,round112_stop_wheel=a.stop_wheel,
    tilt_guard=[a.guard_start,a.guard_stop],publication_hold=True)
out=ROOT/'artifacts'/a.tag;out.mkdir(parents=True,exist_ok=True)
checkpoint=ROOT/'runs'/a.tag/'candidate.pt';checkpoint.parent.mkdir(parents=True,exist_ok=True);torch.save(cp,checkpoint)
low=FactoryPhaseActor();low.load_state_dict({k:v for k,v in state.items() if k.startswith('mlp.')})
original=load_baseline(ROOT/'sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx')
base=PhaseComposite(original,low,cp.get('forward_calibration'),cp['tilt_guard'],None,cp['eligibility_state_dict']).eval()
model=base if a.stop_leg is None else StopTransitionPolicy(base,a.stop_leg,a.stop_wheel).eval()
for value in model.parameters():value.requires_grad_(False)
x=torch.zeros(1,76);x[:,5]=-1.;x[:,7]=.05;x[:,58]=1.
traced=torch.jit.trace(model,x);traced.save(str(out/'policy_jit.pt'))
torch.onnx.export(model,x,str(out/'policy.onnx'),input_names=['obs'],output_names=['actions'],opset_version=17,dynamo=False)
metadata={m.key:m.value for m in onnx.load(str(ROOT/'artifacts/round109_eligible/policy.onnx')).metadata_props}
metadata.update(unpublished_continuation=a.tag,continuation_parameters=json.dumps(parameters.tolist()),
    tilt_guard_json=json.dumps(cp['tilt_guard']),protected_modes='factory mapping at negative, mixed and common-speed commands; zero-command target handoff is bounded' if a.stop_leg else 'original v110 protected modes')
if a.stop_leg:metadata['stop_transition_bound']=json.dumps({'leg_rad_per_tick':a.stop_leg,'wheel_rad_s_per_tick':a.stop_wheel,'near_zero_command':.008,'tilt_bypass_start':.25,'tilt_bypass_stop':.35})
graph=onnx.load(str(out/'policy.onnx'));onnx.helper.set_model_props(graph,metadata);onnx.checker.check_model(graph);onnx.save(graph,str(out/'policy.onnx'))
options=ort.SessionOptions();options.intra_op_num_threads=1
session=ort.InferenceSession(str(out/'policy.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
rng=np.random.default_rng(261234);error=0.;protected=0.;zero_initial=0.
for i in range(400):
    obs=rng.normal(0,.25,(1,76)).astype(np.float32);obs[:,5]=-1.;obs[:,58]=rng.uniform()
    obs[:,6:9]=[[0,.05,0],[.05,0,0],[0,0,.05],[0,0,0],[-.05,0,0],[0,-.05,0],[0,0,-.05],[.5,0,0],[0,.3,0],[0,0,.4]][i%10]
    if i%10==3:obs[:,41:57]=0.
    with torch.no_grad():
        expected=model(torch.from_numpy(obs)).numpy();jit=traced(torch.from_numpy(obs)).numpy()
        factory=original(torch.from_numpy(obs[:,:57])).numpy()
    actual=session.run(None,{'obs':obs})[0];error=max(error,float(abs(expected-actual).max()),float(abs(expected-jit).max()))
    if i%10>=4:protected=max(protected,float(abs(factory-actual).max()))
    if i%10==3:zero_initial=max(zero_initial,float(abs(factory-actual).max()))
assert error<2e-5 and protected<2e-5 and zero_initial<2e-5,(error,protected,zero_initial)
report={'checkpoint':str(checkpoint),'parent':str(parent),'parameters':parameters.tolist(),
    'stop_leg':a.stop_leg,'stop_wheel':a.stop_wheel,'guard':cp['tilt_guard'],
    'onnx_jit_max_error':error,'protected_mode_max_error':protected,'zero_startup_max_error':zero_initial,
    'sha256':hashlib.sha256((out/'policy.onnx').read_bytes()).hexdigest(),'publication':'hold; no PR updated'}
(out/'verification.json').write_text(json.dumps(report,indent=2));(out/'deployment_metadata.json').write_text(json.dumps(metadata,indent=2))
print('CONTINUATION_EXPORTED',json.dumps(report),flush=True)
