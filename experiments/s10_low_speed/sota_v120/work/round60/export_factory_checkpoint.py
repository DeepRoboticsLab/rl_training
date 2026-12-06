"""Export direct factory MLP fine-tuning with the original 57-value interface."""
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
sys.path.insert(0,str(ROOT))
from s10_policy import Actor,CompositePolicy,load_baseline
from factory_history_policy import HistoryActor,HistoryComposite
from factory_phase_policy import FactoryPhaseActor,PhaseComposite

p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--baseline',required=True);p.add_argument('--output',required=True);p.add_argument('--metadata_model');a=p.parse_args()
torch.set_num_threads(2)
checkpoint=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
state=checkpoint['actor_state_dict'];phase_mode=checkpoint.get('phase_conditioned',False)
dimension=76 if phase_mode else state['mlp.0.weight'].shape[1]
low=FactoryPhaseActor(state['mlp.0.weight'].shape[1]) if phase_mode else (Actor() if dimension==57 else HistoryActor(dimension))
low.load_state_dict({k:v for k,v in state.items() if k.startswith('mlp.')})
original=load_baseline(a.baseline)
policy=(PhaseComposite(original,low,checkpoint.get('forward_calibration'),checkpoint.get('tilt_guard',(.25,.35)),checkpoint.get('support_state_dict'),checkpoint.get('eligibility_state_dict')) if phase_mode else (CompositePolicy(original,low) if dimension==57 else HistoryComposite(original,low))).eval()
for parameter in policy.parameters():parameter.requires_grad_(False)
out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
offset=0 if phase_mode else dimension-57
example=torch.zeros(1,dimension);example[:,offset+5]=-1.;example[:,offset+7]=.05
if phase_mode:example[:,58]=1.
traced=torch.jit.trace(policy,example);traced.save(str(out/'policy_jit.pt'))
torch.onnx.export(policy,example,str(out/'policy.onnx'),input_names=['obs'],output_names=['actions'],opset_version=17,dynamo=False)
model=onnx.load(str(out/'policy.onnx'));properties={
    'factory_finetuning':'original 57->512->256->128->16 MLP; low-speed continuation',
    'input_dimension':str(dimension),'base_observation_dimension':'57','control_period_s':'.02','factory_sha256':hashlib.sha256(Path(a.baseline).read_bytes()).hexdigest(),
    'history_frames':str(checkpoint.get('history_frames',1)),'history_stride':str(checkpoint.get('history_stride',1)),
    'history_order':'oldest_to_newest; repeat first observation during warmup',
    'protected_modes':'original at zero, negative, mixed and common-speed commands'}
if phase_mode:
 inherited=checkpoint.get('deployment_metadata')
 if inherited is None:
  teacher=onnx.load(a.metadata_model or str(ROOT/'artifacts/phase_v59_full/policy.onnx'))
  inherited={p.key:p.value for p in teacher.metadata_props}
 properties.update(inherited)
 properties.update(factory_finetuning='factory native MLP with zero-initialized phase/heading features; direct weight fine-tuning',input_dimension='76',phase_reference='1',internal_feature_dimension=str(state['mlp.0.weight'].shape[1]))
 if checkpoint.get('recovery_profile')=='terrain':properties.update(recovery_trigger_tilt='0.3',recovery_settle_tilt='0.22')
 if checkpoint.get('recovery_profile')=='cautious':properties.update(recovery_trigger_tilt='0.12',recovery_settle_tilt='0.06')
 if checkpoint.get('recovery_profile')=='filtered':
  properties.update(recovery_trigger_tilt='0.3',recovery_settle_tilt='0.22',recovery_tilt_filter_tau_s='0.5',recovery_filtered_trigger_tilt='0.1',recovery_filtered_settle_tilt='0.06')
 properties['tilt_guard_json']=json.dumps(checkpoint.get('tilt_guard',(.25,.35)))
 if checkpoint.get('support_state_dict') is not None:
  properties.update(wheel_support_guard='measured SDK57 and torque16; contact forces used as training labels only',support_guard_count_range='2.2,2.8')
 if checkpoint.get('eligibility_state_dict') is not None:properties.update(reference_eligibility_guard='SDK57 and measured torque16; verified normal gait preserved',eligibility_probability_range='0.2,0.8')
onnx.helper.set_model_props(model,properties)
onnx.checker.check_model(model);onnx.save(model,str(out/'policy.onnx'))
session=ort.InferenceSession(str(out/'policy.onnx'),providers=['CPUExecutionProvider'])
rng=np.random.default_rng(17001);error=0.;protected=0.
for i in range(150):
 x=rng.normal(0,.1,(1,dimension)).astype(np.float32);x[:,offset+5]=-1.
 x[:,offset+6:offset+9]=[[0,.05,0],[.05,0,0],[0,0,.05],[0,0,0],[-.05,0,0],[0,-.05,0],[0,0,-.05],[.5,0,0],[0,.3,0],[0,0,.4]][i%10]
 if phase_mode:x[:,57:59]=rng.uniform(size=(1,2))
 with torch.no_grad():
  y=policy(torch.from_numpy(x)).numpy();ref=original(torch.from_numpy(x[:,offset:offset+57])).numpy();jit=traced(torch.from_numpy(x)).numpy()
 error=max(error,float(np.max(np.abs(y-session.run(None,{'obs':x})[0]))),float(np.max(np.abs(y-jit))))
 if i%10>=3:protected=max(protected,float(np.max(np.abs(y-ref))))
assert error<2e-5 and protected==0.,(error,protected)
differences=[]
for key,value in original.state_dict().items():
 if not key.startswith(('mlp.0.','mlp.2.')):continue
 current=low.state_dict()[key]
 if key=='mlp.0.weight':current=current[:,:57] if phase_mode else current[:,-57:]
 differences.append(float((current-value).abs().max()))
frozen=max(differences)
factory_error=0.
for key,value in original.state_dict().items():
 if 'factory.'+key in state:factory_error=max(factory_error,float((state['factory.'+key]-value).abs().max()))
assert factory_error==0.,factory_error
report={'checkpoint':a.checkpoint,'input_dimension':dimension,'onnx_jit_max_error':error,'protected_mode_max_error':protected,
    'first_two_layers_max_difference':frozen,'frozen_factory_max_difference':factory_error,'sha256':hashlib.sha256((out/'policy.onnx').read_bytes()).hexdigest()}
(out/'deployment_metadata.json').write_text(json.dumps(properties,indent=2))
(out/'verification.json').write_text(json.dumps(report,indent=2));print('FACTORY_EXPORTED',report)
