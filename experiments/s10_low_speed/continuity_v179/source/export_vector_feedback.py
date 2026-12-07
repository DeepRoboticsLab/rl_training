"""Export the exact phase-aligned native continuation graph used in training."""
from pathlib import Path
from types import SimpleNamespace
import sys,argparse,json,hashlib
import torch,onnx,onnxruntime as ort,numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path[:0]=[str(HERE),str(ROOT/'round149'),str(ROOT/'round128'),str(ROOT/'round127'),str(ROOT/'round126'),str(ROOT/'round116'),str(ROOT/'round114'),str(ROOT/'round60'),str(ROOT)]
from vector_feedback_policy import GoalPolicy,NormalizedGoalLow91 as GoalLow89
from continuous_policy import SmoothLow
from velocity_model import VelocityEstimator
from support_estimator import ReferenceEligibilityEstimator
from s10_policy import load_baseline,CalibratedPolicy
p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--tag',required=True);p.add_argument('--metadata');a=p.parse_args()
torch.set_num_threads(1)
cp=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
parent=torch.load(ROOT/'runs/round120_selected/candidate.pt',map_location='cpu',weights_only=False)
old=SmoothLow(True,True);old.load_state_dict({k:v for k,v in parent['actor_state_dict'].items() if k.startswith('mlp.')})
new=GoalLow89();new.load_state_dict({k:v for k,v in cp['actor_state_dict'].items() if k.startswith('mlp.')})
estimator=VelocityEstimator(10);estimator.load_state_dict(cp['velocity_estimator_state_dict'])
eligibility=ReferenceEligibilityEstimator();eligibility.load_state_dict(parent['eligibility_state_dict'])
original=load_baseline(ROOT/'sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx')
cal=parent['forward_calibration'];forward=CalibratedPolicy(original,cal['best_commands'],cal['action_parameters'])
model=GoalPolicy(SimpleNamespace(original=original,low=old,estimator=estimator,eligibility=eligibility,forward_actor=forward),new).eval()
for parameter in model.parameters():parameter.requires_grad_(False)
out=ROOT/'artifacts'/a.tag;out.mkdir(parents=True,exist_ok=True)
x=torch.zeros(1,589);x[:,-71]=-1.;x[:,-69]=.1;x[:,-18]=1.
torch.jit.trace(model,x).save(str(out/'policy_jit.pt'))
torch.onnx.export(model,x,str(out/'policy.onnx'),input_names=['obs'],output_names=['actions'],opset_version=17,dynamo=False)
metadata_path=Path(a.metadata) if a.metadata else ROOT/'artifacts/round127_stateful_v9/deployment_metadata.json'
metadata=dict(cp['deployment_metadata'])
metadata.update(input_dimension='589',history_layout='9past57_then_current76_dominance_v4',runtime_contract='s10_continuous_dominance_v4',filter_blend_version='2',internal_feature_dimension='91',progressive_goal_conditioning='1',aligned_native_extension='1',unpublished_continuation=a.tag,publication_hold='1',native_extension_start='.05',native_extension_end='.06')
metadata.update(spatial_goal_y_cap_begin='.14',spatial_goal_y_cap_end='.16',spatial_goal_y_plateau='.15',spatial_goal_yaw_cap_begin='.19',spatial_goal_yaw_cap_end='.21',spatial_goal_yaw_plateau='.20',actual_command_drives_cadence_and_heading='1')
metadata.update(canonical_command_mapping='C1_magnitude_cap_preserves_Y_Yaw_direction',canonical_yaw_feedback='1',spatial_caps_unconditional='1',cadence_mixed_rule='normalized_squared_commands')
graph=onnx.load(str(out/'policy.onnx'));onnx.helper.set_model_props(graph,metadata);onnx.checker.check_model(graph);onnx.save(graph,str(out/'policy.onnx'))
opts=ort.SessionOptions();opts.intra_op_num_threads=1;session=ort.InferenceSession(str(out/'policy.onnx'),opts,providers=['CPUExecutionProvider'])
rng=np.random.default_rng(128);error=0.
for i in range(120):
    x=rng.normal(0,.1,(1,589)).astype(np.float32);c=x[:,-76:];c[:,5]=-1.;c[:,6:9]=[[0,.025,0],[0,.05,0],[0,.1,0],[0,.15,0],[0,.3,0],[0,0,.05],[0,0,.15],[.05,0,0]][i%8];c[:,57:59]=rng.uniform(0,1,(1,2))
    with torch.no_grad():expect=model(torch.from_numpy(x)).numpy()
    got=session.run(None,{'obs':x})[0];assert np.isfinite(got).all();error=max(error,float(np.abs(expect-got).max()))
assert error<2.e-5,error
report={'source_checkpoint':a.checkpoint,'checkpoint_sha256':hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest(),'runtime_metadata_source':'checkpoint.deployment_metadata','model_sha256':hashlib.sha256((out/'policy.onnx').read_bytes()).hexdigest(),'onnx_jit_max_abs_error':error,'old_native_weights_frozen':True,'new_native_weights_finetuned':True,'input_dimension':589,'official_acceptance':False}
(out/'verification.json').write_text(json.dumps(report,indent=2));(out/'deployment_metadata.json').write_text(json.dumps(metadata,indent=2));print('ALIGNED_NATIVE_EXPORTED',json.dumps(report))
