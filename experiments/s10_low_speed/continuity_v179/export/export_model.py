"""Re-export v179 from inference-only tensors; no training dataset is required."""
from pathlib import Path
from types import SimpleNamespace
import sys, argparse, json, hashlib
import numpy as np
import torch, onnx, onnxruntime as ort
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
from vector_feedback_policy import GoalPolicy,NormalizedGoalLow91
from continuous_policy import SmoothLow
from velocity_model import VelocityEstimator
from support_estimator import ReferenceEligibilityEstimator
from s10_policy import load_baseline,CalibratedPolicy
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
torch.set_num_threads(1)
original=load_baseline(ROOT/'original_policy.onnx')
cal=json.loads((ROOT/'calibration.json').read_text())
model=GoalPolicy(SimpleNamespace(original=original,low=SmoothLow(True,True),estimator=VelocityEstimator(10),eligibility=ReferenceEligibilityEstimator(),forward_actor=CalibratedPolicy(original,cal['best_commands'],cal['action_parameters'])),NormalizedGoalLow91()).eval()
model.load_state_dict(torch.load(ROOT/'inference_weights.pt',map_location='cpu',weights_only=True))
for parameter in model.parameters():parameter.requires_grad_(False)
a.output.mkdir(parents=True,exist_ok=True)
x=torch.zeros(1,589);x[:,-71]=-1.;x[:,-69]=.1;x[:,-18]=1.
torch.jit.trace(model,x).save(str(a.output/'policy_jit.pt'))
torch.onnx.export(model,x,str(a.output/'policy.onnx'),input_names=['obs'],output_names=['actions'],opset_version=17,dynamo=False)
metadata=json.loads((ROOT.parent/'model/deployment_metadata.json').read_text())
graph=onnx.load(str(a.output/'policy.onnx'));onnx.helper.set_model_props(graph,metadata);onnx.checker.check_model(graph);onnx.save(graph,str(a.output/'policy.onnx'))
opts=ort.SessionOptions();opts.intra_op_num_threads=1
session=ort.InferenceSession(str(a.output/'policy.onnx'),opts,providers=['CPUExecutionProvider'])
frozen=ort.InferenceSession(str(ROOT.parent/'model/policy.onnx'),opts,providers=['CPUExecutionProvider'])
rng=np.random.default_rng(180);error=0.;torch_error=0.
for i in range(240):
    packet=rng.normal(0,.1,(1,589)).astype(np.float32);c=packet[:,-76:];c[:,5]=-1.;c[:,6:9]=rng.uniform(-.3,.3,(1,3));c[:,57:59]=rng.uniform(0,1,(1,2))
    got=session.run(None,{'obs':packet})[0];expected=frozen.run(None,{'obs':packet})[0]
    with torch.no_grad():native=model(torch.from_numpy(packet)).numpy()
    error=max(error,float(np.abs(got-expected).max()));torch_error=max(torch_error,float(np.abs(got-native).max()))
result={'frozen_sha256':hashlib.sha256((ROOT.parent/'model/policy.onnx').read_bytes()).hexdigest(),'reexport_sha256':hashlib.sha256((a.output/'policy.onnx').read_bytes()).hexdigest(),'samples':240,'frozen_max_abs_error':error,'Torch_ONNX_max_abs_error':torch_error,'pass':error<1.e-6 and torch_error<2.e-5,'training_data_included':False}
(a.output/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));assert result['pass']
