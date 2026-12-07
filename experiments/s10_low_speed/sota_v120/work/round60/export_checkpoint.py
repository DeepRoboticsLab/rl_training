"""Export a saved residual without starting Isaac Sim."""
from pathlib import Path
import argparse
import json
import sys
import torch
from torch import nn
import onnx
import onnxruntime as ort
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from s10_round60_actor import SmoothResidualPolicy

p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--teacher',required=True)
p.add_argument('--teacher_onnx',required=True);p.add_argument('--output',required=True);a=p.parse_args()
torch.set_num_threads(2)
state=torch.load(a.checkpoint,map_location='cpu',weights_only=False)['actor_state_dict']
teacher=torch.jit.load(a.teacher,map_location='cpu').eval()
mlp=nn.Sequential(nn.Linear(77,128),nn.ELU(),nn.Linear(128,128),nn.ELU(),nn.Linear(128,64),nn.ELU(),nn.Linear(64,16))
weights={k.removeprefix('mlp.'):v for k,v in state.items() if k.startswith('mlp.')}
mlp.load_state_dict(weights)
policy=SmoothResidualPolicy(teacher,mlp,state['scale']).eval()
for parameter in policy.parameters():parameter.requires_grad_(False)
out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
example=torch.zeros(1,76);example[:,5]=-1.;example[:,7]=.05;example[:,58]=1.
traced=torch.jit.trace(policy,example)
traced.save(str(out/'policy_jit.pt'))
torch.onnx.export(traced,example,str(out/'policy.onnx'),input_names=['obs'],output_names=['actions'],opset_version=17,dynamo=False)
original=onnx.load(a.teacher_onnx);model=onnx.load(str(out/'policy.onnx'))
metadata={x.key:x.value for x in original.metadata_props};metadata['residual_training']='round60 official terrain PPO; measured proprioception only'
options=Path(a.checkpoint).parent/'round60_options.json'
if options.exists() and json.loads(options.read_text()).get('clock_recovery')=='terrain':
 metadata.update(recovery_trigger_tilt='0.3',recovery_settle_tilt='0.22')
onnx.helper.set_model_props(model,metadata);onnx.checker.check_model(model);onnx.save(model,str(out/'policy.onnx'))
session=ort.InferenceSession(str(out/'policy.onnx'),providers=['CPUExecutionProvider'])
rng=np.random.default_rng(16060);error=0.;protected=0.
for i in range(100):
 x=rng.normal(0,.1,(1,76)).astype(np.float32);x[:,5]=-1.;x[:,57:59]=rng.uniform(size=(1,2))
 x[:,6:9]=[[0,.05,0],[0,0,0],[.05,0,0],[0,0,.05],[0,.3,0]][i%5]
 with torch.no_grad(),torch.jit.optimized_execution(False):
  y=policy(torch.from_numpy(x)).numpy();ref=teacher(torch.from_numpy(x)).numpy()
 error=max(error,float(np.max(np.abs(y-session.run(None,{'obs':x})[0]))))
 if i%5!=0:protected=max(protected,float(np.max(np.abs(y-ref))))
assert error<2e-4 and protected==0.,(error,protected)
(out/'verification.json').write_text(json.dumps({'checkpoint':a.checkpoint,'max_error':error,'other_modes_difference':protected},indent=2))
print('EXPORTED',a.output,error,protected)
