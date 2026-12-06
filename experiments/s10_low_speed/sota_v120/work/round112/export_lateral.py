"""Export a Y-only native continuation, preserving v110 for the other modes."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
ROOT=Path(__file__).resolve().parent.parent;sys.path[:0]=[str(ROOT),str(ROOT/'round60')]
from factory_phase_policy import FactoryPhaseActor,PhaseComposite
from s10_policy import load_baseline
BASELINE_PATH=ROOT/'sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx'


def build(cp):
    low=FactoryPhaseActor();low.load_state_dict({k:v for k,v in cp['actor_state_dict'].items() if k.startswith('mlp.')})
    return PhaseComposite(load_baseline(BASELINE_PATH),low,
        cp.get('forward_calibration'),cp.get('tilt_guard',(.25,.35)),None,cp.get('eligibility_state_dict')).eval()


class LateralContinuation(nn.Module):
    def __init__(self,protected,candidate):super().__init__();self.protected=protected;self.candidate=candidate
    def forward(self,obs):
        c=obs[:,6:9];other=torch.maximum(c[:,0:1].abs(),c[:,2:3].abs())
        w=torch.clamp((c[:,1:2]-other)/.015,0.,1.)*torch.clamp((.02-other)/.01,0.,1.)
        return (1.-w)*self.protected(obs)+w*self.candidate(obs)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--tag',required=True)
    p.add_argument('--baseline',default=str(ROOT/'model/original_policy.onnx' if (ROOT/'model/original_policy.onnx').exists() else BASELINE_PATH))
    p.add_argument('--output');a=p.parse_args();BASELINE_PATH=Path(a.baseline)
    torch.set_num_threads(2)
    cp=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    old=cp.get('protected_checkpoint_state') or torch.load(ROOT/'runs/round109_eligible/candidate.pt',map_location='cpu',weights_only=False)
    protected=build(old);candidate=build(cp);model=LateralContinuation(protected,candidate).eval()
    for parameter in model.parameters():parameter.requires_grad_(False)
    out=Path(a.output) if a.output else ROOT/'artifacts'/a.tag;out.mkdir(exist_ok=True,parents=True)
    sample=torch.zeros(1,76);sample[:,5]=-1.;sample[:,7]=.05;sample[:,58]=1.
    traced=torch.jit.trace(model,sample);traced.save(str(out/'policy_jit.pt'))
    torch.onnx.export(model,sample,str(out/'policy.onnx'),input_names=['obs'],output_names=['actions'],opset_version=17,dynamo=False)
    metadata=cp.get('deployment_metadata')
    if metadata is None:
        source=ROOT/'model/policy.onnx' if (ROOT/'model/policy.onnx').exists() else ROOT/'artifacts/round109_eligible/policy.onnx'
        metadata={m.key:m.value for m in onnx.load(str(source)).metadata_props}
    else:metadata=dict(metadata)
    metadata.update(unpublished_continuation=a.tag,lateral_only_continuation='1',
        protected_modes='v110 at X, yaw, zero, negative and common-speed commands; fine-tuned native MLP for positive pure Y',
        tilt_guard_json=json.dumps(cp.get('tilt_guard',(.25,.35))))
    graph=onnx.load(str(out/'policy.onnx'));onnx.helper.set_model_props(graph,metadata);onnx.checker.check_model(graph);onnx.save(graph,str(out/'policy.onnx'))
    options=ort.SessionOptions();options.intra_op_num_threads=1
    session=ort.InferenceSession(str(out/'policy.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
    rng=np.random.default_rng(266112);maximum=0.;protected_error=0.;torch_protected_error=0.
    for i in range(400):
        obs=rng.normal(0,.15,(1,76)).astype(np.float32);obs[:,5]=-1.;obs[:,58]=rng.uniform()
        obs[:,6:9]=[[0,.05,0],[.05,0,0],[0,0,.05],[0,0,0],[-.05,0,0],[0,-.05,0],[0,0,-.05],[.5,0,0],[0,.3,0],[0,0,.4]][i%10]
        with torch.no_grad():expected=model(torch.from_numpy(obs)).numpy();old_output=protected(torch.from_numpy(obs)).numpy()
        actual=session.run(None,{'obs':obs})[0]
        maximum=max(maximum,float(abs(expected-actual).max()))
        if i%10!=0:
            protected_error=max(protected_error,float(abs(actual-old_output).max()))
            torch_protected_error=max(torch_protected_error,float(abs(expected-old_output).max()))
    assert maximum<2.e-5 and protected_error<2.e-5 and torch_protected_error==0.,(maximum,protected_error,torch_protected_error)
    compact={k:v for k,v in cp.items() if k not in ['optimizer_state_dict','critic_state_dict','protected_checkpoint_state']}
    compact.update(lateral_only=True,protected_checkpoint_state=old,publication_hold=True,deployment_metadata=metadata,
        continuation_source_sha256=hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest())
    run=out if a.output else ROOT/'runs'/a.tag;run.mkdir(exist_ok=True,parents=True);torch.save(compact,run/'candidate.pt')
    report={'source':a.checkpoint,'input_dimension':76,'onnx_torch_max_error':maximum,
        'protected_modes_torch_error':torch_protected_error,'protected_modes_onnx_error':protected_error,
        'sha256':hashlib.sha256((out/'policy.onnx').read_bytes()).hexdigest(),'publication':'hold'}
    (out/'verification.json').write_text(json.dumps(report,indent=2));(out/'deployment_metadata.json').write_text(json.dumps(metadata,indent=2))
    print('LATERAL_EXPORTED',json.dumps(report),flush=True)
