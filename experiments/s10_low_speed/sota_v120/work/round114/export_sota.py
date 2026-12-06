"""Export the SDK76 torque-conditioned native policy and verify its contract."""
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
sys.path[:0]=[str(ROOT/'round114'),str(ROOT/'round60'),str(ROOT)]
from sota_policy import TorquePhaseActor,SotaComposite
from factory_phase_policy import FactoryPhaseActor,PhaseComposite
from s10_policy import load_baseline


def build(cp,baseline):
    low=TorquePhaseActor()
    low.load_state_dict({k:v for k,v in cp['actor_state_dict'].items() if k.startswith('mlp.')})
    assert cp['internal_feature_dimension']==82
    return SotaComposite(load_baseline(baseline),low,cp['forward_calibration'],
        cp['tilt_guard'],None,cp['eligibility_state_dict']).eval()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--tag',required=True)
    parser.add_argument('--baseline',default=str(ROOT/'sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx'))
    parser.add_argument('--parent',default=str(ROOT/'runs/round109_eligible/candidate.pt'))
    parser.add_argument('--output')
    args=parser.parse_args();torch.set_num_threads(2)
    cp=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    parent=torch.load(args.parent,map_location='cpu',weights_only=False)
    model=build(cp,args.baseline)
    old_low=FactoryPhaseActor()
    old_low.load_state_dict({k:v for k,v in parent['actor_state_dict'].items() if k.startswith('mlp.')})
    old=PhaseComposite(load_baseline(args.baseline),old_low,parent['forward_calibration'],
        parent.get('tilt_guard',(.25,.35)),None,parent['eligibility_state_dict']).eval()
    factory=load_baseline(args.baseline).eval()
    for parameter in model.parameters():parameter.requires_grad_(False)
    out=Path(args.output) if args.output else ROOT/'artifacts'/args.tag
    out.mkdir(exist_ok=True,parents=True)
    sample=torch.zeros(1,76);sample[:,5]=-1.;sample[:,7]=.05;sample[:,58]=1.
    traced=torch.jit.trace(model,sample);traced.save(str(out/'policy_jit.pt'))
    torch.onnx.export(model,sample,str(out/'policy.onnx'),input_names=['obs'],output_names=['actions'],
        opset_version=17,dynamo=False)
    metadata=dict(cp['deployment_metadata'])
    assert metadata['recovery_filter_lateral_only']=='0'
    assert metadata['reset_on_phase_mode_change']=='1'
    assert metadata['internal_feature_dimension']=='82'
    metadata.update(unpublished_continuation=args.tag,sota_variant=cp['sota_variant'],
        factory_finetuning='Inherited factory-derived66-feature native MLP;16 measured-torque input columns zero at initialization; all native layers fine-tuned',
        input_dimension='76',internal_feature_dimension='82',
        torque_feature_scale='Nm/10; SDK channels60:76 contain Nm/50',
        protected_modes='Factory at zero, negative, mixed and common-speed commands; v110 calibrated X branch unchanged',
        tilt_guard_json=json.dumps(cp['tilt_guard']),x_tilt_guard_json='[0.25,0.35]',
        publication_hold='1',temperature_observed='0',thermal_model_calibrated='0')
    if cp.get('motion_focused',False):metadata['motion_focused']='1'
    graph=onnx.load(str(out/'policy.onnx'));onnx.helper.set_model_props(graph,metadata)
    onnx.checker.check_model(graph);onnx.save(graph,str(out/'policy.onnx'))
    options=ort.SessionOptions();options.intra_op_num_threads=1;options.inter_op_num_threads=1
    session=ort.InferenceSession(str(out/'policy.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
    commands=[[0,.05,0],[.05,0,0],[0,0,.05],[0,0,0],[-.05,0,0],[0,-.05,0],
        [0,0,-.05],[.5,0,0],[0,.3,0],[0,0,.4],[.05,.05,0],[0,.05,.05]]
    rng=np.random.default_rng(264114);maximum=0.;protected=0.;forward=0.;finite=True
    for i in range(480):
        obs=rng.normal(0,.15,(1,76)).astype(np.float32);obs[:,5]=-1.
        mode=i%len(commands);obs[:,6:9]=commands[mode]
        obs[:,57]=rng.uniform();obs[:,58]=rng.uniform();obs[:,59]=rng.uniform(-.5,.5)
        with torch.no_grad():
            tensor=torch.from_numpy(obs);expected=model(tensor).numpy()
            reference=factory(tensor[:,:57]).numpy();previous=old(tensor).numpy()
            jit=traced(tensor).numpy()
        actual=session.run(None,{'obs':obs})[0]
        finite=finite and bool(np.isfinite(actual).all())
        maximum=max(maximum,float(abs(expected-actual).max()),float(abs(expected-jit).max()))
        if mode>=3:protected=max(protected,float(abs(expected-reference).max()))
        if mode==1:forward=max(forward,float(abs(expected-previous).max()))
    assert finite and maximum<2.e-5 and protected==0. and forward==0.,(finite,maximum,protected,forward)
    frozen=max(float((cp['actor_state_dict']['factory.'+k]-v).abs().max()) for k,v in factory.state_dict().items())
    assert frozen==0.,frozen
    compact={k:v for k,v in cp.items() if k not in ['optimizer_state_dict','critic_state_dict']}
    compact.update(deployment_metadata=metadata,publication_hold=True,
        continuation_source_sha256=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest())
    run=out if args.output else ROOT/'runs'/args.tag;run.mkdir(exist_ok=True,parents=True)
    torch.save(compact,run/'candidate.pt')
    receipt={'checkpoint':args.checkpoint,'variant':cp['sota_variant'],'input_dimension':76,
        'internal_feature_dimension':82,'onnx_jit_max_error':maximum,'protected_mode_max_error':protected,
        'calibrated_x_vs_v110_max_error':forward,'frozen_factory_max_error':frozen,
        'sha256':hashlib.sha256((out/'policy.onnx').read_bytes()).hexdigest(),
        'publication':'hold','thermal_model_calibrated':False,'temperature_observed':False}
    (out/'verification.json').write_text(json.dumps(receipt,indent=2))
    (out/'deployment_metadata.json').write_text(json.dumps(metadata,indent=2))
    print('SOTA_EXPORTED',json.dumps(receipt),flush=True)


if __name__=='__main__':main()
