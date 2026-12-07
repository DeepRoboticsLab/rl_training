"""Export history velocity feedback with unchanged original native columns."""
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
sys.path[:0]=[str(ROOT/'round116'),str(ROOT/'round114'),str(ROOT/'round60'),str(ROOT)]
from history_policy import HistoryLow,HistoryComposite
from velocity_model import VelocityEstimator
from s10_policy import load_baseline
from factory_phase_policy import FactoryPhaseActor,PhaseComposite

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--tag',required=True)
    a=p.parse_args();torch.set_num_threads(2)
    baseline=ROOT/'sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx'
    cp=torch.load(a.checkpoint,map_location='cpu',weights_only=False);assert cp['history_velocity']
    low=HistoryLow(cp.get('velocity_error',False),cp.get('lateral_only_velocity_feedback',False));low.load_state_dict({k:v for k,v in cp['actor_state_dict'].items() if k.startswith('mlp.')})
    estimator=VelocityEstimator(10);estimator.load_state_dict(cp['velocity_estimator_state_dict'])
    protected_low=None
    if cp.get('lateral_controller_only',False):
        protected_low=FactoryPhaseActor();protected_low.load_state_dict(cp['protected_low_state_dict'])
    if 'posture_projection' in cp:
        sys.path.insert(0,str(ROOT/'round122'))
        from posture_projection import ProjectedLow
        low=ProjectedLow(low,**cp['posture_projection'])
    model=HistoryComposite(load_baseline(baseline),low,estimator,cp['forward_calibration'],cp['eligibility_state_dict'],protected_low).eval()
    factory=load_baseline(baseline).eval();parent=torch.load(ROOT/'runs/round109_eligible/candidate.pt',map_location='cpu',weights_only=False)
    native_error=0.
    for key,value in parent['actor_state_dict'].items():
        if not key.startswith('mlp.'):continue
        current=cp['actor_state_dict'][key]
        if key=='mlp.0.weight':current=current[:,:66]
        native_error=max(native_error,float((current-value).abs().max()))
    if cp.get('old_native_weights_frozen',True):assert native_error==0.,native_error
    torque_columns=float(cp['actor_state_dict']['mlp.0.weight'][:,66:82].abs().max())
    if cp.get('adapter_start')==82:assert torque_columns==0.,torque_columns
    previous_low=FactoryPhaseActor();previous_low.load_state_dict({k:v for k,v in parent['actor_state_dict'].items() if k.startswith('mlp.')})
    previous=PhaseComposite(factory,previous_low,parent['forward_calibration'],parent.get('tilt_guard',(.25,.35)),None,parent['eligibility_state_dict']).eval()
    for parameter in model.parameters():parameter.requires_grad_(False)
    out=ROOT/'artifacts'/a.tag;out.mkdir(exist_ok=True,parents=True)
    sample=torch.zeros(1,589);sample[:,-71]=-1.;sample[:,-69]=.05;sample[:,-18]=1.
    traced=torch.jit.trace(model,sample);traced.save(str(out/'policy_jit.pt'))
    torch.onnx.export(model,sample,str(out/'policy.onnx'),input_names=['obs'],output_names=['actions'],opset_version=17,dynamo=False)
    metadata=dict(cp['deployment_metadata']);metadata.update(input_dimension='589',internal_feature_dimension='84',
        velocity_history_frames='10',history_layout='9past57_then_current76',history_order='oldest_to_newest; repeat first sensor frame at initialization',
        unpublished_continuation=a.tag,velocity_estimator='frozen SDK57x10; commands masked; outputs body-frame vx/vy in m/s',
        old_native_weights_frozen=str(int(cp.get('old_native_weights_frozen',True))),new_native_columns='measured torque16 and estimated velocity2; first augmentation zero-initialized; inherited on continuation',
        publication_hold='1',temperature_observed='0',thermal_model_calibrated='0',velocity_error_features=str(int(cp.get('velocity_error',False))))
    if cp.get('factory_budget_reference',False):metadata['motor_load_budget_reference']='original factory per-joint q90; uncalibrated torque proxy'
    if cp.get('lateral_controller_only',False):metadata['frozen_nonlateral_reference']='v110 native low-speed yaw; original/calibrated common and X branches'
    if 'posture_projection' in cp:metadata['posture_projection']=json.dumps(cp['posture_projection'])
    graph=onnx.load(str(out/'policy.onnx'));onnx.helper.set_model_props(graph,metadata);onnx.checker.check_model(graph);onnx.save(graph,str(out/'policy.onnx'))
    options=ort.SessionOptions();options.intra_op_num_threads=1
    session=ort.InferenceSession(str(out/'policy.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
    rng=np.random.default_rng(264116);maximum=0.;protected=0.;x_error=0.
    commands=[[0,.05,0],[.05,0,0],[0,0,.05],[0,0,0],[-.05,0,0],[0,-.05,0],[0,0,-.05],
        [.5,0,0],[0,.3,0],[0,0,.4],[.05,.05,0],[0,.05,.05]]
    for i in range(480):
        x=rng.normal(0,.15,(1,589)).astype(np.float32);current=x[:,-76:];current[:,5]=-1.
        mode=i%len(commands);current[:,6:9]=commands[mode];current[:,57:59]=rng.uniform(size=(1,2))
        with torch.no_grad():
            tensor=torch.from_numpy(x);expected=model(tensor).numpy();jit=traced(tensor).numpy()
            original=factory(torch.from_numpy(current[:,:57])).numpy();old=previous(torch.from_numpy(current)).numpy()
        actual=session.run(None,{'obs':x})[0];assert np.isfinite(actual).all()
        maximum=max(maximum,float(np.abs(expected-actual).max()),float(np.abs(expected-jit).max()))
        if mode>=3:protected=max(protected,float(np.abs(expected-original).max()))
        if mode==1:x_error=max(x_error,float(np.abs(expected-old).max()))
    assert maximum<2.e-5 and protected==0. and x_error==0.,(maximum,protected,x_error)
    report={'checkpoint':a.checkpoint,'input_dimension':589,'history_frames':10,'internal_feature_dimension':84,
        'old_native_weights_max_error':native_error,'onnx_jit_max_error':maximum,'protected_mode_max_error':protected,
        'new_torque_columns_max_abs':torque_columns,'velocity_error_features':cp.get('velocity_error',False),
        'calibrated_x_vs_v110_max_error':x_error,'sha256':hashlib.sha256((out/'policy.onnx').read_bytes()).hexdigest(),
        'publication_hold':True,'thermal_model_calibrated':False}
    (out/'verification.json').write_text(json.dumps(report,indent=2));(out/'deployment_metadata.json').write_text(json.dumps(metadata,indent=2))
    compact={k:v for k,v in cp.items() if k not in ['optimizer_state_dict','critic_state_dict']}
    compact['deployment_metadata']=metadata;run=ROOT/'runs'/a.tag;run.mkdir(exist_ok=True,parents=True);torch.save(compact,run/'candidate.pt')
    print('HISTORY_EXPORTED',json.dumps(report),flush=True)
