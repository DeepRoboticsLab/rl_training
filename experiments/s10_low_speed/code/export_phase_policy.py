"""Export and verify the 76-D measured-state policy, including its clock contract."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from s10_policy import load_baseline,CalibratedPolicy
from s10_phase_torch import PhaseLateralPolicy


class ExtendedPhase(nn.Module):
    def __init__(self,expert):
        super().__init__()
        self.expert=expert
    def forward(self,obs):
        return self.expert(obs[:,:60])


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--baseline',required=True)
    p.add_argument('--phase_parameters',required=True)
    p.add_argument('--checkpoint')
    p.add_argument('--zero_residual_wheels',action='store_true')
    p.add_argument('--calibration')
    p.add_argument('--output',required=True)
    p.add_argument('--yaw_gait',action='store_true')
    p.add_argument('--yaw_stride_scale',type=float,default=1.)
    p.add_argument('--recovery')
    p.add_argument('--preserve_heading_on_recovery',action='store_true')
    p.add_argument('--yaw_parameters')
    p.add_argument('--trajectory')
    args=p.parse_args()
    torch.set_num_threads(2)
    parameters=json.loads(Path(args.phase_parameters).read_text())['parameters']
    yaw_parameters=json.loads(Path(args.yaw_parameters).read_text())['parameters'] if args.yaw_parameters else None
    trajectory=json.loads(Path(args.trajectory).read_text())['trajectory'] if args.trajectory else {}
    if args.checkpoint:
        from s10_residual_export import load_residual_policy
        policy=load_residual_policy(args.checkpoint,args.phase_parameters,args.baseline)
        if args.zero_residual_wheels:
            with torch.no_grad():policy.cartesian_scale[-4:]=0.
    else:
        policy=ExtendedPhase(PhaseLateralPolicy(load_baseline(args.baseline),parameters,
            yaw_enabled=args.yaw_gait,yaw_stride_scale=args.yaw_stride_scale,yaw_parameters=yaw_parameters,**trajectory))
    if args.calibration:
        calibration=json.loads(Path(args.calibration).read_text())
        policy.expert.baseline=CalibratedPolicy(policy.expert.baseline,calibration['best_commands'],calibration['action_parameters'])
    policy.eval()
    output=Path(args.output)
    output.mkdir(parents=True,exist_ok=True)
    example=torch.zeros((1,76));example[:,5]=-1.;example[:,7]=.05;example[:,58]=1.
    torch.onnx.export(policy,example,str(output/'policy.onnx'),input_names=['obs'],output_names=['actions'],
                      opset_version=17,dynamo=False)
    model=onnx.load(str(output/'policy.onnx'))
    metadata={'phase_period_s':str(parameters[3]),'phase_transition_s':'2.0','control_period_s':'.02',
              'observation_layout':'SDK57,phase,blend,relative_heading_rad,measured_joint_torque_policy_order_div50',
              'baseline_sha256':hashlib.sha256(Path(args.baseline).read_bytes()).hexdigest(),
              'phase_parameters_json':json.dumps(parameters)}
    if args.yaw_gait:metadata['yaw_phase_enabled']='1'
    if args.preserve_heading_on_recovery:metadata['preserve_heading_on_recovery']='1'
    if args.zero_residual_wheels:metadata['residual_wheels']='disabled'
    if yaw_parameters is not None:metadata['yaw_parameters_json']=json.dumps(yaw_parameters)
    if yaw_parameters is not None and abs(yaw_parameters[3]-parameters[3])>1e-8:
        metadata['yaw_phase_period_s']=str(yaw_parameters[3])
        metadata['reset_on_phase_mode_change']='1'
    if trajectory:metadata['trajectory_json']=json.dumps(trajectory)
    if args.recovery:
        recovery=json.loads(Path(args.recovery).read_text())['settings']
        metadata['recovery_enabled']='1'
        metadata.update({'recovery_'+key:str(value) for key,value in recovery.items()})
    onnx.helper.set_model_props(model,metadata)
    onnx.checker.check_model(model)
    onnx.save(model,str(output/'policy.onnx'))
    traced=torch.jit.trace(policy,example)
    traced.save(str(output/'policy_jit.pt'))
    session=ort.InferenceSession(str(output/'policy.onnx'),providers=['CPUExecutionProvider'])
    rng=np.random.default_rng(938)
    error=0.
    for i in range(200):
        x=rng.normal(0.,.1,(1,76)).astype(np.float32)
        x[:,5]=-1.;x[:,6:9]=[[0.,.05,0.],[0.,0.,0.],[.05,0.,0.],[0.,0.,.05]][i%4]
        x[:,57]=rng.uniform();x[:,58]=rng.uniform();x[:,59]=rng.uniform(-.2,.2)
        with torch.inference_mode():
            y=policy(torch.from_numpy(x)).numpy()
            jit=traced(torch.from_numpy(x)).numpy()
        ort_y=session.run(['actions'],{'obs':x})[0]
        error=max(error,float(np.max(np.abs(y-ort_y))),float(np.max(np.abs(y-jit))))
    assert error<2e-4,error
    protected=torch.randn(1400,76)*.05
    protected[:,5]=-1.
    commands=torch.tensor([[0.,0.,0.],[-.05,0.,0.],[0.,-.05,0.],[0.,0.,-.05],[.3,0.,0.],[0.,.3,0.],[0.,0.,.3]])
    protected[:,6:9]=commands.repeat_interleave(200,0)
    original=load_baseline(args.baseline)
    with torch.inference_mode():
        preservation=float((policy(protected)-original(protected[:,:57])).abs().max())
    assert preservation==0.,preservation
    report={'args':vars(args),'metadata':metadata,'onnx_jit_max_abs_error':error,
            'protected_region_max_abs_error':preservation,
            'sha256':hashlib.sha256((output/'policy.onnx').read_bytes()).hexdigest()}
    (output/'verification.json').write_text(json.dumps(report,indent=2))
    (output/'phase_parameters.json').write_text(json.dumps({'parameters':parameters},indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
