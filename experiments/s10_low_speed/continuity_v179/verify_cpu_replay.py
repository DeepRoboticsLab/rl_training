"""Standalone CPU replay of synthetic SDK states; no robot or simulator is used."""
from pathlib import Path
import sys,json,argparse,hashlib,platform
import numpy as np
import onnxruntime as ort
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'reference'))
from phase_onnx_bridge import PhaseOnnxBridge
p=argparse.ArgumentParser();p.add_argument('--output',type=Path);a=p.parse_args()
model=ROOT/'model/policy.onnx';data=np.load(ROOT/'evidence/native_replay.npz');actor=PhaseOnnxBridge(model)
mapping=np.array([0,1,2,4,5,6,8,9,10,12,13,14,3,7,11,15]);policy_for_robot=np.argsort(mapping)
default=np.array([.05,-.35,.65,-.05,-.35,.65,.05,.35,-.65,-.05,.35,-.65,0.,0.,0.,0.]);scale=np.array([.125,.25,.25]*4+[5.]*4)
state_error=0.;target_error=0.
for step,packet,target,torque in zip(data['steps'],data['inputs'],data['targets'],data['torque_policy']):
    t=int(step)*.02;yaw=.02*np.sin(t*.3);roll=.01*np.sin(t*.5)
    if step>=7600:roll=.58*(1.-np.cos(2.*np.pi*(step%200)/200.))*.5
    rotation=np.array([[np.cos(yaw),-np.sin(yaw),0.],[np.sin(yaw),np.cos(yaw),0.],[0.,0.,1.]])@np.array([[1.,0.,0.],[0.,np.cos(roll),-np.sin(roll)],[0.,np.sin(roll),np.cos(roll)]])
    actor.set_orientation(rotation);actor.set_torques(torque);action=actor(packet[-76:][:57].copy(),t)
    state_error=max(state_error,float(np.abs(actor.last_input-packet).max()));action*=min(1.,int(step)/150.);goal=default+action*scale
    predicted=np.array([goal[policy_for_robot[r]] if r%4!=3 else action[policy_for_robot[r]]*5. for r in range(16)])
    target_error=max(target_error,float(np.abs(predicted-target).max()))
result={'model_sha256':hashlib.sha256(model.read_bytes()).hexdigest(),'synthetic_frames':len(data['steps']),'Python':platform.python_version(),'NumPy':np.__version__,'ONNXRuntime':ort.__version__,'state_max_abs_error':state_error,'target_max_abs_error':target_error,'pass':state_error<1.e-5 and target_error<2.e-5,'robot_connected':False}
if a.output:a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2));assert result['pass']
