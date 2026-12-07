import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from recovery_bridge import RecoveryBridge as PhaseOnnxBridge

path=Path(sys.argv[1])
data=np.loadtxt(sys.argv[2],delimiter=',')
bridge=PhaseOnnxBridge(path)
robot_to_policy=[0,1,2,4,5,6,8,9,10,12,13,14,3,7,11,15]
policy_to_robot=np.argsort(robot_to_policy)
default=np.array([.05,-.35,.65,-.05,-.35,.65,.05,.35,-.65,-.05,.35,-.65,0.,0.,0.,0.])
scale=np.array([.125,.25,.25]*4+[5.]*4)
state_error=0.;target_error=0.
for row in data:
    step=int(row[0]);t=step*.02;full=row[1:590].astype(np.float32);obs=full[-76:]
    angle=.02*np.sin(t*.3)
    rotation=np.array([[np.cos(angle),-np.sin(angle),0.],[np.sin(angle),np.cos(angle),0.],[0.,0.,1.]])
    roll=.15 if 220<=step<280 or 420<=step<480 else (.36 if 280<=step<310 else 0.)
    rotation=rotation@np.array([[1.,0.,0.],[0.,np.cos(roll),-np.sin(roll)],[0.,np.sin(roll),np.cos(roll)]])
    bridge.set_orientation(rotation)
    bridge.set_torques((np.arange(16)*.2)[robot_to_policy])
    action=bridge(obs[:57],t)
    state_error=max(state_error,float(np.max(np.abs(full-bridge.last_input))))
    action*=min(1.,step/150.)
    target=default+action*scale
    native=row[590:].reshape(16,2)
    for j in range(16):
        k=policy_to_robot[j]
        expected=target[k] if j%4!=3 else action[k]*5.
        actual=native[j,0 if j%4!=3 else 1]
        target_error=max(target_error,abs(actual-expected))
assert data[255,572]==0.,'Persistent lateral tilt should have entered recovery'
assert data[495,572]==0.,'Persistent yaw tilt must also enter recovery'
assert state_error<2e-5,state_error
assert target_error<2e-4,target_error
report={'sdk_clock_torque_observation_max_abs_error':state_error,
        'sdk_joint_target_max_abs_error':target_error,'samples':len(data),'recovery_filter':'global Y and yaw','temperature_observed':False}
(path.parent/'sdk_v110_trace_verification.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report))
