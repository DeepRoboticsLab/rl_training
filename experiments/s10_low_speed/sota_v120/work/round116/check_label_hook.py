"""A label-only callback must not change closed-loop physics or policy outputs."""
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'round112')]
from recovery_bridge import RecoveryBridge
from mujoco_validate import simulate
policy=ROOT/'artifacts/round109_eligible/policy.onnx';xml=ROOT/'rl_training/deep_robotics_model/S10/mjcf/S10.xml'
physics={'seed':36062,'payload_kg':3.,'noise':True,'com_offset':[0.,.02,0.]}
_,a=simulate(str(xml),'',[0.,.05,0.],duration=20.,actor=RecoveryBridge(policy),physics=physics)
samples=[]
_,b=simulate(str(xml),'',[0.,.05,0.],duration=20.,actor=RecoveryBridge(policy),physics=physics,
    state_callback=lambda obs,t,v:samples.append((obs.copy(),t,v.copy())))
assert np.array_equal(a,b)
assert len(samples)==1000 and all(np.isfinite(v).all() for _,_,v in samples)
print('LABEL_HOOK_PARITY',float(np.abs(a-b).max()),'label_samples',len(samples))
