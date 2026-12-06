"""Verify the analytic sagittal chain against the official compiled MJCF."""
import json
from pathlib import Path
import mujoco
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
m=mujoco.MjModel.from_xml_path(str(ROOT/'rl_training/deep_robotics_model/S10/mjcf/S10.xml'))
d=mujoco.MjData(m);rng=np.random.default_rng(264122);error=0.
for _ in range(100):
    for leg in ['fl','fr','hl','hr']:
        q=rng.uniform([-.45,-.6,-1.1],[.45,.6,1.1])
        ids=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,leg+'_'+j+'_joint') for j in ['hipx','hipy','knee']]
        d.qpos[m.jnt_qposadr[ids]]=q
        mujoco.mj_forward(m,d)
        wheel=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,leg+'_wheel')
        # Undo only hipx: resulting chain must match R_y(-hipy) * p(knee).
        v=d.xpos[wheel]-d.xanchor[ids[1]]
        cx,sx=np.cos(q[0]),np.sin(q[0])
        v=np.array([v[0],cx*v[1]-sx*v[2],sx*v[1]+cx*v[2]])
        p=np.array([.18*np.sin(q[2]),-.18*(1.+np.cos(q[2]))])
        c,s=np.cos(q[1]),np.sin(q[1])
        expected=np.array([c*p[0]-s*p[1],s*p[0]+c*p[1]])
        error=max(error,float(np.max(np.abs(v[[0,2]]-expected))))
assert error<1e-7,error
report={'configurations':400,'max_sagittal_FK_error_m':error,'source':'official S10 MJCF','runtime_inputs':'IMU gravity, learned target joint positions, proprioceptive history velocity estimate','temperature_model':False}
(ROOT/'round122/geometry_verification.json').write_text(json.dumps(report,indent=2))
print(report)
