"""Check encoder-derived wheel-center height spread against official MJCF."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import mujoco
ROOT=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(ROOT))
DEFAULT=np.array([.05,-.35,.65,-.05,-.35,.65,.05,.35,-.65,-.05,.35,-.65])


def feet(q):
    q=q.reshape(*q.shape[:-1],4,3);h,t,k=np.moveaxis(q,-1,0)
    side=np.array([1.,-1.,1.,-1.]);fore=np.array([1.,1.,-1.,-1.])
    x=.18*np.sin(t)+.18*np.sin(t+k)
    z=-.18*np.cos(t)-.18*np.cos(t+k);lateral=side*(.0779+.045891)
    return np.stack([fore*.2277+x,side*.0574+np.cos(h)*lateral+np.sin(h)*z,
        -np.sin(h)*lateral+np.cos(h)*z],-1)


def verify():
    model=mujoco.MjModel.from_xml_path(str(ROOT/'rl_training/deep_robotics_model/S10/mjcf/S10.xml'))
    data=mujoco.MjData(model);legs=['fl','fr','hl','hr']
    joints=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,leg+'_'+joint+'_joint') for leg in legs for joint in ['hipx','hipy','knee']]
    bodies=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,leg+'_wheel') for leg in legs]
    rng=np.random.default_rng(21004);error=0.
    for _ in range(64):
        q=DEFAULT+rng.uniform(-.4,.4,12);data.qpos[:3]=0.;data.qpos[3:7]=[1.,0.,0.,0.]
        data.qpos[model.jnt_qposadr[joints]]=q;mujoco.mj_forward(model,data)
        error=max(error,float(np.abs(data.xpos[bodies]-feet(q)).max()))
    assert error<1.e-7,error
    return error


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory');a=p.parse_args()
    folder=Path(a.directory);error=verify();print('FK_MAX_ERROR_M',error,flush=True)
    probes=np.load(folder/'candidate_startup_probes.npz');x=probes['observation_and_action'];time=probes['time']
    q=x[:,:,9:21]+DEFAULT;f=feet(q);heights=-np.sum(f*x[:,:,None,3:6],axis=-1)
    spread=heights.max(-1)-heights.min(-1);tilt=np.linalg.norm(x[:,:,3:5],axis=-1)
    cases=json.loads((folder/'matrix.json').read_text())['candidate']['cases'];rows=[]
    effort=np.linalg.norm((x[:,:,60:72]*50.).reshape(*x.shape[:2],4,3),axis=-1)
    for i,c in enumerate(cases):
        if (c['terrain']=='pyramid_stairs' and c['difficulty']==1.) or c['failed']:
            row={'case':i,**{k:c[k] for k in ['terrain','difficulty','command','payload_kg','friction','failed']},
                'spread_before_command':float(spread[(time>=2.)&(time<3.),i].mean()),
                'tilt_before_command':float(tilt[(time>=2.)&(time<3.),i].mean()),
                'leg_effort_before_command':effort[(time>=2.)&(time<3.),i].mean(0).tolist(),
                'spread_first_gait':float(spread[(time>=3.)&(time<5.),i].max()),
                'tilt_first_gait':float(tilt[(time>=3.)&(time<5.),i].max()),
                'blend_peak':float(x[:,:,58][:,i].max())}
            rows.append(row);print(json.dumps(row),flush=True)
    np.savez_compressed(folder/'startup_geometry.npz',time=time,spread=spread,tilt=tilt)
    (folder/'startup_geometry_summary.json').write_text(json.dumps({'fk_max_error_m':error,'cases':rows},indent=2))
