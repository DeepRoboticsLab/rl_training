"""Independent ONNX/PD sim-to-sim check using the official S10 MJCF.

No ROS or physical robot connection is used. Control order, action scales,
57-D observations, 80/2 leg PD and 0/.8 wheel PD match S10PolicyRunner.
"""
import argparse
import json
import os
import subprocess
from pathlib import Path
if os.name!='nt':os.environ.setdefault('MUJOCO_GL','egl')
import numpy as np
import onnxruntime as ort
import mujoco
from scipy.spatial.transform import Rotation


def simulate(xml, policy, command, duration=20.,video_path=None,actor=None,physics=None,timestep=.002,command_schedule=None,diagnostics_path=None,state_callback=None,audit_path=None):
    model=mujoco.MjModel.from_xml_path(xml)
    model.opt.timestep=timestep
    decimation=round(.02/timestep)
    if abs(decimation*timestep-.02)>1e-8:
        raise ValueError('Physics timestep must divide the 0.02 s policy period')
    data=mujoco.MjData(model)
    leg_names=[f'{leg}_{joint}_joint' for leg in ['fl','fr','hl','hr'] for joint in ['hipx','hipy','knee']]
    names=leg_names+[f'{leg}_wheel_joint' for leg in ['fl','fr','hl','hr']]
    joint_ids=np.array([mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,name) for name in names])
    qpos=model.jnt_qposadr[joint_ids]
    qvel=model.jnt_dofadr[joint_ids]
    actuator_ids=np.array([mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_ACTUATOR,name) for name in names])
    assert (joint_ids>=0).all() and (actuator_ids>=0).all()
    default=np.array([.05,-.35,.65,-.05,-.35,.65,.05,.35,-.65,-.05,.35,-.65,0,0,0,0])
    scale=np.array([.125,.25,.25]*4+[5.]*4)
    kp=np.array([80.]*12+[0.]*4)
    kd=np.array([2.]*12+[.8]*4)
    limit=np.array([50.]*12+[14.]*4)
    velocity_limit=np.array([25.76]*12+[65.50]*4)
    position_bias=np.zeros(16)
    strength=np.ones(16)
    base=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'base_link')
    noise_rng=np.random.default_rng(8101 if physics is None else physics.get('seed',8101)+192)
    if physics is not None:
        random=np.random.default_rng(physics.get('seed',2026))
        active=(model.geom_contype!=0)|(model.geom_conaffinity!=0)
        model.geom_friction[active,0]=random.uniform(.5,1.2,size=int(active.sum()))
        mass_scale=random.uniform(.95,1.05,size=model.nbody)
        model.body_mass*=mass_scale
        model.body_inertia*=mass_scale[:,None]
        model.body_mass[base]+=random.uniform(-.5,1.)
        model.body_mass[base]+=physics.get('payload_kg',0.)
        model.body_ipos[base]+=np.asarray(physics.get('com_offset',[0.,0.,0.]))
        model.body_ipos[1:]+=random.uniform(-.01,.01,size=(model.nbody-1,3))
        kp*=random.uniform(.95,1.05,size=16)
        kd*=random.uniform(.95,1.05,size=16)
        strength=random.uniform(.95,1.05,size=16)
        position_bias=random.uniform(-.01,.01,size=16)
    data.qpos[:3]=[0.,0.,.45]
    data.qpos[3:7]=[1.,0.,0.,0.]
    data.qpos[qpos]=default
    mujoco.mj_forward(model,data)
    options=ort.SessionOptions()
    options.intra_op_num_threads=2
    session=ort.InferenceSession(policy,sess_options=options,providers=['CPUExecutionProvider']) if actor is None else None
    previous=np.zeros(16)
    measured_torque=np.zeros(16)
    target_pos=default.copy()
    target_vel=np.zeros(16)
    trace=[]
    torques=[]
    falls=False
    first_fall_time=None
    heading_reference=None
    desired_heading=0.
    previous_command=np.zeros(3)
    heading_targets=[]
    physics_torque_squared=np.zeros(16)
    physics_power=np.zeros(16)
    physics_peak=np.zeros(16)
    physics_samples=0
    diagnostics=[]
    audit_rows=[]
    if diagnostics_path is not None:
        wheel_bodies=np.array([mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,f'{leg}_wheel') for leg in ['fl','fr','hl','hr']])
        if (wheel_bodies<0).any():
            wheel_bodies=model.jnt_bodyid[joint_ids[12:]]
    renderer=None
    video=None
    if video_path:
        renderer=mujoco.Renderer(model,height=480,width=640)
        camera=mujoco.MjvCamera()
        camera.distance=1.6
        camera.azimuth=135.
        camera.elevation=-25.
        video=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
            '-s','640x480','-r','25','-i','-','-an','-c:v','libx264','-threads','2','-crf','23',
            '-pix_fmt','yuv420p',str(video_path)],stdin=subprocess.PIPE)
    initial_hash=__import__('hashlib').sha256(b''.join(np.ascontiguousarray(a).tobytes() for a in [model.body_mass,model.body_inertia,model.body_ipos,model.geom_friction,data.qpos,data.qvel,kp,kd,strength,position_bias])).hexdigest()
    for step in range(round(duration/model.opt.timestep)):
        t=step*model.opt.timestep
        rotation=Rotation.from_quat(data.qpos[[4,5,6,3]]).as_matrix()
        if step%decimation==0:
            if command_schedule is None:
                cmd=np.zeros(3) if t<4. else np.array(command)
            elif callable(command_schedule):
                cmd=np.asarray(command_schedule(t),dtype=np.float64)
            else:
                cmd=np.zeros(3)
                for start,value in command_schedule:
                    if t>=start:cmd=np.array(value)
            desired_heading+=previous_command[2]*.02
            previous_command=cmd.copy()
            if t>=4. and heading_reference is None:
                heading_reference=Rotation.from_quat(data.qpos[[4,5,6,3]]).as_euler('xyz')[2]
            position=data.qpos[qpos]-default
            position[12:]=0
            omega=data.sensordata[-3:]
            obs=np.concatenate([omega*.25,rotation.T@np.array([0.,0.,-1.]),cmd,
                                position,data.qvel[qvel]*.05,previous]).astype(np.float32)
            if physics and physics.get('noise',False):
                obs[:3]+=noise_rng.uniform(-.005,.005,3)
                obs[3:6]+=noise_rng.uniform(-.01,.01,3)
                obs[9:21]+=noise_rng.uniform(-.003,.003,12)
                obs[25:41]+=noise_rng.uniform(-.01,.01,16)
            if actor is not None and hasattr(actor,'set_orientation'):
                actor.set_orientation(rotation)
            if actor is not None and hasattr(actor,'set_torques'):
                sensed=measured_torque.copy()
                if physics and physics.get('noise',False):sensed+=noise_rng.uniform(-.1,.1,16)
                actor.set_torques(sensed)
            if state_callback is not None:
                state_callback(obs,t,(rotation.T@data.qvel[:3])[:2].copy())
            action=session.run(['actions'],{'obs':obs[None]})[0][0] if actor is None else actor(obs,t)
            if diagnostics_path is not None:
                loads=np.zeros(4)
                for ci in range(data.ncon):
                    contact=data.contact[ci]
                    bodies=model.geom_bodyid[[contact.geom1,contact.geom2]]
                    force=np.zeros(6);mujoco.mj_contactForce(model,data,ci,force)
                    for wi,body in enumerate(wheel_bodies):
                        if body in bodies:loads[wi]+=force[0]
                feet=(data.xpos[wheel_bodies]-data.qpos[:3])@rotation
                com=(data.subtree_com[base]-data.qpos[:3])@rotation
                clock=getattr(actor,'clock',actor)
                clock_input=getattr(clock,'last_input',np.zeros(60))
                if getattr(clock,'velocity_history',False):clock_input=clock_input[-76:]
                clock_state=clock_input[57:60] if len(clock_input)>=60 else np.zeros(3)
                diagnostics.append(np.r_[t,clock_state,com,loads,feet.flatten(),obs[:6],data.qpos[qpos],action,
                    obs,getattr(actor,'torques',measured_torque)])
            previous=action.copy()
            action=action*min(1.,max(0.,(t-1.)/3.)) if t<4. else action
            target_pos=default+action*scale
            target_vel[12:]=action[12:]*5.
            if audit_path is not None:
                clock=getattr(actor,'last_input',np.zeros(57))
                clock=clock[-77:-1] if len(clock)==590 else clock[-76:] if len(clock)>76 else clock
                phase=clock[57:60] if len(clock)>=60 else np.zeros(3)
                audit_rows.append(np.r_[t,cmd,target_pos[:12],target_vel[12:],phase,float(getattr(actor,'active',False)),float(getattr(actor,'recovering',False))])
        torque=kp*(target_pos-data.qpos[qpos]-position_bias)+kd*(target_vel-data.qvel[qvel])
        saturation=limit/.65
        maximum=np.clip(saturation*(1.-data.qvel[qvel]/velocity_limit),0.,limit)
        minimum=np.clip(saturation*(-1.-data.qvel[qvel]/velocity_limit),-limit,0.)
        torque=np.clip(torque,minimum,maximum)*strength
        measured_torque=torque.copy()
        data.ctrl[actuator_ids]=torque
        if t>=6.:
            physics_torque_squared+=torque**2
            physics_power+=np.abs(torque*data.qvel[qvel])
            physics_peak=np.maximum(physics_peak,np.abs(torque))
            physics_samples+=1
        data.xfrc_applied[base]=0.
        if physics:
            for push in physics.get('pushes',[]):
                if push[0]<=t<push[0]+push[1]:
                    data.xfrc_applied[base,:2]+=push[2:4]
                    data.xfrc_applied[base,5]+=push[4]
        mujoco.mj_step(model,data)
        if renderer and step%(2*decimation)==0 and t>=3.:
            camera.lookat[:]=data.qpos[:3]
            renderer.update_scene(data,camera=camera)
            frame=renderer.render()
            video.stdin.write(frame.tobytes())
            if abs(t-10.)<.001:
                from PIL import Image
                Image.fromarray(frame).save(Path(video_path).with_suffix('.png'))
        bad=rotation[2,2]<.7 or data.qpos[2]<.18
        if bad and first_fall_time is None:first_fall_time=float(t)
        falls |= bad
        if step%decimation==0:
            linear=rotation.T@data.qvel[:3]
            gyro=data.sensordata[-3:]
            trace.append(np.r_[t,linear[:2],gyro[2],data.qpos[:3],torque@torque,
                               np.sum(np.abs(torque*data.qvel[qvel])),
                               Rotation.from_quat(data.qpos[[4,5,6,3]]).as_euler('xyz')[2],
                               cmd])
            heading_targets.append(desired_heading)
            torques.append(torque.copy())
    trace=np.array(trace)
    if diagnostics_path is not None:
        np.savez_compressed(diagnostics_path,samples=np.array(diagnostics),
            layout='time,phase/blend/heading3,com_body3,normal_forces4,feet_body4x3,gyro_scaled/gravity6,joint_positions16,actions16,SDK57,measured_joint_torque16')
    if renderer:
        renderer.close()
        video.stdin.close()
        assert video.wait()==0,'Video encoder failed'
    if audit_path is not None:
        np.savez_compressed(audit_path,controls=np.asarray(audit_rows),body=trace,control_layout='time,SI_command3,leg_target12,wheel_velocity_target4,phase_blend_heading3,active,recovering',body_layout='time,body_vx_vy_yaw3,world_position3,torque2,power,yaw,SI_command3')
    heading=np.unwrap(trace[:,9])
    heading_error=heading-heading_reference-(np.array(command)[2]*(trace[:,0]-4.) if command_schedule is None else np.array(heading_targets))
    return {'initial_physical_sha256':initial_hash,'command':list(command),'velocity_mean':trace[:,1:4].mean(0).tolist(),
            'velocity_mae':np.abs(trace[:,1:4]-command).mean(0).tolist(),
            'torque_squared_sum_mean':float(trace[:,7].mean()),
            'mechanical_power_abs_mean_w':float(trace[:,8].mean()),
            'joint_torque_rms_nm':np.sqrt(np.mean(np.array(torques)**2,axis=0)).tolist(),
            'torque_squared_sum_physics_mean':float(physics_torque_squared.sum()/physics_samples),
            'joint_torque_physics_rms_nm':np.sqrt(physics_torque_squared/physics_samples).tolist(),
            'joint_torque_physics_peak_nm':physics_peak.tolist(),
            'mechanical_power_abs_physics_mean_w':float(physics_power.sum()/physics_samples),
            'physics_sample_count_per_joint':physics_samples,
            'physics_sampling_period_s':timestep,
            'heading_error_rms_rad':float(np.sqrt(np.mean(heading_error**2))),
            'heading_error_final_rad':float(heading_error[-1]),
            'fall_detected':bool(falls),'first_fall_time_s':first_fall_time,
            'base_height_mean_m':float(trace[:,6].mean())},trace


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--xml',required=True)
    parser.add_argument('--policy',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--record',action='store_true')
    args=parser.parse_args()
    output=Path(args.output)
    output.mkdir(parents=True,exist_ok=True)
    cases={'stop':[0.,0.,0.],'x+0.05':[.05,0.,0.],'y+0.05':[0.,.05,0.],
           'yaw+0.05':[0.,0.,.05],'x+0.5':[.5,0.,0.],'y+0.3':[0.,.3,0.],'yaw+0.4':[0.,0.,.4]}
    results={}
    for name,command in cases.items():
        video=output/(name.replace('+','_')+'.mp4') if args.record and name in ['x+0.05','y+0.05','yaw+0.05'] else None
        result,trace=simulate(args.xml,args.policy,command,video_path=video)
        results[name]=result
        np.save(output/(name.replace('+','_')+'.npy'),trace)
        print(name,json.dumps(result),flush=True)
    (output/'metrics.json').write_text(json.dumps({'engine':'mujoco','version':mujoco.__version__,
        'args':vars(args),'metrics':results},indent=2))


if __name__=='__main__':
    main()
