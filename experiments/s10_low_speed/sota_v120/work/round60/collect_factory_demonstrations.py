"""Measured-state demonstrations for direct factory-network fine-tuning.

Teacher phase/heading are used only to query labels. Student observations are
exactly the original 57 values. Privileged velocities are retained for audit.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from s10_phase_clock import PhaseClockTorch
from s10_disturbance import apply_push


def collect(env,a,opts):
    root=Path(a.phase_parameters).parents[2];out=Path(a.output)
    actor=torch.jit.load(opts.teacher,map_location=env.device).eval()
    robot=env.scene['robot'];device=env.device;n=env.num_envs
    # Half the robots carry 3 additional kg, independent of commanded axis.
    ids=torch.arange(n,device='cpu');base_id=robot.find_bodies('base_link')[0][0]
    masses=robot.root_physx_view.get_masses().clone()
    loaded=(torch.arange(n)//5)%2==1
    masses[:,base_id]+=loaded.to(masses.device)*3.
    robot.root_physx_view.set_masses(masses,ids)
    com=robot.root_physx_view.get_coms().clone()
    com[:,base_id,1]+=torch.where(torch.arange(n)%2==0,.02,-.02).to(com.device)
    robot.root_physx_view.set_coms(com,ids)
    term=env.command_manager.get_term('base_velocity')
    env.reset()
    period=json.loads(Path(a.phase_parameters).read_text())['parameters'][3]
    yaw_period=json.loads(Path(a.yaw_parameters).read_text())['parameters'][3] if a.yaw_parameters else period
    clock=PhaseClockTorch(n,device,period,yaw_enabled=True,yaw_period=yaw_period,
        recovery={'trigger_tilt':.18,'settle_tilt':.06,'settle_gyro':.4,'settle_s':.3},
        preserve_heading_on_recovery=True)
    joints=robot.find_joints(env.cfg.joint_names,preserve_order=True)[0]
    failed=torch.zeros(n,dtype=torch.bool,device=device)
    buffers={'observation':[],'clock_state':[],'action':[],'velocity':[],'bootstrap':[],'robot_id':[],'active':[]}
    files=[];count=0;chunk=0
    def flush():
        nonlocal chunk
        if not buffers['observation']:return
        path=out/f'demonstrations_{chunk:03d}.npz'
        arrays={k:np.concatenate(v,axis=0) for k,v in buffers.items()}
        np.savez_compressed(path,**arrays)
        files.append({'path':path.name,'samples':len(arrays['observation']),
            'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
        for v in buffers.values():v.clear()
        chunk+=1
    command_axis=torch.tensor([0,2,1,1,1],device=device)[torch.arange(n,device=device)%5]
    for step in range(round(a.duration/env.step_dt)):
        time=step*env.step_dt
        # Repeated starts/stops provide the bootstrap trajectory, not just cycles.
        local=time%24.
        command=torch.zeros(n,3,device=device)
        if local>=3.:
            command[torch.arange(n,device=device),command_axis]=.05
        term.vel_command_b[:]=command
        term.is_standing_env[:]=False;term.is_heading_env[:]=False;term.time_left[:]=1.e6
        obs=env.observation_manager.compute()['policy']
        q=robot.data.root_quat_w
        yaw=torch.atan2(2.*(q[:,0]*q[:,3]+q[:,1]*q[:,2]),1.-2.*(q[:,2].square()+q[:,3].square()))
        state=clock.update(obs,yaw,time)
        full=torch.cat([obs,state,robot.data.applied_torque[:,joints]/50.],-1)
        with torch.inference_mode():action=actor(full)
        if a.disturbance:apply_push(env,step%round(30./env.step_dt),env.step_dt)
        valid=(command.abs().amax(-1)>.01)&~failed
        buffers['observation'].append(obs.cpu().numpy().copy())
        buffers['clock_state'].append(state.cpu().numpy().copy())
        buffers['action'].append(action.cpu().numpy().copy())
        buffers['velocity'].append(torch.cat([robot.data.root_lin_vel_b[:,:2],robot.data.root_ang_vel_b[:,2:3]],-1).cpu().numpy().copy())
        buffers['bootstrap'].append(np.full(n,local<9.,dtype=np.bool_))
        buffers['robot_id'].append(np.arange(n))
        buffers['active'].append(valid.cpu().numpy())
        count+=n
        _,_,terminated,truncated,_=env.step(action)
        failed|=terminated|truncated
        if step and step%1000==0:
            flush();print('COLLECT_PROGRESS',time,'samples',count,'failed',int(failed.sum()),flush=True)
    flush()
    manifest={'args':vars(a),'base_observation_dimension':57,'stored_clock_state_dimension':3,'teacher_input_dimension':76,
        'teacher_sha256':hashlib.sha256(Path(opts.teacher).read_bytes()).hexdigest(),
        'sample_count':count,'failed_robots':int(failed.sum()),'robots':n,
        'frame_order':'frame-major all robots, including inactive frames; active mask selects supervised labels',
        'physics':'same S10 SDK PD/scales; randomized mass/friction/COM and IMU/joint noise; half +3kg; repeated real pushes',
        'files':files,'privileged_audit_only':['true linear velocity','terrain heights'],
        'clock_state_source':'Existing SDK phase, blend and relative heading contract; not ground truth velocity/terrain'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2));print('COLLECT_DONE',count,flush=True)
