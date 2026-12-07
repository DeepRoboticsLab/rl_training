"""Simulation-trained, three-axis input adapter, optimized with CEM.

The public actor is frozen. Optimize actual body motion, not the commanded value.
Every candidate starts with the same settled physical state and uses actual
joint dynamics/contact simulation. Raw candidate measurements are retained.
"""
import json
from pathlib import Path
import numpy as np
import torch
from s10_policy import load_baseline


def calibrate(env,args):
    assert env.num_envs % (3*args.repeats) == 0
    device=env.device
    repeats=args.repeats
    count=env.num_envs//(3*repeats)
    actor=load_baseline(args.baseline,device)
    target=torch.eye(3,device=device)*.05
    mean=torch.tensor([[.0875,0.,0.],[0.,.2825,0.],[-.025,0.,.384]],device=device)
    std=torch.tensor([[.012,.02,.02],[.045,.018,.04],[.035,.055,.025]],device=device)
    if args.calibration:
        mean=torch.tensor(json.loads(Path(args.calibration).read_text())['best_commands'],device=device)
        std=torch.tensor([[.002,.015,.008],[.006,.008,.01],[.035,.06,.06]],device=device)
    if args.output_adapter:
        initial_actions=[[1.,0.]]*3
        if args.calibration:
            initial_actions=json.loads(Path(args.calibration).read_text()).get('action_parameters',initial_actions)
        mean=torch.cat([mean,torch.tensor(initial_actions,device=device)[:,:2]],-1)
        std=torch.cat([std,torch.tensor([[.2,.4]]*3,device=device)],-1)
    if args.hip_adapter:
        assert args.output_adapter
        mean=torch.cat([mean,torch.full((3,1),.5,device=device)],-1)
        std=torch.cat([std,torch.full((3,1),.5,device=device)],-1)
    dims=mean.shape[-1]
    minimum=torch.tensor([[.0005,.002,.002]+([.03,.05] if args.output_adapter else [])+([.1] if args.hip_adapter else [])]*3,device=device)
    groups=torch.arange(3,device=device).repeat_interleave(count*repeats)
    term=env.command_manager.get_term('base_velocity')
    robot=env.scene['robot']
    wheel_ids=robot.find_bodies(['fl_wheel','fr_wheel','hl_wheel','hr_wheel'],preserve_order=True)[0] if args.hip_adapter else None
    output=Path(args.output)
    best_cost=torch.full((3,),float('inf'),device=device)
    best_cmd=mean.clone()
    history=[]
    for generation in range(args.generations):
        candidates=mean[:,None,:]+torch.randn((3,count,dims),device=device)*std[:,None,:]
        candidates[:,0,:]=mean
        candidates[:,1,:]=best_cmd
        candidates=torch.maximum(torch.minimum(candidates,torch.tensor([.2,.5,.6]+([1.5,1.] if args.output_adapter else [])+([3.] if args.hip_adapter else []),device=device)),
                                  torch.tensor([-.2,-.5,-.6]+([.2,-1.5] if args.output_adapter else [])+([0.] if args.hip_adapter else []),device=device))
        commands=candidates.reshape(-1,dims).repeat_interleave(repeats,dim=0)
        env.reset()
        velocities=[]
        torques=[]
        heights=[]
        tilts=[]
        clearances=[]
        failures=torch.zeros(env.num_envs,dtype=torch.bool,device=device)
        for step in range(round(args.duration/env.step_dt)):
            settling=step<round(3/env.step_dt)
            term.vel_command_b[:]=0 if settling else target[groups]
            term.is_standing_env[:]=False
            term.is_heading_env[:]=False
            term.time_left[:]=1000
            obs=env.observation_manager.compute()['policy'].clone()
            obs[:,6:9]=0 if settling else commands[:,:3]
            with torch.inference_mode():
                action=actor(obs)
                if args.output_adapter and not settling:
                    neutral_obs=obs.clone()
                    neutral_obs[:,6:9]=0
                    neutral=actor(neutral_obs)
                    mask=torch.tensor([1.]*12+[0.]*4,device=device)
                    pattern=torch.tensor([0.,-.5,1.]*2+[0.,.5,-1.]*2+[0.]*4,device=device)
                    action=action+(commands[:,3:4]-1.)*(action-neutral)*mask+commands[:,4:5]*pattern
                    if args.hip_adapter:
                        hip=torch.tensor([1.,0.,0.,-1.,0.,0.,1.,0.,0.,-1.,0.,0.]+[0.]*4,device=device)
                        action=action+commands[:,5:6]*hip
            _,_,done,_,_=env.step(action)
            failures|=done
            if step>=round(6/env.step_dt):
                velocities.append(torch.cat([robot.data.root_lin_vel_b[:,:2],robot.data.root_ang_vel_b[:,2:3]],-1))
                torques.append(robot.data.applied_torque.square().sum(-1))
                heights.append(robot.data.root_pos_w[:,2])
                tilts.append(robot.data.projected_gravity_b[:,:2].square().sum(-1))
                if args.hip_adapter:
                    from isaaclab.utils.math import quat_apply_inverse
                    delta=robot.data.body_pos_w[:,wheel_ids]-robot.data.root_pos_w[:,None,:]
                    quat=robot.data.root_quat_w[:,None,:].expand(-1,4,-1).reshape(-1,4)
                    local=quat_apply_inverse(quat,delta.reshape(-1,3)).reshape(-1,4,3)
                    signed=local[:,:,1]*torch.tensor([1.,-1.,1.,-1.],device=device)
                    clearances.append(signed.amin(-1))
        velocity=torch.stack(velocities).mean(0).reshape(3,count,repeats,3)
        torque=torch.stack(torques).mean(0).reshape(3,count,repeats)
        height=torch.stack(heights).mean(0).reshape(3,count,repeats)
        tilt=torch.stack(tilts).mean(0).reshape(3,count,repeats)
        error=((velocity-target[:,None,None,:])/.05).square().sum(-1)
        heat_limit=torch.tensor([260.9,235.5,249.3] if args.output_adapter else [626.,594.,604.],device=device)[:,None,None]
        cost=error+2.*torch.clamp(torque/heat_limit-1.,min=0.).square()
        cost+=20.*torch.clamp(.39-height,min=0.).square()/.1**2
        cost+=tilt*10.+failures.reshape(3,count,repeats)*100.
        if args.hip_adapter:
            clearance=torch.stack(clearances).amin(0).reshape(3,count,repeats)
            cost+=20.*torch.clamp(.04-clearance,min=0.).square()/.04**2
        if repeats>1:
            progress=torch.stack([velocity[i,:,:,i] for i in range(3)])
            cost+=(5. if args.output_adapter else 2.)*(progress<args.progress_threshold).float()
        cost=cost.mean(-1)
        # Store all raw candidate observations, including failures and bad candidates.
        history.append({'generation':generation,'commands':candidates.tolist(),
                        'velocity':velocity.tolist(),'torque2':torque.tolist(),
                        'height':height.tolist(),'tilt':tilt.tolist(),'cost':cost.tolist()})
        values,indices=cost.min(-1)
        for axis in range(3):
            if values[axis]<best_cost[axis]:
                best_cost[axis]=values[axis]
                best_cmd[axis]=candidates[axis,indices[axis]]
        elite_idx=cost.argsort(-1)[:,:max(4,count//8)]
        elite=torch.gather(candidates,1,elite_idx[:,:,None].expand(-1,-1,dims))
        mean=elite.mean(1)
        std=torch.maximum(elite.std(1),minimum)
        report={'generation':generation,'best_cost':best_cost.tolist(),'best_commands':best_cmd[:,:3].tolist(),
                'mean':mean.tolist(),'std':std.tolist()}
        if args.output_adapter:
            report['action_parameters']=best_cmd[:,3:].tolist()
        (output/'calibration.json').write_text(json.dumps(report,indent=2))
        (output/'candidate_history.json').write_text(json.dumps(history))
        print('CALIBRATION',json.dumps(report),flush=True)
