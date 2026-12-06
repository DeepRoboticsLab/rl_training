"""Parallel Isaac physics optimization of bounded phase-gait parameters."""
import json
from pathlib import Path
import torch
import subprocess
import sys
from s10_phase_torch import PhaseLateralPolicy
from s10_policy import load_baseline


def calibrate_phase(env,args):
    from optimize_phase_gait import BOUNDS
    assert env.num_envs%args.repeats==0
    count=env.num_envs//args.repeats
    n=args.repeats
    device=env.device
    initial=json.loads(Path(args.phase_parameters).read_text())['parameters']
    bounds=torch.tensor(BOUNDS,device=device,dtype=torch.float32)
    if len(initial)>17:
        extra=torch.tensor([[.05,.5],[.3,.7],[.5,1.],[.0,.10],[.015,.07],[0.,2.],[-.15,.15],[0.,4.],[0.,2.],[.05,.5]],device=device)
        bounds=torch.cat([bounds,extra[:len(initial)-17]])
    mean=torch.tensor(initial,device=device,dtype=torch.float32)
    span=bounds[:,1]-bounds[:,0]
    covariance=torch.diag((span*args.search_sigma).square())
    minimum=(span*.015).square()
    expert=PhaseLateralPolicy(load_baseline(args.baseline),initial).to(device)
    term=env.command_manager.get_term('base_velocity')
    robot=env.scene['robot']
    best_cost=float('inf');best=mean.clone();history=[]
    output=Path(args.output)
    for generation in range(args.generations):
        samples=torch.distributions.MultivariateNormal(mean,covariance_matrix=covariance).sample((count,))
        samples=torch.maximum(bounds[:,0],torch.minimum(bounds[:,1],samples))
        samples[0]=mean;samples[1]=best
        parameters=samples.repeat_interleave(n,0)
        expert.parameters_gait=parameters
        env.reset()
        failed=torch.zeros(env.num_envs,dtype=torch.bool,device=device)
        velocities=[];torques=[];rms=[];heights=[];tilts=[];headings=[]
        heading_reference=torch.zeros(env.num_envs,device=device)
        for step in range(round(args.duration/env.step_dt)):
            elapsed=max(0.,step*env.step_dt-3.)
            term.vel_command_b[:]=0.
            if step>=round(3/env.step_dt):term.vel_command_b[:,1]=.05
            term.is_standing_env[:]=False;term.is_heading_env[:]=False;term.time_left[:]=1000.
            obs=env.observation_manager.compute()['policy']
            q=robot.data.root_quat_w
            yaw=torch.atan2(2.*(q[:,0]*q[:,3]+q[:,1]*q[:,2]),1.-2.*(q[:,2].square()+q[:,3].square()))
            if step<=round(3/env.step_dt):heading_reference=yaw.clone()
            heading=torch.atan2(torch.sin(yaw-heading_reference),torch.cos(yaw-heading_reference))
            phase=torch.remainder(elapsed/parameters[:,3],1.)
            blend=min(1.,elapsed/2.);blend=blend*blend*(3.-2.*blend)
            state=torch.stack([phase,torch.full_like(phase,blend),heading.clamp(-.5,.5)],-1)
            with torch.inference_mode():action=expert(torch.cat([obs,state],-1))
            if args.disturbance:
                from s10_disturbance import apply_push
                apply_push(env,step,env.step_dt)
            _,_,done,_,_=env.step(action);failed|=done
            if step>=round(6/env.step_dt):
                velocities.append(torch.cat([robot.data.root_lin_vel_b[:,:2],robot.data.root_ang_vel_b[:,2:3]],-1))
                torques.append(robot.data.applied_torque.square().sum(-1))
                rms.append(robot.data.applied_torque.square())
                heights.append(robot.data.root_pos_w[:,2])
                tilts.append(robot.data.projected_gravity_b[:,:2].square().sum(-1))
                headings.append(heading.square())
        trajectory=torch.stack(velocities)
        velocity=trajectory.mean(0)
        jitter=trajectory.std(0)
        torque=torch.stack(torques).mean(0)
        joint_rms=torch.stack(rms).mean(0).sqrt().amax(-1)
        height=torch.stack(heights).mean(0)
        tilt=torch.stack(tilts).mean(0)
        heading=torch.stack(headings).mean(0).sqrt()
        cost=((velocity-torch.tensor([0.,.05,0.],device=device))/torch.tensor([.04,.05,.025],device=device)).square().sum(-1)
        cost+=.15*(jitter[:,:2]/torch.tensor([.06,.10],device=device)).square().sum(-1)+.3*(jitter[:,2]/.06).square()
        cost+=8.*torch.clamp(torque/160.-1.,min=0.).square()
        cost+=4.*torch.clamp(joint_rms/5.5-1.,min=0.).square()
        cost+=1000.*failed+25.*(velocity[:,1]<.012)+10.*tilt+(heading/.1).square()
        cost+=100.*torch.clamp(.38-height,min=0.).square()/.1**2
        cost=cost.reshape(count,n)
        robust=.5*cost.mean(-1)+.5*cost.amax(-1)
        cpu_results=None
        if args.cross_engine:
            input_path=output/'cpu_input.json'
            input_path.write_text(json.dumps({'parameters':samples.tolist(),'seeds':[-1,2026,5037],
                                              'duration':40.,'disturbance':args.disturbance}))
            subprocess.run([sys.executable,str(Path(__file__).with_name('phase_batch_cpu.py')),
                            str(input_path),str(output/'cpu_result.json')],check=True)
            cpu_results=json.loads((output/'cpu_result.json').read_text())
            robust+=torch.tensor([r['cost'] for r in cpu_results],device=device)
        index=robust.argmin()
        if robust[index]<best_cost:
            best_cost=float(robust[index]);best=samples[index].clone()
            best_metrics={'velocity':velocity.reshape(count,n,3)[index].tolist(),
                          'torque2':torque.reshape(count,n)[index].tolist(),
                          'joint_rms_max':joint_rms.reshape(count,n)[index].tolist(),
                          'failed':failed.reshape(count,n)[index].tolist()}
            best_mujoco=cpu_results[int(index)] if cpu_results is not None else None
        history.append({'generation':generation,'parameters':samples.tolist(),'cost':robust.tolist(),
                        'velocity':velocity.reshape(count,n,3).tolist(),'torque2':torque.reshape(count,n).tolist(),
                        'failed':failed.reshape(count,n).tolist()})
        if cpu_results is not None:
            history[-1]['mujoco']=cpu_results
        elite=samples[robust.argsort()[:max(6,count//6)]]
        mean=.3*mean+.7*elite.mean(0)
        centered=elite-elite.mean(0)
        covariance=.7*covariance+.3*(centered.T@centered)/(len(elite)-1)+torch.diag(minimum)
        report={'generation':generation,'parameters':best.tolist(),'cost':best_cost,'metrics':best_metrics,
                'mujoco':best_mujoco,'args':vars(args)}
        (output/'best.json').write_text(json.dumps(report,indent=2))
        (output/'history.json').write_text(json.dumps(history))
        print('ISAAC_PHASE',json.dumps(report),flush=True)
