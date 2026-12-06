"""Paired, cross-engine six-parameter calibration of one low-speed branch."""
import json
from pathlib import Path
import subprocess
import sys
import torch
from s10_policy import load_baseline
from s10_disturbance import apply_push


def calibrate_axis(env,args):
    device=env.device;n=args.repeats;count=env.num_envs//n
    assert env.num_envs%n==0
    data=json.loads(Path(args.calibration).read_text())
    row=data['action_parameters'][args.axis]
    initial=data['best_commands'][args.axis]+row+[0.]*(3-len(row))
    bounds=torch.tensor([[-.12,.08],[-.07,.07],[.18,.5],[.25,1.3],[-.6,.5],[0.,2.]],device=device)
    if args.axis==0:bounds[:3]=torch.tensor([[.045,.16],[-.05,.05],[-.08,.08]],device=device)
    mean=torch.tensor(initial,device=device)
    span=bounds[:,1]-bounds[:,0]
    covariance=torch.diag((span*args.search_sigma).square())
    base=load_baseline(args.baseline,device)
    robot=env.scene['robot'];term=env.command_manager.get_term('base_velocity')
    target=torch.zeros((env.num_envs,3),device=device);target[:,args.axis]=.05
    mask=torch.tensor([1.]*12+[0.]*4,device=device)
    posture=torch.tensor([0.,-.5,1.]*2+[0.,.5,-1.]*2+[0.]*4,device=device)
    hip=torch.tensor([1.,0.,0.,-1.,0.,0.,1.,0.,0.,-1.,0.,0.]+[0.]*4,device=device)
    output=Path(args.output);history=[];best_cost=float('inf');best=mean.clone();best_outcomes=None

    def rollout(parameters=None):
        env.reset();velocities=[];torques=[];joints=[];failed=torch.zeros(env.num_envs,dtype=torch.bool,device=device)
        for step in range(round(args.duration/env.step_dt)):
            settling=step<round(3/env.step_dt)
            term.vel_command_b[:]=0. if settling else target
            term.is_standing_env[:]=False;term.is_heading_env[:]=False;term.time_left[:]=1000.
            obs=env.observation_manager.compute()['policy']
            with torch.inference_mode():
                if parameters is None or settling:action=base(obs)
                else:
                    x=obs.clone();x[:,6:9]=parameters[:,:3]
                    moving=base(x);x[:,6:9]=0.;neutral=base(x)
                    action=moving+(parameters[:,3:4]-1.)*(moving-neutral)*mask
                    action+=parameters[:,4:5]*posture+parameters[:,5:6]*hip
            if args.disturbance:apply_push(env,step,env.step_dt)
            _,_,done,_,_=env.step(action);failed|=done
            if step>=round(6/env.step_dt):
                velocities.append(torch.cat([robot.data.root_lin_vel_b[:,:2],robot.data.root_ang_vel_b[:,2:3]],-1))
                torques.append(robot.data.applied_torque.square().sum(-1))
                joints.append(robot.data.applied_torque.square())
        trajectory=torch.stack(velocities)
        return trajectory.mean(0),trajectory.std(0),torch.stack(torques).mean(0),torch.stack(joints).mean(0).sqrt().amax(-1),failed

    _,_,reference_heat,reference_peak,reference_fall=rollout()
    (output/'baseline.json').write_text(json.dumps({'heat':reference_heat.tolist(),'max_rms':reference_peak.tolist(),
        'failed':reference_fall.tolist()},indent=2))
    for generation in range(args.generations):
        samples=torch.distributions.MultivariateNormal(mean,covariance_matrix=covariance).sample((count,))
        samples=torch.maximum(bounds[:,0],torch.minimum(bounds[:,1],samples));samples[0]=mean;samples[1]=best
        velocity,jitter,heat,peak,failed=rollout(samples.repeat_interleave(n,0))
        ratio=heat/reference_heat;peak_ratio=peak/reference_peak
        cost=((velocity-target)/.035).square().sum(-1)+.15*(jitter/.05).square().sum(-1)
        cost+=100.*torch.clamp(ratio-.97,min=0.).square()+30.*torch.clamp(peak_ratio-.97,min=0.).square()
        cost+=1000.*failed+25.*(velocity[:,args.axis]<.015)
        cost=cost.reshape(count,n);robust=.5*cost.mean(-1)+.5*cost.amax(-1)
        cpu=None
        if args.cross_engine:
            input_path=output/'cpu_input.json'
            input_path.write_text(json.dumps({'axis':args.axis,'parameters':samples.tolist()}))
            subprocess.run([sys.executable,str(Path(__file__).with_name('axis_batch_cpu.py')),str(input_path),str(output/'cpu_result.json')],check=True)
            cpu=json.loads((output/'cpu_result.json').read_text())
            robust+=torch.tensor([r['cost'] for r in cpu],device=device)
        index=robust.argmin()
        if robust[index]<best_cost:
            best_cost=float(robust[index]);best=samples[index].clone()
            best_outcomes={'velocity':velocity.reshape(count,n,3)[index].tolist(),
                           'heat_ratio':ratio.reshape(count,n)[index].tolist(),
                           'max_joint_ratio':peak_ratio.reshape(count,n)[index].tolist(),
                           'failed':failed.reshape(count,n)[index].tolist(),
                           'mujoco':cpu[int(index)] if cpu is not None else None}
        history.append({'generation':generation,'parameters':samples.tolist(),'cost':robust.tolist(),
                        'velocity':velocity.reshape(count,n,3).tolist(),'heat_ratio':ratio.reshape(count,n).tolist(),
                        'failed':failed.reshape(count,n).tolist(),'mujoco':cpu})
        elite=samples[robust.argsort()[:max(6,count//6)]]
        mean=.3*mean+.7*elite.mean(0);centered=elite-elite.mean(0)
        covariance=.6*covariance+.4*(centered.T@centered)/(len(elite)-1)+torch.diag((span*.01).square())
        report={'generation':generation,'axis':args.axis,'parameters':best.tolist(),'cost':best_cost,
                'outcomes':best_outcomes,'args':vars(args)}
        (output/'best.json').write_text(json.dumps(report,indent=2));(output/'history.json').write_text(json.dumps(history))
        print('AXIS_CROSS',json.dumps(report),flush=True)
