"""Paired GPU screening using the exact measured-state recovery controller."""
import json
from pathlib import Path
import torch
from s10_phase_torch import PhaseLateralPolicy
from s10_policy import load_baseline
from s10_phase_clock import PhaseClockTorch
from s10_heat_integral import PhysicsTorqueIntegral

def screen(env,args):
    candidates=json.loads(Path(args.candidate_file).read_text())['candidates'];count=len(candidates)
    assert env.num_envs%count==0
    repeats=env.num_envs//count;device=env.device
    parameters=torch.tensor([x['parameters'] for x in candidates],device=device,dtype=torch.float32).repeat_interleave(repeats,0)
    original=load_baseline(args.baseline,device)
    expert=PhaseLateralPolicy(original,candidates[0]['parameters']).to(device).eval();expert.parameters_gait=parameters
    robot=env.scene['robot'];term=env.command_manager.get_term('base_velocity');heat=PhysicsTorqueIntegral(env)
    settings={'trigger_tilt':.18,'settle_tilt':.06,'settle_gyro':.4,'settle_s':.3}
    def rollout(baseline):
        heat.enabled=False;heat.sum_squared.zero_();heat.sum_power.zero_();heat.peak.zero_();heat.count.zero_()
        env.reset();clock=PhaseClockTorch(env.num_envs,device,parameters[:,3],recovery=settings,preserve_heading_on_recovery=args.preserve_heading_on_recovery)
        failed=torch.zeros(env.num_envs,device=device,dtype=torch.bool);samples=[];tilts=[];heights=[]
        for step in range(round(args.duration/env.step_dt)):
            time=step*env.step_dt
            term.vel_command_b[:]=0.;term.vel_command_b[:,1]=.05 if time>=3. else 0.
            term.is_standing_env[:]=False;term.is_heading_env[:]=False;term.time_left[:]=1000.
            obs=env.observation_manager.compute()['policy']
            q=robot.data.root_quat_w
            yaw=torch.atan2(2.*(q[:,0]*q[:,3]+q[:,1]*q[:,2]),1.-2.*(q[:,2].square()+q[:,3].square()))
            state=clock.update(obs,yaw,time)
            with torch.inference_mode():action=original(obs) if baseline else expert(torch.cat([obs,state],-1))
            if args.disturbance:
                from s10_disturbance import apply_push
                apply_push(env,step,env.step_dt)
            heat.enabled=time>=6.
            _,_,done,_,_=env.step(action);failed|=done
            if time>=6.:
                samples.append(torch.cat([robot.data.root_lin_vel_b[:,:2],robot.data.root_ang_vel_b[:,2:3]],-1).clone())
                tilts.append(robot.data.projected_gravity_b[:,:2].clone());heights.append(robot.data.root_pos_w[:,2].clone())
            if step and step%1000==0:print('PROGRESS','baseline' if baseline else 'candidate',time,flush=True)
        trajectory=torch.stack(samples);velocity=trajectory.mean(0);jitter=trajectory.std(0)
        torque=(heat.sum_squared/heat.count.clamp(min=1)).float();rms=torque.sqrt()
        result={'velocity':velocity,'jitter':jitter,'torque2':torque.sum(-1),'joint_rms':rms,'failed':failed,
            'reverse':(trajectory[:,:,1]<0).float().mean(0),'tilt_rms':torch.stack(tilts).square().mean(0).sqrt(),
            'height_std':torch.stack(heights).std(0)}
        return {key:value.detach().cpu().reshape(count,repeats,*value.shape[1:]) for key,value in result.items()}
    measured=rollout(False);reference=rollout(True);results=[]
    for i,candidate in enumerate(candidates):
        row=dict(candidate);row['isaac']={key:val[i].tolist() for key,val in measured.items()};row['baseline']={key:val[i].tolist() for key,val in reference.items()}
        v=measured['velocity'][i];std=measured['jitter'][i];ratio=measured['torque2'][i]/reference['torque2'][i]
        maximum=measured['joint_rms'][i].amax(-1)/reference['joint_rms'][i].amax(-1)
        cost=3.*((v[:,1]-.05)/.035).square()+(v[:,0]/.015).square()+(v[:,2]/.015).square()
        cost+=2.*(std[:,1]/.035).square()+.6*(std[:,0]/.035).square()+.6*(std[:,2]/.06).square()+6.*measured['reverse'][i]
        cost+=1000.*measured['failed'][i]+100.*(v[:,1]<.012)+100.*torch.clamp(ratio-.98,min=0).square()+60.*torch.clamp(maximum-.98,min=0).square()
        row['cost']=float(.5*cost.mean()+.5*cost.max());row['direction_success']=float((v[:,1]>.012).float().mean());row['heat_ratio']=ratio.tolist()
        results.append(row)
    results.sort(key=lambda x:x['cost']);output=Path(args.output)
    (output/'screen.json').write_text(json.dumps({'args':vars(args),'repeats':repeats,'results':results},indent=2))
    for r in results[:10]:print('RESULT',r['name'],'cost',r['cost'],'success',r['direction_success'],'v',torch.tensor(r['isaac']['velocity']).mean(0).tolist(),'std',torch.tensor(r['isaac']['jitter']).mean(0).tolist(),'heat_max',max(r['heat_ratio']),flush=True)
