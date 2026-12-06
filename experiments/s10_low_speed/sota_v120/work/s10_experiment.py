"""Reproducible S10 task-1 train/eval entry point; run with Isaac Lab Python."""
import argparse
import json
import os
from pathlib import Path
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument('--mode', choices=['eval','train','calibrate','axis_calibrate','phase_calibrate','phase_eval','residual_train','residual_eval','smooth_screen'], required=True)
parser.add_argument('--baseline', default=str(Path(__file__).resolve().parent/'sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx'))
parser.add_argument('--checkpoint')
parser.add_argument('--calibration')
parser.add_argument('--output', required=True)
parser.add_argument('--num_envs', type=int, default=256)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--iterations', type=int, default=1000)
parser.add_argument('--duration', type=float, default=16)
parser.add_argument('--terrain', choices=['flat', 'rough'], default='flat')
parser.add_argument('--composite', action='store_true')
parser.add_argument('--sweep', action='store_true', help='Diagnostic baseline command-gain sweep')
parser.add_argument('--fine_sweep', action='store_true')
parser.add_argument('--bootstrap_gains', type=float, nargs=3, default=None)
parser.add_argument('--tracking_std', type=float, default=.05)
parser.add_argument('--nominal_training', action='store_true')
parser.add_argument('--generations',type=int,default=5)
parser.add_argument('--stress',action='store_true',help='Held-out friction/mass/COM and actuator variability')
parser.add_argument('--repeats',type=int,default=1)
parser.add_argument('--output_adapter',action='store_true')
parser.add_argument('--critic_warmup',type=int,default=0)
parser.add_argument('--progress_threshold',type=float,default=.012)
parser.add_argument('--hip_adapter',action='store_true')
parser.add_argument('--phase_parameters')
parser.add_argument('--physics_dt',type=float,default=.005)
parser.add_argument('--audit',action='store_true')
parser.add_argument('--cartesian_residual',action='store_true')
parser.add_argument('--heat_weight',type=float,default=1.)
parser.add_argument('--heat_budget',type=float,default=200.)
parser.add_argument('--cross_engine',action='store_true')
parser.add_argument('--disturbance',action='store_true')
parser.add_argument('--repeat_disturbance_s',type=float)
parser.add_argument('--payload_kg',type=float,default=0.)
parser.add_argument('--sensor_noise',action='store_true')
parser.add_argument('--search_sigma',type=float,default=.12)
parser.add_argument('--axis',type=int,choices=[0,2],default=2)
parser.add_argument('--only_axis',choices=['all','x','y','yaw'],default='all')
parser.add_argument('--baseline_only',action='store_true')
parser.add_argument('--yaw_gait',action='store_true')
parser.add_argument('--yaw_stride_scale',type=float,default=1.)
parser.add_argument('--yaw_parameters')
parser.add_argument('--recovery')
parser.add_argument('--preserve_heading_on_recovery',action='store_true')
parser.add_argument('--integrate_heat',action='store_true')
parser.add_argument('--jit_policy')
parser.add_argument('--trajectory')
parser.add_argument('--smooth_training',action='store_true')
parser.add_argument('--candidate_file')
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
launcher = AppLauncher(args)
app = launcher.app

import gymnasium as gym
import numpy as np
import torch
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_s10.rough_env_cfg import DeeproboticsS10RoughEnvCfg
from s10_policy import load_baseline, checkpoint_actor, CompositePolicy, CalibratedPolicy


def make_cfg(training=False):
    cfg = DeeproboticsS10RoughEnvCfg()
    cfg.seed = args.seed
    cfg.scene.num_envs = args.num_envs
    cfg.scene.env_spacing = 3.0
    cfg.sim.device = args.device
    ratio=.02/args.physics_dt
    if abs(ratio-round(ratio))>1e-6:
        raise ValueError('physics_dt must divide the 0.02 s policy period')
    cfg.sim.dt=args.physics_dt
    cfg.decimation=round(ratio)
    cfg.sim.render_interval=cfg.decimation
    cfg.scene.contact_forces.update_period=args.physics_dt
    cfg.scene.height_scanner.update_period=.02
    cfg.scene.height_scanner_base.update_period=.02
    cfg.commands.base_velocity.debug_vis = False
    cfg.commands.base_velocity.heading_command = False
    cfg.commands.base_velocity.rel_heading_envs = 0.0
    # Match the deployed SDK nominal hip-x offsets, with the same PD/scales.
    cfg.scene.robot.init_state.joint_pos['[f,h]l_hipx.*'] = 0.05
    cfg.scene.robot.init_state.joint_pos['[f,h]r_hipx.*'] = -0.05
    cfg.scene.robot.init_state.pos = (0.0, 0.0, 0.45)
    # Local materials/lights avoid network dependencies in headless runs.
    cfg.scene.terrain.visual_material = None
    cfg.scene.sky_light.spawn.texture_file = None
    if args.sensor_noise:
        for name,amount in [('base_ang_vel',.02),('projected_gravity',.01),('joint_pos',.003),('joint_vel',.2)]:
            term=getattr(cfg.observations.policy,name)
            term.noise.n_min=-amount;term.noise.n_max=amount
    if args.terrain == 'flat':
        cfg.scene.terrain.terrain_type = 'plane'
        cfg.scene.terrain.terrain_generator = None
        cfg.curriculum.terrain_levels = None
    else:
        cfg.scene.terrain.terrain_generator.num_rows = 5
        cfg.scene.terrain.terrain_generator.num_cols = 10
        cfg.scene.terrain.max_init_terrain_level = 2
    if not training:
        cfg.episode_length_s = args.duration + 5
        cfg.observations.policy.enable_corruption = args.sensor_noise
        cfg.curriculum.gait_level = None
        cfg.curriculum.terrain_levels = None
        # Fixed and identical settings in every compared run. No pushes/reset velocity.
        keep = ['randomize_rigid_body_material','randomize_rigid_body_mass',
                'randomize_rigid_body_mass_base','randomize_rigid_body_inertia',
                'randomize_com_positions'] if args.stress else []
        # scene.reset() clears buffers, but does not restore root/joint poses.
        # Explicit reset events are essential when evaluating several generations.
        keep += ['randomize_reset_base','randomize_reset_joints']
        if args.payload_kg:
            keep += ['randomize_rigid_body_mass_base']
        cfg.events.randomize_reset_base.params['pose_range']={}
        cfg.events.randomize_reset_base.params['velocity_range']={}
        cfg.events.randomize_reset_joints.params.update(position_range=(1.,1.),velocity_range=(0.,0.))
        if args.stress:
            cfg.scene.terrain.physics_material.static_friction = 1.
            cfg.scene.terrain.physics_material.dynamic_friction = 1.
            cfg.events.randomize_rigid_body_material.params.update(static_friction_range=(.5,1.2),
                dynamic_friction_range=(.5,1.2),restitution_range=(0.,.1))
            cfg.events.randomize_rigid_body_mass.params['mass_distribution_params']=(.95,1.05)
            cfg.events.randomize_rigid_body_mass_base.params['mass_distribution_params']=(-.5,1.)
            cfg.events.randomize_rigid_body_inertia.params['inertia_distribution_params']=(.95,1.05)
            cfg.events.randomize_com_positions.params['com_range']={k:(-.01,.01) for k in ['x','y','z']}
        if args.payload_kg:
            cfg.events.randomize_rigid_body_mass_base.params['mass_distribution_params']=(
                args.payload_kg+(-.5 if args.stress else 0.),args.payload_kg+(1. if args.stress else 0.))
        for name in vars(cfg.events).copy():
            if name not in keep:
                setattr(cfg.events, name, None)
        for actuator in cfg.scene.robot.actuators.values():
            actuator.min_delay = 0
            actuator.max_delay = 0
            actuator.motor_strength = (1.0, 1.0)
            actuator.PD_random_range = (1.0, 1.0)
            actuator.t_n_vel_range = (0.35, 0.35)
            if hasattr(actuator, 'pos_bias_range'):
                actuator.pos_bias_range = (0.0, 0.0)
            if args.stress:
                actuator.motor_strength=(.95,1.05)
                actuator.PD_random_range=(.95,1.05)
                actuator.max_delay=1
                if hasattr(actuator,'pos_bias_range'):
                    actuator.pos_bias_range=(-.01,.01)
    return cfg


def evaluate(env, actor, output):
    commands = torch.tensor([[0,0,0], [.05,0,0], [0,.05,0], [0,0,.05],
                             [-.05,0,0], [0,-.05,0], [0,0,-.05],
                             [.5,0,0], [0,.3,0], [0,0,.4]], device=env.device)
    labels = ['stop', 'x+0.05', 'y+0.05', 'yaw+0.05', 'x-0.05', 'y-0.05',
              'yaw-0.05', 'x+0.5', 'y+0.3', 'yaw+0.4']
    if args.only_axis!='all':
        index={'x':1,'y':2,'yaw':3}[args.only_axis]
        commands=commands[index:index+1];labels=[labels[index]]
    gains = torch.ones((len(commands),1),device=env.device)
    if args.sweep:
        cases=[]
        labels=[]
        gain_values=[]
        for axis in range(3):
            for sign in [1,-1]:
                fine = {(0,1):[1.6,1.65,1.7,1.75,1.8,1.85,1.9,1.95],
                        (0,-1):[1.65,1.7,1.75,1.8,1.85,1.9,1.95,2.],
                        (1,1):[5.3,5.4,5.5,5.6,5.7,5.8,5.9,6.],
                        (1,-1):[6.3,6.5,6.7,6.9,7.1,7.3,7.5,7.7],
                        (2,1):[6.5,6.7,6.9,7.1,7.3,7.5,7.7,7.9],
                        (2,-1):[4.1,4.2,4.3,4.4,4.5,4.6,4.7,4.8]}
                for gain in fine[(axis,sign)] if args.fine_sweep else [1.,1.5,2.,3.,4.,5.,6.,8.]:
                    c=[0.,0.,0.]
                    c[axis]=.05*sign
                    cases.append(c)
                    labels.append(f'{axis}_{sign}_gain{gain}')
                    gain_values.append([gain])
        commands=torch.tensor(cases,device=env.device)
        gains=torch.tensor(gain_values,device=env.device)
    groups = torch.arange(env.num_envs, device=env.device) % len(commands)
    target = commands[groups]
    term = env.command_manager.get_term('base_velocity')
    dt = env.step_dt
    obs, _ = env.reset()
    robot = env.scene['robot']
    heat_integral=None
    if args.integrate_heat:
        from s10_heat_integral import PhysicsTorqueIntegral
        heat_integral=PhysicsTorqueIntegral(env)
    data = []
    torque_samples = []
    velocity_samples = []
    heading_samples = []
    previous_action = torch.zeros((env.num_envs,16), device=env.device)
    start_pos = None
    failures = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    audit=[]
    sdk_clock=None
    if args.mode=='phase_eval' and (args.yaw_gait or args.recovery):
        from s10_phase_clock import PhaseClockTorch
        parameters=json.loads(Path(args.phase_parameters).read_text())['parameters']
        yaw_period=json.loads(Path(args.yaw_parameters).read_text())['parameters'][3] if args.yaw_parameters else parameters[3]
        recovery=json.loads(Path(args.recovery).read_text())['settings'] if args.recovery else None
        sdk_clock=PhaseClockTorch(env.num_envs,env.device,parameters[3],dt,
            yaw_enabled=args.yaw_gait,recovery=recovery,yaw_period=yaw_period,preserve_heading_on_recovery=args.preserve_heading_on_recovery)
    if args.audit:
        joint_ids=robot.find_joints(env.cfg.joint_names,preserve_order=True)[0]
        foot_ids=robot.find_bodies(['fl_wheel','fr_wheel','hl_wheel','hr_wheel'],preserve_order=True)[0]
        sensor=env.scene['contact_forces']
        sensor_ids=sensor.find_bodies(['fl_wheel','fr_wheel','hl_wheel','hr_wheel'],preserve_order=True)[0]
    for step in range(round(args.duration / dt)):
        if step and step%500==0:
            print('EVAL_PROGRESS',step*dt,'seconds','failed_fraction',float(failures.float().mean()),flush=True)
        # Set actual command before BOTH observation and manager update.
        term.vel_command_b[:] = 0 if step < round(3/dt) else target
        term.is_standing_env[:] = False
        term.is_heading_env[:] = False
        term.time_left[:] = 1000.0
        obs = env.observation_manager.compute()
        with torch.inference_mode():
            policy_obs=obs['policy'].clone()
            policy_obs[:,6:9] *= gains[groups]
            if args.mode in ['residual_eval','phase_eval']:
                state=obs['phase_state']
                if sdk_clock is not None:
                    q=robot.data.root_quat_w
                    yaw=torch.atan2(2.*(q[:,0]*q[:,3]+q[:,1]*q[:,2]),1.-2.*(q[:,2].square()+q[:,3].square()))
                    state=sdk_clock.update(policy_obs,yaw,step*dt)
                policy_obs=torch.cat([policy_obs,state,obs['torque_state']],dim=-1)
            action = actor(policy_obs)
        if args.disturbance:
            from s10_disturbance import apply_push
            if args.repeat_disturbance_s is not None and args.repeat_disturbance_s<30.:
                raise ValueError('Repeated disturbance period must be at least 30 seconds')
            push_step=step if args.repeat_disturbance_s is None else step%round(args.repeat_disturbance_s/dt)
            apply_push(env,push_step,dt)
        if heat_integral is not None:heat_integral.enabled=step>=round(5/dt)
        _, _, terminated, truncated, _ = env.step(action)
        failures |= terminated
        if args.audit:
            from isaaclab.utils.math import quat_apply_inverse
            row=2
            delta=robot.data.body_pos_w[row,foot_ids]-robot.data.root_pos_w[row]
            quat=robot.data.root_quat_w[row].expand(4,-1)
            foot_local=quat_apply_inverse(quat,delta)
            entry=torch.cat([policy_obs[row],action[row],robot.data.joint_pos[row,joint_ids],
                robot.data.joint_vel[row,joint_ids],robot.data.applied_torque[row,joint_ids],
                robot.data.root_state_w[row],foot_local.flatten(),
                robot.data.body_pos_w[row,foot_ids].flatten(),sensor.data.net_forces_w[row,sensor_ids].flatten()])
            audit.append(entry.cpu().numpy())
        if step == round(5 / dt):
            start_pos = robot.data.root_pos_w.clone()
        if step >= round(5/dt):
            velocity = torch.cat([robot.data.root_lin_vel_b[:,:2], robot.data.root_ang_vel_b[:,2:3]], dim=1)
            torque = robot.data.applied_torque
            joint_vel = robot.data.joint_vel
            metrics = torch.cat([velocity,
                (torque.square().sum(-1,keepdim=True)),
                (torque * joint_vel).abs().sum(-1,keepdim=True),
                (action-previous_action).square().mean(-1,keepdim=True),
                robot.data.projected_gravity_b[:,:2].square().sum(-1,keepdim=True),
                robot.data.root_pos_w[:,2:3]], dim=1)
            data.append(metrics.cpu().numpy())
            torque_samples.append(torque.cpu().numpy())
            velocity_samples.append(joint_vel.cpu().numpy())
            if sdk_clock is not None:
                q=robot.data.root_quat_w
                measured_yaw=torch.atan2(2.*(q[:,0]*q[:,3]+q[:,1]*q[:,2]),1.-2.*(q[:,2].square()+q[:,3].square()))
                difference=measured_yaw.double()-sdk_clock.reference
                heading_samples.append(torch.atan2(torch.sin(difference),torch.cos(difference)).cpu().numpy())
        previous_action = action
    array = np.stack(data)
    torque_array = np.stack(torque_samples)
    velocity_array = np.stack(velocity_samples)
    results = {}
    g = groups.cpu().numpy()
    if heat_integral is not None:
        physics_count=heat_integral.count.cpu().numpy()
        expected_count=round((args.duration-5)/args.physics_dt)
        assert np.all(physics_count==expected_count),(physics_count,expected_count)
        physics_squared=heat_integral.sum_squared.cpu().numpy()/physics_count
        physics_power=heat_integral.sum_power.cpu().numpy()/physics_count
        physics_peak=heat_integral.peak.cpu().numpy()
        np.savez_compressed(Path(output)/'heat_integrals.npz',mean_squared=physics_squared,
            mean_power=physics_power,peak=physics_peak,counts=physics_count,groups=g)
    for i, label in enumerate(labels):
        a = array[:,g==i,:]
        average = a.mean(axis=0)
        velocity = average[:,:3]
        cmd = commands[i].cpu().numpy()
        axis = int(np.argmax(np.abs(cmd)))
        results[label] = {
            'n': int((g==i).sum()), 'command': cmd.tolist(),
            'diagnostic_command_gain': float(gains[i]),
            'velocity_mean': velocity.mean(axis=0).tolist(),
            'velocity_std_between_robots': velocity.std(axis=0).tolist(),
            'velocity_mae': np.abs(a[:,:,:3] - cmd).mean(axis=(0,1)).tolist(),
            'direction_success_fraction': float((velocity[:,axis]*np.sign(cmd[axis]) > .01).mean()) if np.any(cmd) else None,
            'torque_squared_sum_mean': float(average[:,3].mean()),
            'joint_torque_rms_nm': np.sqrt(np.mean(torque_array[:,g==i,:]**2,axis=(0,1))).tolist(),
            'joint_torque_abs_peak_nm': np.max(np.abs(torque_array[:,g==i,:]),axis=(0,1)).tolist(),
            'joint_velocity_abs_peak_rad_s': np.max(np.abs(velocity_array[:,g==i,:]),axis=(0,1)).tolist(),
            'mechanical_power_abs_mean_w': float(average[:,4].mean()),
            'action_delta_squared_mean': float(average[:,5].mean()),
            'tilt_squared_mean': float(average[:,6].mean()),
            'base_height_mean_m': float(average[:,7].mean()),
            'terminated_fraction': float(failures[groups==i].float().mean()),
        }
        if heat_integral is not None:
            results[label].update(torque_squared_sum_physics_mean=float(physics_squared[g==i].sum(-1).mean()),
                joint_torque_physics_rms_nm=np.sqrt(physics_squared[g==i].mean(0)).tolist(),
                joint_torque_physics_peak_nm=physics_peak[g==i].max(0).tolist(),
                mechanical_power_abs_physics_mean_w=float(physics_power[g==i].sum(-1).mean()),
                physics_sample_count_per_joint=int(physics_count[0]))
        if heading_samples:
            heading=np.stack(heading_samples)[:,g==i]
            results[label].update(heading_error_rms_rad=float(np.sqrt(np.mean(heading**2))),
                heading_error_final_abs_mean_rad=float(np.mean(np.abs(heading[-1]))))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if args.audit:
        np.savez_compressed(output/'audit.npz',samples=np.stack(audit),policy_input_size=policy_obs.shape[-1],dt=dt)
    np.savez_compressed(output/'rollout.npz', metrics=array,torques=torque_array,joint_velocities=velocity_array,groups=g,
                        commands=commands.cpu().numpy(),joint_names=np.array(robot.joint_names),
                        **({'heading_error_rad':np.stack(heading_samples)} if heading_samples else {}))
    (output/'metrics.json').write_text(json.dumps({'args':vars(args), 'dt':dt, 'measurement_start_s':5,
        'joint_names':robot.joint_names,'metrics':results}, indent=2))
    print('EVAL_RESULT', json.dumps(results), flush=True)


def main():
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    cfg = make_cfg(args.mode in ['train','residual_train'])
    if args.mode in ['residual_train','residual_eval','phase_eval']:
        from s10_residual_training import configure_residual,train_residual
        cfg=configure_residual(cfg,args,training=args.mode=='residual_train')
    if args.mode == 'train':
        from s10_training import configure_training, train
        cfg = configure_training(cfg)
        cfg.rewards.low_linear.params['std'] = args.tracking_std
        cfg.rewards.low_yaw.params['std'] = args.tracking_std
        if args.calibration:
            cfg.commands.base_velocity.positive_only=True
            cfg.commands.base_velocity.speed_range=(.04,.06)
            cfg.commands.base_velocity.exact_probability=.8
            cfg.commands.base_velocity.mixed_fraction=0.
            cfg.observations.policy.base_ang_vel.noise.n_min=-.02
            cfg.observations.policy.base_ang_vel.noise.n_max=.02
            cfg.observations.policy.projected_gravity.noise.n_min=-.01
            cfg.observations.policy.projected_gravity.noise.n_max=.01
            cfg.rewards.low_linear.weight=15.
            cfg.rewards.low_yaw.weight=15.
            cfg.rewards.joint_torques_l2.weight=-.003
        if args.nominal_training:
            # Curriculum stage: learn small stepping motions before adding dynamics variation.
            for name in vars(cfg.events).copy():
                if name not in ['randomize_reset_base','randomize_reset_joints']:
                    setattr(cfg.events,name,None)
            for actuator in cfg.scene.robot.actuators.values():
                actuator.motor_strength=(1.,1.)
                actuator.PD_random_range=(1.,1.)
                actuator.min_delay=0
                actuator.max_delay=0
                actuator.t_n_vel_range=(.35,.35)
                if hasattr(actuator,'pos_bias_range'):
                    actuator.pos_bias_range=(0.,0.)
    env = gym.make('Rough-Deeprobotics-S10-v0', cfg=cfg).unwrapped
    Path(args.output).mkdir(parents=True, exist_ok=True)
    dump_yaml(str(Path(args.output)/'env.yaml'), cfg)
    if args.mode == 'residual_train':
        train_residual(env,args)
    elif args.mode == 'residual_eval':
        from s10_residual_export import load_residual_policy
        actor=load_residual_policy(args.checkpoint,args.phase_parameters,args.baseline,env.device)
        evaluate(env,actor,args.output)
    elif args.mode == 'phase_eval':
        from export_phase_policy import ExtendedPhase
        from s10_phase_torch import PhaseLateralPolicy
        parameters=json.loads(Path(args.phase_parameters).read_text())['parameters']
        baseline=load_baseline(args.baseline,env.device)
        original_baseline=baseline
        if args.calibration:
            calibration=json.loads(Path(args.calibration).read_text())
            baseline=CalibratedPolicy(baseline,calibration['best_commands'],calibration.get('action_parameters')).to(env.device)
        yaw_parameters=json.loads(Path(args.yaw_parameters).read_text())['parameters'] if args.yaw_parameters else None
        trajectory=json.loads(Path(args.trajectory).read_text())['trajectory'] if args.trajectory else {}
        actor=ExtendedPhase(PhaseLateralPolicy(baseline,parameters,yaw_enabled=args.yaw_gait,
            yaw_stride_scale=args.yaw_stride_scale,yaw_parameters=yaw_parameters,**trajectory)).to(env.device).eval()
        if args.jit_policy:
            exported=torch.jit.load(args.jit_policy,map_location=env.device).eval()
            test=torch.zeros((128,76),device=env.device)
            test[:,5]=-1.;test[:,58]=1.
            test[:,57]=torch.arange(128,device=env.device)%11/11.
            test[:,6:9]=torch.tensor([[0.,0.,0.],[.05,0.,0.],[0.,.05,0.],[0.,0.,.05]],device=env.device).repeat(32,1)
            with torch.inference_mode():
                batch_error=float((exported(test)-actor(test)).abs().max())
            assert batch_error<1e-4,batch_error
            (Path(args.output)/'jit_batch_verification.json').write_text(json.dumps({'samples':128,'max_abs_error':batch_error}))
            actor=exported
        if args.baseline_only:
            actor=lambda obs:original_baseline(obs[:,:57])
        evaluate(env,actor,args.output)
    elif args.mode == 'calibrate':
        from s10_calibration import calibrate
        calibrate(env,args)
    elif args.mode == 'smooth_screen':
        from s10_smooth_screen import screen
        screen(env,args)
    elif args.mode == 'phase_calibrate':
        from s10_phase_calibration import calibrate_phase
        calibrate_phase(env,args)
    elif args.mode == 'axis_calibrate':
        from s10_axis_calibration import calibrate_axis
        calibrate_axis(env,args)
    elif args.mode == 'eval':
        actor = load_baseline(args.baseline, env.device)
        if args.checkpoint:
            low = checkpoint_actor(args.checkpoint, env.device)
            actor = CompositePolicy(actor, low) if args.composite else low
        if args.calibration:
            assert not args.checkpoint
            calibration=json.loads(Path(args.calibration).read_text())
            actor=CalibratedPolicy(actor,calibration['best_commands'],calibration.get('action_parameters')).to(env.device).eval()
        evaluate(env, actor, args.output)
    else:
        train(env, args)
    env.close()


if __name__ == '__main__':
    main()
    app.close()
