"""S10 continuation: bounded residual training and paired obstacle courses.

Uses the upstream terrain generators and the unchanged 76-value SDK interface.
Ground-truth velocities/terrain are critic/reward/evaluation data only.
"""
import argparse
import json
import math
import hashlib
from pathlib import Path
import sys

extra = argparse.ArgumentParser(add_help=False)
extra.add_argument('--operation', choices=['train', 'eval', 'matrix', 'collect', 'fine_native_phase'], required=True)
extra.add_argument('--course', default='flat')
extra.add_argument('--difficulty', type=float, default=.15)
extra.add_argument('--policy_kind', choices=['original', 'v59', 'residual', 'native', 'phase_native'], default='v59')
extra.add_argument('--teacher', required=True)
extra.add_argument('--budget_file', required=True)
extra.add_argument('--resume', default='')
extra.add_argument('--course_axis', choices=['x', 'y', 'yaw'], default='y')
extra.add_argument('--speed', type=float, default=.05)
extra.add_argument('--max_difficulty', type=float, default=.35)
extra.add_argument('--approach', choices=['ascending','descending'], default='ascending')
extra.add_argument('--flat_fraction', type=float, default=0.)
extra.add_argument('--clock_recovery', choices=['strict','terrain','cautious','filtered'], default='strict')
extra.add_argument('--course_start',choices=['center','edge'],default='center')
extra.add_argument('--matrix_reference_repeat',action='store_true')
extra.add_argument('--matrix_candidate_only',action='store_true')
extra.add_argument('--matrix_reference',default='')
opts, remaining = extra.parse_known_args()
task_root = Path(__file__).resolve().parent.parent
for key in ['teacher', 'budget_file', 'resume']:
    value = getattr(opts, key)
    if value and not Path(value).is_absolute(): setattr(opts, key, str(task_root/value))
sys.argv = [sys.argv[0]] + remaining
import s10_experiment as base
for key in ['phase_parameters', 'output']:
    value = getattr(base.args, key)
    if value and not Path(value).is_absolute(): setattr(base.args, key, str(task_root/value))
import torch
import numpy as np
from isaaclab.managers import RewardTermCfg
from s10_residual_training import configure_residual, motion_state
from s10_heat_integral import PhysicsTorqueIntegral
from s10_phase_clock import PhaseClockTorch


def recovery_settings():
    settings={'trigger_tilt':.18,'settle_tilt':.06,'settle_gyro':.4,'settle_s':.3}
    if opts.clock_recovery=='terrain':settings.update(trigger_tilt=.3,settle_tilt=.22)
    if opts.clock_recovery=='cautious':settings.update(trigger_tilt=.12,settle_tilt=.06)
    if opts.clock_recovery=='filtered':settings.update(trigger_tilt=.3,settle_tilt=.22,tilt_filter_tau_s=.5,filtered_trigger_tilt=.1,filtered_settle_tilt=.06)
    return settings


def joint_excess(env):
    """Control-step integral of real clipped effort, independently per joint."""
    h = env._training_heat_integral
    count = (h.count - env._heat_previous_count).clamp(min=1)
    squared = ((h.sum_squared - env._heat_previous) / count).float()
    env._heat_previous.copy_(h.sum_squared)
    env._heat_previous_count.copy_(h.count)
    ratio = torch.sqrt(squared+1.e-8) / env._joint_budget
    # Bound outliers to prevent one impact dominating the value function.
    return torch.clamp(ratio - 1., min=0., max=4.).square().mean(-1)


def smooth_tracking(env):
    v = env.scene['robot'].data.root_lin_vel_b
    c = env.command_manager.get_command('base_velocity')
    # Smooth convex tracking cost: standing and large ripple are both costly.
    e = (v[:, :2] - c[:, :2]) / .05
    return torch.sqrt(1. + e.square()).sum(-1) - 2.


def mean_tracking(env):
    v, _ = motion_state(env)
    c = env.command_manager.get_command('base_velocity')[:, :2]
    return torch.exp(-(v-c).square().sum(-1) / .025**2)


def yaw_drift(env):
    return env.scene['robot'].data.root_ang_vel_b[:, 2].square() / .08**2


def reverse_motion(env):
    c = env.command_manager.get_command('base_velocity')[:, 1]
    return torch.clamp(-env.scene['robot'].data.root_lin_vel_b[:, 1] / .05,
                       min=0., max=5.) * (c > .01)


def training_clock_observation(env):
    """Use the same measured-state phase/recovery contract as deployment."""
    counter=getattr(env,'common_step_counter',0)
    if not hasattr(env,'_round_clock'):
        settings=recovery_settings()
        env._round_clock=PhaseClockTorch(env.num_envs,env.device,env.cfg.lateral_period,
             recovery=settings,activation_time=0.,preserve_heading_on_recovery=True)
        env._round_clock_counter=-1
    if counter!=env._round_clock_counter:
        robot=env.scene['robot'];q=robot.data.root_quat_w
        yaw=torch.atan2(2.*(q[:,0]*q[:,3]+q[:,1]*q[:,2]),1.-2.*(q[:,2].square()+q[:,3].square()))
        obs=torch.zeros(env.num_envs,57,device=env.device)
        obs[:,:3]=robot.data.root_ang_vel_b*.25
        obs[:,3:6]=robot.data.projected_gravity_b
        obs[:,6:9]=env.command_manager.get_command('base_velocity')
        reset=env.episode_length_buf==0
        env._round_clock.active[reset]=False
        env._round_clock.recovering[reset]=False
        env._round_clock.settled[reset]=0
        env._round_clock.elapsed[reset]=0.
        env._round_clock_state=env._round_clock.update(obs,yaw,0.)
        env._round_clock_counter=counter
    return env._round_clock_state


def training_reset_course(env,env_ids,pose_range=None,velocity_range=None,asset_cfg=None):
    """Sample up/down obstacle approaches at the actual local mesh height."""
    from isaaclab.utils.warp import raycast_mesh
    from isaaclab.utils.math import quat_from_euler_xyz
    if env_ids is None:env_ids=torch.arange(env.num_envs,device=env.device)
    robot=env.scene['robot'];n=len(env_ids)
    state=robot.data.default_root_state[env_ids].clone()
    state[:,:3]+=env.scene.env_origins[env_ids]
    gen=env.cfg.scene.terrain.terrain_generator
    columns=env.scene.terrain.terrain_types[env_ids].float()/gen.num_cols+.001
    proportions=[];names=[]
    for name,cfg in gen.sub_terrains.items():names.append(name);proportions.append(cfg.proportion)
    cdf=torch.tensor(proportions,device=env.device).cumsum(0)
    selected=(columns[:,None]>=cdf[None,:]).sum(-1)
    stairs=selected==names.index('pyramid_stairs')
    flat=selected==names.index('flat') if 'flat' in names else torch.zeros_like(stairs)
    edge=torch.where(stairs,1.5,1.)
    ascending=torch.rand(n,device=env.device)<.5
    state[:,0]+=torch.empty(n,device=env.device).uniform_(-.2,.2)
    offset=torch.where(ascending,-edge-.45,edge-.45)
    offset=torch.where(flat,torch.empty(n,device=env.device).uniform_(-.5,.5),offset)
    state[:,1]+=offset
    starts=state[:,:3].clone();starts[:,2]+=20.
    directions=torch.zeros_like(starts);directions[:,2]=-1.
    sensor=env.scene['height_scanner_base']
    mesh=sensor.meshes[env.cfg.scene.height_scanner_base.mesh_prim_paths[0]]
    hits=raycast_mesh(starts,directions,mesh)[0]
    if not torch.isfinite(hits).all():raise RuntimeError('Training spawn missed terrain')
    state[:,2]=hits[:,2]+.45
    angles=torch.empty(n,3,device=env.device).uniform_(-.025,.025)
    state[:,3:7]=quat_from_euler_xyz(angles[:,0],angles[:,1],angles[:,2]);state[:,7:]=0.
    robot.write_root_state_to_sim(state,env_ids=env_ids)


def make_cfg(training):
    a = base.args
    cfg = base.make_cfg(training)
    cfg = configure_residual(cfg, a, training=training)
    cfg.curriculum.gait_level = None
    cfg.curriculum.terrain_levels = None
    if opts.operation=='matrix':
        from round60_matrix import configure_matrix
        return configure_matrix(cfg)
    if a.terrain == 'rough':
        generator = cfg.scene.terrain.terrain_generator
        generator.num_rows = 5 if training else 1
        generator.num_cols = (20 if opts.flat_fraction else 10) if training else 2
        generator.curriculum = True
        generator.difficulty_range = (0., opts.max_difficulty) if training else (opts.difficulty, opts.difficulty)
        if opts.course != 'mixed':
            generator.sub_terrains = {opts.course: generator.sub_terrains[opts.course]}
            generator.sub_terrains[opts.course].proportion = 1.
        elif opts.flat_fraction:
            from isaaclab.terrains import MeshPlaneTerrainCfg
            for terrain in generator.sub_terrains.values():terrain.proportion*=1.-opts.flat_fraction
            generator.sub_terrains['flat']=MeshPlaneTerrainCfg(proportion=opts.flat_fraction)
        cfg.scene.terrain.max_init_terrain_level = 4 if training else 0
    if training:
        if opts.course_start=='edge':cfg.events.randomize_reset_base.func=training_reset_course
        cfg.observations.phase_state.state.func=training_clock_observation
        cfg.events.randomize_rigid_body_mass_base.params['mass_distribution_params']=(-.5,3.5)
        cfg.events.randomize_com_positions.params['com_range']={
            'x':(-.01,.01),'y':(-.025,.025),'z':(-.01,.01)}
        cfg.events.randomize_reset_base.params['pose_range'].update(
            x=(-.25, .25), y=(.65, 1.1), yaw=(-.05, .05))
        cfg.rewards.low_linear.weight = 0.
        cfg.rewards.low_yaw.weight = 0.
        cfg.rewards.smooth_tracking = RewardTermCfg(func=smooth_tracking, weight=-6.)
        cfg.rewards.mean_tracking = RewardTermCfg(func=mean_tracking, weight=18.)
        cfg.rewards.yaw_drift = RewardTermCfg(func=yaw_drift, weight=-1.)
        cfg.rewards.reverse_motion = RewardTermCfg(func=reverse_motion, weight=-3.)
        cfg.rewards.joint_excess = RewardTermCfg(func=joint_excess, weight=-.5)
        cfg.rewards.heat_excess.weight = -.5
        cfg.rewards.base_height_l2.weight = -30.
        cfg.rewards.flat_orientation_l2.weight = -30.
        cfg.rewards.action_rate_l2.weight = -.08
        cfg.rewards.action_smooth_l2.weight = -.04
        cfg.episode_length_s = 24.
        cfg.commands.base_velocity.resampling_time_range = (12., 24.)
    return cfg


def train(env):
    from rsl_rl.runners import OnPolicyRunner
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab.utils.io import dump_yaml
    sys.path.insert(0, str(Path(base.__file__).parent/'rl_training/scripts/reinforcement_learning/rsl_rl'))
    import cli_args
    from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_s10.agents.rsl_rl_ppo_cfg import DeeproboticsS10RoughPPORunnerCfg
    a = base.args
    cfg = DeeproboticsS10RoughPPORunnerCfg()
    cfg.seed = a.seed
    cfg.save_interval = 100
    cfg.obs_groups = {'actor': ['policy', 'phase_state', 'torque_state'],
                      'critic': ['critic', 'phase_state', 'torque_state']}
    cfg.actor.update(class_name='s10_round60_actor:SmoothResidualActor',
                     teacher=opts.teacher, hidden_dims=[128, 128, 64])
    cfg.actor['distribution_cfg']['init_std'] = .025
    cfg.critic['hidden_dims'] = [256, 128, 64]
    cfg.algorithm.learning_rate = 1.e-4
    cfg.algorithm.desired_kl = .003
    cfg.algorithm.entropy_coef = .0001
    env._training_heat_integral = PhysicsTorqueIntegral(env)
    env._training_heat_integral.enabled = True
    env._training_heat_previous = torch.zeros_like(env._training_heat_integral.sum_squared)
    env._training_heat_count = torch.zeros((), device=env.device, dtype=torch.long)
    env._heat_previous = torch.zeros_like(env._training_heat_integral.sum_squared)
    env._heat_previous_count = torch.zeros_like(env._training_heat_integral.count)
    data = json.loads(Path(opts.budget_file).read_text())
    budget = dict(zip(data['joint_names'], data['rms_nm']))
    env._joint_budget = torch.tensor([max(budget[name], .5 if 'wheel' in name else 1.)
                                     for name in env.scene['robot'].joint_names], device=env.device)
    config = cli_args.convert_rsl_rl_cfg_dict(cfg.to_dict())
    dump_yaml(str(Path(a.output)/'agent.yaml'), config)
    runner = OnPolicyRunner(RslRlVecEnvWrapper(env, clip_actions=100.), config,
                            log_dir=a.output, device=env.device)
    if opts.resume:
        runner.load(opts.resume)
    else:
        initial = runner.alg.save()
        initial['iter'] = 0
        torch.save(initial, str(Path(a.output)/'initial.pt'))
    runner.learn(a.iterations, init_at_random_ep_len=True)
    policy = runner.alg.actor.raw_policy().cpu().eval()
    sample = torch.zeros(1, 76); sample[:,5] = -1.
    torch.jit.trace(policy, sample).save(str(Path(a.output)/'policy_jit.pt'))


def evaluate(env):
    a = base.args
    from s10_policy import load_baseline
    robot = env.scene['robot']; device = env.device; n = env.num_envs
    if opts.policy_kind == 'original':
        actor = load_baseline(a.baseline, device)
    else:
        actor = torch.jit.load(opts.teacher, map_location=device).eval()
    term = env.command_manager.get_term('base_velocity')
    native_history=None
    if opts.policy_kind=='native':
        from factory_history_policy import history_for_model
        native_history=history_for_model(opts.teacher)
    heat = PhysicsTorqueIntegral(env)
    torch.manual_seed(a.seed+497); np.random.seed(a.seed+497)
    env.reset()
    # Deterministic start before the first obstacle, with all wheels on the platform.
    state = robot.data.default_root_state.clone()
    state[:, :3] += env.scene.env_origins
    idx = {'x':0, 'y':1, 'yaw':1}[opts.course_axis]
    edge = 1.5 if opts.course == 'pyramid_stairs' else 1.
    if a.terrain == 'rough':
        state[:, idx] += (-edge-.45) if opts.approach=='ascending' else (edge-.45)
    state[:, 3:7] = torch.tensor([1.,0.,0.,0.], device=device)
    state[:, 7:] = 0.
    robot.write_root_state_to_sim(state)
    robot.write_joint_state_to_sim(robot.data.default_joint_pos.clone(), torch.zeros_like(robot.data.joint_vel))
    env.scene.write_data_to_sim(); env.sim.forward(); env.scene.update(env.step_dt)
    if a.terrain=='rough':
        # Starts outside the raised central platform need the actual local ground.
        ground=env.scene['height_scanner_base'].data.ray_hits_w[:,:,2].median(-1).values
        if not torch.isfinite(ground).all(): raise RuntimeError('Invalid spawn terrain heights')
        state[:,2]=ground+.45
        robot.write_root_state_to_sim(state)
        env.scene.write_data_to_sim();env.sim.forward();env.scene.update(env.step_dt)
    initial_position = state[:, :3].clone()
    start_local=initial_position-env.scene.env_origins
    initial_conditions={
        'root_state':state.detach().cpu().numpy(),
        'joint_position':robot.data.joint_pos.detach().cpu().numpy(),
        'masses':robot.root_physx_view.get_masses().cpu().numpy(),
        'inertias':robot.root_physx_view.get_inertias().cpu().numpy(),
        'material_properties':robot.root_physx_view.get_material_properties().cpu().numpy(),
    }
    np.savez_compressed(Path(a.output)/'initial_conditions.npz',**initial_conditions)
    initial_hash={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in initial_conditions.items()}
    clock = PhaseClockTorch(n, device, float(json.loads(Path(a.phase_parameters).read_text())['parameters'][3]),
         recovery=recovery_settings(),
         preserve_heading_on_recovery=True,yaw_enabled=True,
         yaw_period=float(json.loads(Path(a.yaw_parameters).read_text())['parameters'][3]) if a.yaw_parameters else None)
    joint_ids = robot.find_joints(env.cfg.joint_names, preserve_order=True)[0]
    failed = torch.zeros(n, device=device, dtype=torch.bool)
    crossing = failed.clone(); approached = failed.clone()
    trace=[]; actions=[]; states=[]; alive=[]; clock_trace=[]
    cmd = torch.zeros(n,3,device=device)
    cmd[:, {'x':0,'y':1,'yaw':2}[opts.course_axis]] = opts.speed
    pushes = a.disturbance
    for step in range(round(a.duration/env.step_dt)):
        t = step*env.step_dt
        term.vel_command_b[:] = cmd if t>=3. else 0.
        term.is_standing_env[:] = False; term.is_heading_env[:] = False; term.time_left[:] = 1.e6
        obs = env.observation_manager.compute()['policy']
        q=robot.data.root_quat_w
        yaw=torch.atan2(2.*(q[:,0]*q[:,3]+q[:,1]*q[:,2]),1.-2.*(q[:,2].square()+q[:,3].square()))
        clock_state=clock.update(obs,yaw,t)
        full=torch.cat([obs,clock_state,robot.data.applied_torque[:,joint_ids]/50.],-1)
        native_obs=native_history.update(obs) if native_history is not None else obs
        with torch.inference_mode(): action=actor(native_obs if opts.policy_kind in ['original','native'] else full)
        if pushes:
            from s10_disturbance import apply_push
            apply_push(env, step, env.step_dt)
        heat.enabled=t>=6.
        _,_,terminated,truncated,_ = env.step(action)
        failed |= terminated | truncated
        local = robot.data.root_pos_w-env.scene.env_origins
        approached |= (local[:,idx]-start_local[:,idx] >= .17)&~failed
        # One obstacle band crossed with the rear axle beyond the platform edge.
        crossing |= (local[:,idx]-start_local[:,idx] >= .93)&~failed
        if t>=6.:
            trace.append(torch.cat([robot.data.root_lin_vel_b[:,:2],robot.data.root_ang_vel_b[:,2:3]],-1).clone())
            actions.append(action.clone()); alive.append((~failed).clone())
            clock_trace.append(torch.cat([clock_state,clock.recovering[:,None].float()],-1).clone())
            states.append(torch.cat([robot.data.root_pos_w-initial_position,robot.data.projected_gravity_b[:,:2],yaw[:,None]],-1).clone())
        if step and step%1000==0: print('PROGRESS', opts.policy_kind, opts.course, t, flush=True)
    v=torch.stack(trace); act=torch.stack(actions); st=torch.stack(states); valid=torch.stack(alive)
    rms=(heat.sum_squared/heat.count.clamp(min=1)).sqrt()
    out=Path(a.output)
    np.savez_compressed(out/'rollout.npz', velocity=v.cpu(), action=act.cpu(), state=st.cpu(),
        alive=valid.cpu(), joint_rms=rms.cpu(), joint_peak=heat.peak.cpu(),
        clock_state=torch.stack(clock_trace).cpu(),
        initial_position=initial_position.cpu(), terrain_origin=env.scene.env_origins.cpu())
    result={'args':vars(a),'course_options':vars(opts),'joint_names':robot.joint_names,
        'initial_condition_sha256':initial_hash,
        'recovery_fraction':float(torch.stack(clock_trace)[:,:,3].mean()),
        'velocity_mean':v.mean((0,1)).tolist(), 'velocity_temporal_std_mean':v.std(0).mean(0).tolist(),
        'per_robot_velocity_mean':v.mean(0).tolist(), 'reverse_y_fraction':float((v[:,:,1]<0).float().mean()),
        'terminated_fraction':float(failed.float().mean()), 'approached_fraction':float(approached.float().mean()),
        'crossed_first_band_fraction':float(crossing.float().mean()),
        'final_displacement_mean':st[-1,:,:3].mean(0).tolist(),
        'course_start_local':start_local.cpu().tolist(),
        'crossing_definition':'0.93 m advance from the documented start; first obstacle band, not full course',
        'tilt_rms':st[:,:,3:5].square().mean((0,1)).sqrt().tolist(),
        'joint_rms_nm':rms.square().mean(0).sqrt().tolist(),
        'joint_peak_nm':heat.peak.amax(0).tolist(),
        'torque_squared_sum_physics_mean':float(rms.square().sum(-1).mean()),
        'action_delta_squared_mean':float((act[1:]-act[:-1]).square().sum(-1).mean()),
        'failure_measurement_note':'Failure is sticky across auto resets; success never credited after failure.'}
    (out/'metrics.json').write_text(json.dumps(result,indent=2))
    print('RESULT', json.dumps({k:result[k] for k in ['velocity_mean','velocity_temporal_std_mean','terminated_fraction','approached_fraction','crossed_first_band_fraction','torque_squared_sum_physics_mean']}),flush=True)


if __name__ == '__main__':
    torch.set_num_threads(4); torch.manual_seed(base.args.seed)
    out=Path(base.args.output);out.mkdir(parents=True,exist_ok=True)
    cfg=make_cfg(opts.operation in ['train','fine_native_phase'])
    if opts.operation=='fine_native_phase':
        from factory_phase_rl import configure_phase_rl
        cfg=configure_phase_rl(cfg)
    from isaaclab.utils.io import dump_yaml
    dump_yaml(str(out/'env.yaml'),cfg)
    import shutil
    shutil.copy2(__file__,out/'training_entry_snapshot.py')
    shutil.copy2(Path(__file__).with_name('s10_round60_actor.py'),out/'actor_snapshot.py')
    (out/'round60_options.json').write_text(json.dumps(vars(opts),indent=2))
    env=base.gym.make('Rough-Deeprobotics-S10-v0',cfg=cfg).unwrapped
    try:
        if opts.operation=='train':train(env)
        elif opts.operation=='fine_native_phase':
            from factory_phase_rl import train_phase_rl
            train_phase_rl(env,base.args,opts)
        elif opts.operation=='matrix':
            from round60_matrix import evaluate_matrix
            evaluate_matrix(env,base.args,opts)
        elif opts.operation=='collect':
            from collect_factory_demonstrations import collect
            collect(env,base.args,opts)
        else:evaluate(env)
    except BaseException:
        import traceback
        traceback.print_exc()
        raise
    finally:
        # Kit may hang while tearing down an exception path in headless jobs.
        # All model/data writes above are closed before this process-only guard.
        import os,threading
        exit_code=1 if sys.exc_info()[0] is not None else 0
        watchdog=threading.Timer(20.,lambda:os._exit(exit_code));watchdog.daemon=True;watchdog.start()
        env.close();base.app.close();watchdog.cancel()
