"""Residual task configuration and phase/heading observations."""
import json
from pathlib import Path
import torch
from isaaclab.envs.mdp import UniformVelocityCommand,UniformVelocityCommandCfg,is_terminated
from isaaclab.managers import ObservationGroupCfg,ObservationTermCfg,RewardTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg
from s10_training import configure_training,track_low_linear,track_low_yaw


class LateralCommand(UniformVelocityCommand):
    def _resample_command(self,env_ids):
        super()._resample_command(env_ids)
        n=len(env_ids)
        self.vel_command_b[env_ids]=0.
        speed=torch.empty(n,device=self.device).uniform_(.035,.065)
        exact=torch.rand(n,device=self.device)<.8
        speed[exact]=.05
        speed[torch.rand(n,device=self.device)<.1]=0.
        self.vel_command_b[env_ids,1]=speed
        self.is_standing_env[env_ids]=False
        self.is_heading_env[env_ids]=False


@configclass
class LateralCommandCfg(UniformVelocityCommandCfg):
    class_type:type=LateralCommand


def phase_observation(env):
    counter=getattr(env,'common_step_counter',0)
    robot=env.scene['robot']
    q=robot.data.root_quat_w
    yaw=torch.atan2(2.*(q[:,0]*q[:,3]+q[:,1]*q[:,2]),1.-2.*(q[:,2].square()+q[:,3].square()))
    if not hasattr(env,'_lateral_clock'):
        env._lateral_clock=torch.zeros(env.num_envs,device=env.device)
        env._lateral_active=torch.zeros(env.num_envs,dtype=torch.bool,device=env.device)
        env._lateral_yaw_reference=yaw.clone()
        env._lateral_counter=-1
    if counter!=env._lateral_counter:
        command=env.command_manager.get_command('base_velocity')
        active=(command[:,1]>.005)&(command[:,0].abs()<.01)&(command[:,2].abs()<.01)
        episode=getattr(env,'episode_length_buf',torch.zeros_like(env._lateral_clock))
        reset=(active & ~env._lateral_active)|(episode==0)|~active
        env._lateral_clock=torch.where(reset,0.,env._lateral_clock+env.step_dt)
        env._lateral_yaw_reference=torch.where(reset,yaw,env._lateral_yaw_reference)
        env._lateral_active=active
        env._lateral_counter=counter
        if getattr(env.cfg,'lateral_training_pushes',False):
            from s10_disturbance import apply_push
            apply_push(env,counter%round(36./env.step_dt),env.step_dt)
    phase=torch.remainder(env._lateral_clock/env.cfg.lateral_period,1.)
    blend=torch.clamp(env._lateral_clock/2.,0.,1.)
    blend=blend.square()*(3.-2.*blend)
    difference=yaw-env._lateral_yaw_reference
    error=torch.clamp(torch.atan2(torch.sin(difference),torch.cos(difference)),-.5,.5)
    return torch.stack([phase,blend,error],dim=-1)


def torque_observation(env):
    robot=env.scene['robot']
    if not hasattr(env,'_lateral_joint_ids'):
        env._lateral_joint_ids=robot.find_joints(env.cfg.joint_names,preserve_order=True)[0]
    return robot.data.applied_torque[:,env._lateral_joint_ids]/50.


@configclass
class PhaseObservationCfg(ObservationGroupCfg):
    state=ObservationTermCfg(func=phase_observation)
    def __post_init__(self):
        self.concatenate_terms=True
        self.enable_corruption=False


@configclass
class TorqueObservationCfg(ObservationGroupCfg):
    torque=ObservationTermCfg(func=torque_observation,noise=AdditiveUniformNoiseCfg(n_min=-.002,n_max=.002))
    def __post_init__(self):
        self.concatenate_terms=True
        self.enable_corruption=True


def heat_excess(env):
    if hasattr(env,'_training_heat_integral'):
        collector=env._training_heat_integral
        total=(collector.sum_squared-env._training_heat_previous).sum(-1)
        count=torch.clamp(collector.count[0]-env._training_heat_count,min=1)
        total=(total/count).float()
        env._training_heat_previous.copy_(collector.sum_squared)
        env._training_heat_count.copy_(collector.count[0])
        if not hasattr(env,'_mass_heat_budget'):
            robot=env.scene['robot']
            ratio=robot.root_physx_view.get_masses().sum(-1)/robot.data.default_mass.sum(-1)
            env._mass_heat_budget=env.cfg.lateral_heat_budget*ratio.to(env.device).square()
        budget=env._mass_heat_budget
    else:
        total=env.scene['robot'].data.applied_torque.square().sum(-1)
        budget=env.cfg.lateral_heat_budget
    return torch.clamp(total/budget-1.,min=0.,max=3.).square()


def motion_state(env):
    counter=getattr(env,'common_step_counter',0)
    velocity=env.scene['robot'].data.root_lin_vel_b[:,:2]
    length=getattr(env,'episode_length_buf',None)
    if length is None:length=torch.zeros(env.num_envs,device=env.device,dtype=torch.long)
    if not hasattr(env,'_smooth_velocity_counter'):
        env._smooth_velocity_counter=-1
        env._smooth_velocity=velocity.clone();env._last_velocity=velocity.clone()
        env._last_episode_length=length.clone()
        env._body_acceleration=torch.zeros_like(velocity)
    if env._smooth_velocity_counter!=counter:
        reset=length<env._last_episode_length
        alpha=1.-__import__('math').exp(-env.step_dt/1.)
        env._smooth_velocity=torch.where(reset[:,None],velocity,
            env._smooth_velocity+alpha*(velocity-env._smooth_velocity))
        env._body_acceleration=torch.where(reset[:,None],0.,(velocity-env._last_velocity)/env.step_dt)
        env._last_velocity=velocity.clone();env._last_episode_length=length.clone()
        env._smooth_velocity_counter=counter
    return env._smooth_velocity,env._body_acceleration


def mean_velocity_tracking(env,std=.035):
    mean,_=motion_state(env)
    target=env.command_manager.get_command('base_velocity')[:,:2]
    return torch.exp(-(target-mean).square().sum(-1)/std**2)


def body_acceleration(env):
    _,acceleration=motion_state(env)
    return torch.clamp(acceleration.square().sum(-1),max=400.)


def mean_velocity_observation(env):return motion_state(env)[0]


@configclass
class MeanVelocityObservationCfg(ObservationGroupCfg):
    mean=ObservationTermCfg(func=mean_velocity_observation)
    def __post_init__(self):
        self.concatenate_terms=True;self.enable_corruption=False


def configure_residual(cfg,args,training=True):
    parameters=json.loads(Path(args.phase_parameters).read_text())['parameters']
    cfg.lateral_period=parameters[3]
    cfg.lateral_heat_budget=args.heat_budget
    cfg.observations.phase_state=PhaseObservationCfg()
    cfg.observations.torque_state=TorqueObservationCfg()
    if not training:
        cfg.observations.torque_state.enable_corruption=args.sensor_noise
        return cfg
    cfg=configure_training(cfg)
    cfg.commands.base_velocity=LateralCommandCfg(asset_name='robot',resampling_time_range=(8.,12.),
        rel_standing_envs=0.,rel_heading_envs=0.,heading_command=False,debug_vis=False,
        ranges=UniformVelocityCommandCfg.Ranges(lin_vel_x=(0.,0.),lin_vel_y=(.035,.065),ang_vel_z=(0.,0.)))
    cfg.rewards.low_linear=RewardTermCfg(func=track_low_linear,weight=15.,params={'std':.035})
    cfg.rewards.low_yaw=RewardTermCfg(func=track_low_yaw,weight=12.,params={'std':.05})
    cfg.rewards.is_terminated=RewardTermCfg(func=is_terminated,weight=-5000.)
    cfg.rewards.heat_excess=RewardTermCfg(func=heat_excess,weight=-args.heat_weight)
    cfg.rewards.joint_torques_l2.weight=-.001
    cfg.rewards.flat_orientation_l2.weight=-60.
    cfg.rewards.base_height_l2.weight=-100.
    cfg.rewards.base_height_l2.params['target_height']=parameters[0]
    if args.smooth_training:
        cfg.rewards.low_linear.weight=10.
        cfg.rewards.mean_velocity=RewardTermCfg(func=mean_velocity_tracking,weight=40.,params={'std':.035})
        cfg.rewards.body_acceleration=RewardTermCfg(func=body_acceleration,weight=-.2)
        cfg.lateral_training_pushes=True
        cfg.observations.mean_velocity_state=MeanVelocityObservationCfg()
    cfg.rewards.rotation_gait_status.weight=0.
    cfg.rewards.rotation_gait_symmetry.weight=0.
    cfg.scene.terrain.physics_material.static_friction=1.
    cfg.scene.terrain.physics_material.dynamic_friction=1.
    cfg.events.randomize_rigid_body_material.params.update(static_friction_range=(.5,1.2),
        dynamic_friction_range=(.5,1.2),restitution_range=(0.,.1))
    cfg.events.randomize_rigid_body_mass.params['mass_distribution_params']=(.95,1.05)
    cfg.events.randomize_rigid_body_mass_base.params['mass_distribution_params']=(-.5,1.)
    if args.smooth_training:
        cfg.events.randomize_rigid_body_mass_base.params['mass_distribution_params']=(-.5,3.5)
    cfg.events.randomize_rigid_body_inertia.params['inertia_distribution_params']=(.95,1.05)
    cfg.events.randomize_com_positions.params['com_range']={key:(-.01,.01) for key in ['x','y','z']}
    cfg.events.randomize_apply_external_force_torque=None
    cfg.events.randomize_actuator_gains=None
    for actuator in cfg.scene.robot.actuators.values():
        actuator.motor_strength=(.95,1.05)
        actuator.PD_random_range=(.95,1.05)
        actuator.min_delay=0
        actuator.max_delay=1
        actuator.pos_bias_range=(-.01,.01)
    cfg.observations.policy.base_ang_vel.noise.n_min=-.02
    cfg.observations.policy.base_ang_vel.noise.n_max=.02
    cfg.observations.policy.projected_gravity.noise.n_min=-.01
    cfg.observations.policy.projected_gravity.noise.n_max=.01
    cfg.observations.policy.joint_vel.noise.n_min=-.2
    cfg.observations.policy.joint_vel.noise.n_max=.2
    cfg.observations.policy.joint_pos.noise.n_min=-.003
    cfg.observations.policy.joint_pos.noise.n_max=.003
    cfg.episode_length_s=24.
    if args.smooth_training:cfg.episode_length_s=36.
    return cfg


def train_residual(env,args):
    from rsl_rl.runners import OnPolicyRunner
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab.utils.io import dump_yaml
    if args.smooth_training:
        from s10_heat_integral import PhysicsTorqueIntegral
        env._training_heat_integral=PhysicsTorqueIntegral(env)
        env._training_heat_integral.enabled=True
        env._training_heat_previous=torch.zeros_like(env._training_heat_integral.sum_squared)
        env._training_heat_count=torch.zeros((),device=env.device,dtype=torch.long)
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parent/'rl_training/scripts/reinforcement_learning/rsl_rl'))
    import cli_args
    from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_s10.agents.rsl_rl_ppo_cfg import DeeproboticsS10RoughPPORunnerCfg
    config=DeeproboticsS10RoughPPORunnerCfg()
    config.seed=args.seed
    config.save_interval=100
    config.obs_groups={'actor':['policy','phase_state','torque_state'],'critic':['critic','phase_state','torque_state']}
    if args.smooth_training:config.obs_groups['critic'].append('mean_velocity_state')
    actor_class='s10_residual:CartesianPhaseResidualActor' if args.cartesian_residual else 's10_residual:PhaseResidualActor'
    config.actor.update(class_name=actor_class,hidden_dims=[128,128,64],
        phase_parameters=args.phase_parameters,baseline_path=args.baseline,residual_scale=.25)
    parameters=json.loads(Path(args.phase_parameters).read_text())['parameters']
    smoothing=parameters[17] if len(parameters)>17 else 1.
    config.actor['distribution_cfg']['init_std']=.03*smoothing
    config.critic['hidden_dims']=[256,128,64]
    config.algorithm.learning_rate=2e-4
    config.algorithm.desired_kl=.005
    config.algorithm.entropy_coef=.0002
    config_dict=cli_args.convert_rsl_rl_cfg_dict(config.to_dict())
    dump_yaml(str(Path(args.output)/'agent.yaml'),config_dict)
    wrapper=RslRlVecEnvWrapper(env,clip_actions=100.)
    runner=OnPolicyRunner(wrapper,config_dict,log_dir=args.output,device=env.device)
    if not args.checkpoint:
        with torch.no_grad():
            runner.alg.actor.distribution.log_std_param[-4:]=torch.log(torch.tensor(.03,device=env.device))
    if args.checkpoint:
        runner.load(args.checkpoint)
    else:
        initial=runner.alg.save()
        initial.update(iter=0,infos={'source':'bounded phase residual','phase_parameters':args.phase_parameters})
        torch.save(initial,str(Path(args.output)/'initial.pt'))
    if args.critic_warmup and not args.checkpoint:
        for parameter in runner.alg.actor.parameters():
            parameter.requires_grad_(False)
        runner.learn(args.critic_warmup,init_at_random_ep_len=True)
        runner.current_learning_iteration+=1
        for name,parameter in runner.alg.actor.named_parameters():
            parameter.requires_grad_(not name.startswith('expert.'))
    runner.learn(args.iterations,init_at_random_ep_len=True)
