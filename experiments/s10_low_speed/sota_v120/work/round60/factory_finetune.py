"""Fine-tune the factory 57->16 MLP directly, retaining its SDK interface."""
import argparse
import json
from pathlib import Path
import sys
extra=argparse.ArgumentParser(add_help=False)
extra.add_argument('--unfreeze',choices=['last','last2','all'],default='last2')
extra.add_argument('--resume_factory',default='')
extra.add_argument('--warmup',type=int,default=60)
extra.add_argument('--max_difficulty',type=float,default=.35)
extra.add_argument('--curriculum_steps',type=int,default=0)
extra.add_argument('--learning_rate',type=float,default=1.e-4)
extra.add_argument('--resume_warmup',type=int,default=0)
extra.add_argument('--strong_objectives',action='store_true')
extra.add_argument('--normal_fraction',type=float,default=.1)
extra.add_argument('--narrow_commands',action='store_true')
extra.add_argument('--training_pushes',action='store_true')
options,remaining=extra.parse_known_args();sys.argv=[sys.argv[0]]+remaining
import s10_experiment as base
import torch
from isaaclab.envs.mdp import UniformVelocityCommand,UniformVelocityCommandCfg,is_terminated
from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.io import dump_yaml
from s10_training import configure_training
from s10_policy import load_baseline
from s10_heat_integral import PhysicsTorqueIntegral
from factory_objectives import reset_course,tracking_cost,mean_tracking,yaw_cost,joint_load,reverse_cost,directed_progress,orthogonal_drift


class FactoryLowCommand(UniformVelocityCommand):
    def _resample_command(self,env_ids):
        super()._resample_command(env_ids)
        n=len(env_ids)
        if not n:return
        r=torch.rand(n,device=self.device)
        axis=torch.where(r<.6,1,torch.where(r<.8,0,2))
        speed=torch.empty(n,device=self.device).uniform_(.035,.075 if options.narrow_commands else .12)
        speed[torch.rand(n,device=self.device)<.75]=.05
        if options.curriculum_steps:
            progress=min(1.,float(self._env.common_step_counter)/(24.*options.curriculum_steps))
            lateral=torch.empty(n,device=self.device).uniform_(.15,.25)*(1.-progress)+.05*progress
            lateral[torch.rand(n,device=self.device)<(.15+.75*progress)]=.05
            speed=torch.where(axis==1,lateral,speed)
        c=torch.zeros(n,3,device=self.device)
        c[torch.arange(n,device=self.device),axis]=speed
        slot=torch.rand(n,device=self.device)
        c[slot<.08]=0.
        normal=slot>1.-options.normal_fraction
        c[normal]*=torch.empty(int(normal.sum()),1,device=self.device).uniform_(.2,.5)/speed[normal,None]
        self.vel_command_b[env_ids]=c
        self.is_standing_env[env_ids]=False;self.is_heading_env[env_ids]=False


@configclass
class FactoryLowCommandCfg(UniformVelocityCommandCfg):
    class_type:type=FactoryLowCommand


def configure():
    a=base.args;cfg=configure_training(base.make_cfg(True))
    cfg.curriculum.terrain_levels=None;cfg.curriculum.gait_level=None
    cfg.commands.base_velocity=FactoryLowCommandCfg(asset_name='robot',resampling_time_range=(8.,16.),
        rel_standing_envs=0.,rel_heading_envs=0.,heading_command=False,debug_vis=False,
        ranges=UniformVelocityCommandCfg.Ranges(lin_vel_x=(0.,.7),lin_vel_y=(0.,.7),ang_vel_z=(0.,.7)))
    gen=cfg.scene.terrain.terrain_generator
    gen.num_rows=5;gen.num_cols=20;gen.curriculum=True;gen.difficulty_range=(0.,options.max_difficulty)
    for sub in gen.sub_terrains.values():sub.proportion*=.6
    from isaaclab.terrains import MeshPlaneTerrainCfg
    gen.sub_terrains['flat']=MeshPlaneTerrainCfg(proportion=.4)
    cfg.scene.terrain.max_init_terrain_level=4
    cfg.events.randomize_reset_base.func=reset_course
    cfg.events.randomize_rigid_body_material.params.update(static_friction_range=(.5,1.2),
        dynamic_friction_range=(.5,1.2),restitution_range=(0.,.1))
    cfg.events.randomize_rigid_body_mass_base.params['mass_distribution_params']=(-.5,3.5)
    cfg.events.randomize_rigid_body_mass.params['mass_distribution_params']=(.95,1.05)
    cfg.events.randomize_rigid_body_inertia.params['inertia_distribution_params']=(.95,1.05)
    cfg.events.randomize_com_positions.params['com_range']={'x':(-.01,.01),'y':(-.025,.025),'z':(-.01,.01)}
    cfg.events.randomize_apply_external_force_torque=None
    cfg.events.randomize_actuator_gains=None
    for actuator in cfg.scene.robot.actuators.values():
        actuator.motor_strength=(.95,1.05);actuator.PD_random_range=(.95,1.05)
        actuator.min_delay=0;actuator.max_delay=1
        if hasattr(actuator,'pos_bias_range'):actuator.pos_bias_range=(-.01,.01)
    cfg.observations.policy.base_ang_vel.noise.n_min=-.02;cfg.observations.policy.base_ang_vel.noise.n_max=.02
    cfg.observations.policy.projected_gravity.noise.n_min=-.01;cfg.observations.policy.projected_gravity.noise.n_max=.01
    cfg.observations.policy.joint_pos.noise.n_min=-.003;cfg.observations.policy.joint_pos.noise.n_max=.003
    cfg.observations.policy.joint_vel.noise.n_min=-.2;cfg.observations.policy.joint_vel.noise.n_max=.2
    cfg.rewards.low_linear.weight=0.;cfg.rewards.low_yaw.weight=0.
    cfg.rewards.factory_tracking=RewardTermCfg(func=tracking_cost,weight=-4.)
    cfg.rewards.factory_mean=RewardTermCfg(func=mean_tracking,weight=25.)
    cfg.rewards.factory_yaw=RewardTermCfg(func=yaw_cost,weight=-1.)
    cfg.rewards.factory_load=RewardTermCfg(func=joint_load,weight=-.3)
    cfg.rewards.factory_reverse=RewardTermCfg(func=reverse_cost,weight=-2.)
    if options.strong_objectives:
        cfg.rewards.factory_progress=RewardTermCfg(func=directed_progress,weight=10.)
        cfg.rewards.factory_orthogonal=RewardTermCfg(func=orthogonal_drift,weight=-.5)
        cfg.rewards.factory_load.weight=-1.
        cfg.rewards.factory_tracking.weight=-2.
    cfg.rewards.base_height_l2.weight=-20.;cfg.rewards.base_height_l2.params['target_height']=.42
    cfg.rewards.flat_orientation_l2.weight=-25.
    cfg.rewards.action_rate_l2.weight=-.04;cfg.rewards.action_smooth_l2.weight=-.025
    cfg.rewards.is_terminated=RewardTermCfg(func=is_terminated,weight=-1000.)
    cfg.episode_length_s=24.
    cfg.training_repeated_pushes=options.training_pushes
    return cfg


def main():
    a=base.args;torch.set_num_threads(4);torch.manual_seed(a.seed)
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    cfg=configure();dump_yaml(str(out/'env.yaml'),cfg)
    (out/'factory_options.json').write_text(json.dumps(vars(options),indent=2))
    import shutil
    shutil.copy2(__file__,out/'training_snapshot.py')
    shutil.copy2(Path(__file__).with_name('factory_objectives.py'),out/'objectives_snapshot.py')
    env=base.gym.make('Rough-Deeprobotics-S10-v0',cfg=cfg).unwrapped
    try:
        from rsl_rl.runners import OnPolicyRunner
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        sys.path.insert(0,str(Path(base.__file__).parent/'rl_training/scripts/reinforcement_learning/rsl_rl'))
        import cli_args
        from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_s10.agents.rsl_rl_ppo_cfg import DeeproboticsS10RoughPPORunnerCfg
        agent=DeeproboticsS10RoughPPORunnerCfg();agent.seed=a.seed;agent.save_interval=100
        agent.actor['distribution_cfg']['init_std']=.08
        agent.algorithm.learning_rate=options.learning_rate;agent.algorithm.desired_kl=.003;agent.algorithm.entropy_coef=.0003
        agent.critic['hidden_dims']=[256,128,64]
        config=cli_args.convert_rsl_rl_cfg_dict(agent.to_dict());dump_yaml(str(out/'agent.yaml'),config)
        env._factory_heat=PhysicsTorqueIntegral(env);env._factory_heat.enabled=True
        env._factory_heat_previous=torch.zeros_like(env._factory_heat.sum_squared)
        env._factory_heat_count=torch.zeros_like(env._factory_heat.count)
        wrapped=RslRlVecEnvWrapper(env,clip_actions=100.)
        runner=OnPolicyRunner(wrapped,config,log_dir=str(out),device=env.device)
        original=load_baseline(a.baseline,env.device)
        if options.resume_factory:
            runner.load(options.resume_factory)
            if options.resume_warmup:
                for parameter in runner.alg.actor.parameters():parameter.requires_grad_(False)
                runner.learn(options.resume_warmup,init_at_random_ep_len=True)
                runner.current_learning_iteration+=1
        else:
            runner.alg.actor.mlp.load_state_dict(original.mlp.state_dict())
            obs=wrapped.get_observations()
            with torch.no_grad():difference=float((runner.alg.actor(obs)-original(obs['policy'])).abs().max())
            assert difference==0.,difference
            (out/'factory_initialization.json').write_text(json.dumps({'factory_weight_initialization_error':difference,
                'input_dimension':int(obs['policy'].shape[-1]),'factory_source':a.baseline},indent=2))
            initial=runner.alg.save();initial['iter']=0;torch.save(initial,str(out/'initial.pt'))
            for parameter in runner.alg.actor.parameters():parameter.requires_grad_(False)
            runner.learn(options.warmup,init_at_random_ep_len=True)
            runner.current_learning_iteration+=1
        runner.alg.learning_rate=options.learning_rate
        for group in runner.alg.optimizer.param_groups:group['lr']=options.learning_rate
        for name,parameter in runner.alg.actor.named_parameters():
            trainable=options.unfreeze=='all' or name.startswith('distribution.')
            trainable|=name.startswith('mlp.6.') or (options.unfreeze=='last2' and name.startswith('mlp.4.'))
            parameter.requires_grad_(trainable)
        (out/'trainable_parameters.json').write_text(json.dumps([n for n,p in runner.alg.actor.named_parameters() if p.requires_grad],indent=2))
        runner.learn(a.iterations,init_at_random_ep_len=True)
    finally:env.close();base.app.close()


if __name__=='__main__':main()
