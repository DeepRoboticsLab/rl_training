"""Low-speed specialization from the frozen, public S10 deployment actor."""
import math
from pathlib import Path
import torch
from isaaclab.envs.mdp import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.managers import RewardTermCfg, SceneEntityCfg
from isaaclab.utils import configclass


class LowSpeedCommand(UniformVelocityCommand):
    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        n = len(env_ids)
        if n == 0:
            return
        axis = torch.randint(3, (n,), device=self.device)
        speed = torch.empty(n, device=self.device).uniform_(*self.cfg.speed_range)
        if not self.cfg.positive_only:
            speed *= torch.where(torch.rand(n, device=self.device) < .5, -1., 1.)
        exact = torch.rand(n, device=self.device) < self.cfg.exact_probability
        speed[exact] = torch.sign(speed[exact]) * .05
        command = torch.zeros((n, 3), device=self.device)
        command[torch.arange(n, device=self.device), axis] = speed
        # 15% exact zero; 10% mixed commands for stable transitions.
        slot = torch.rand(n, device=self.device)
        command[slot < .15] = 0
        mix = slot > 1.-self.cfg.mixed_fraction
        command[mix] = torch.empty((int(mix.sum()),3), device=self.device).uniform_(-.12,.12)
        self.vel_command_b[env_ids] = command
        self.is_standing_env[env_ids] = False
        self.is_heading_env[env_ids] = False


@configclass
class LowSpeedCommandCfg(UniformVelocityCommandCfg):
    class_type: type = LowSpeedCommand
    positive_only: bool = False
    speed_range: tuple = (.025,.12)
    exact_probability: float = .5
    mixed_fraction: float = .1


def track_low_linear(env, command_name='base_velocity',std=.05):
    error = env.command_manager.get_command(command_name)[:,:2] - env.scene['robot'].data.root_lin_vel_b[:,:2]
    return torch.exp(-error.square().sum(-1) / std**2)


def track_low_yaw(env, command_name='base_velocity',std=.05):
    error = env.command_manager.get_command(command_name)[:,2] - env.scene['robot'].data.root_ang_vel_b[:,2]
    return torch.exp(-error.square() / std**2)


def stand_only_at_zero(env, command_name, asset_cfg):
    robot = env.scene[asset_cfg.name]
    zero = torch.amax(torch.abs(env.command_manager.get_command(command_name)), dim=-1) < .01
    return (robot.data.joint_pos[:,asset_cfg.joint_ids] - robot.data.default_joint_pos[:,asset_cfg.joint_ids]).abs().sum(-1) * zero


def configure_training(cfg):
    # The upstream terrain curriculum leaves this global at 0 on a plane,
    # silently disabling torque, smoothness and contact costs. Keep them active.
    from rl_training.tasks.manager_based.locomotion.velocity.mdp import rewards
    rewards.gait_level = 1.0
    cfg.commands.base_velocity = LowSpeedCommandCfg(asset_name='robot', resampling_time_range=(5.,8.),
        rel_standing_envs=0., rel_heading_envs=0., heading_command=False, debug_vis=False,
        ranges=UniformVelocityCommandCfg.Ranges(lin_vel_x=(-.12,.12),lin_vel_y=(-.12,.12),ang_vel_z=(-.12,.12)))
    cfg.rewards.low_linear = RewardTermCfg(func=track_low_linear,weight=8.)
    cfg.rewards.low_yaw = RewardTermCfg(func=track_low_yaw,weight=6.)
    cfg.rewards.stand_still.func = stand_only_at_zero
    for name in ['hipx_joint_pos_penalty','hipy_joint_pos_penalty','knee_joint_pos_penalty']:
        term = getattr(cfg.rewards,name)
        term.params['command_threshold'] = .01
        term.params['velocity_threshold'] = .03
        for key in ['ang_cmd_threshold','y_cmd_threshold']:
            if key in term.params:
                term.params[key] = .01
    cfg.rewards.feet_slide_ang_z_cmd.params['cmd_ang_threshold'] = .01
    # Excessive periodic gait incentives at tiny speeds compete with tracking.
    # The existing broad tracking/posture/contact/smoothness costs remain active.
    cfg.rewards.rotation_gait_status.weight = .25
    cfg.rewards.rotation_gait_symmetry.weight = .5
    cfg.rewards.rotation_gait_status.params['ang_vel_threshold'] = .01
    cfg.rewards.rotation_gait_symmetry.params['ang_vel_threshold'] = .01
    cfg.rewards.joint_torques_l2.weight = -4e-5
    cfg.rewards.base_height_l2.weight = -40.
    cfg.rewards.base_height_l2.params['target_height'] = .42
    cfg.episode_length_s = 20.
    cfg.curriculum.gait_level = None
    # Keep mild physical variability; remove violent training pushes at .05 m/s.
    cfg.events.randomize_push_robot = None
    cfg.events.randomize_reset_base.params['pose_range']['roll'] = (-.05,.05)
    cfg.events.randomize_reset_base.params['pose_range']['pitch'] = (-.05,.05)
    for key in cfg.events.randomize_reset_base.params['velocity_range']:
        cfg.events.randomize_reset_base.params['velocity_range'][key] = (0.,0.)
    return cfg


def train(env,args):
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'scripts/reinforcement_learning/rsl_rl'))
    import cli_args
    from rsl_rl.runners import OnPolicyRunner
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab.utils.io import dump_yaml
    from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_s10.agents.rsl_rl_ppo_cfg import DeeproboticsS10RoughPPORunnerCfg
    from s10_policy import load_baseline
    agent_cfg = DeeproboticsS10RoughPPORunnerCfg()
    agent_cfg.seed = args.seed
    agent_cfg.save_interval = 100
    agent_cfg.actor['distribution_cfg']['init_std'] = .25
    agent_cfg.algorithm.learning_rate = 2e-4
    agent_cfg.algorithm.desired_kl = .005
    agent_cfg.algorithm.entropy_coef = .001
    if args.calibration:
        agent_cfg.actor['distribution_cfg']['init_std']=.03
        agent_cfg.algorithm.learning_rate=1e-4
        agent_cfg.algorithm.entropy_coef=0.
        agent_cfg.algorithm.desired_kl=.002
    cfg_dict = cli_args.convert_rsl_rl_cfg_dict(agent_cfg.to_dict())
    dump_yaml(str(Path(args.output)/'agent.yaml'),cfg_dict)
    wrapped = RslRlVecEnvWrapper(env,clip_actions=100.)
    runner = OnPolicyRunner(wrapped,cfg_dict,log_dir=args.output,device=env.device)
    if args.checkpoint:
        runner.load(args.checkpoint)
    else:
        baseline = load_baseline(args.baseline,env.device)
        runner.alg.actor.mlp.load_state_dict(baseline.mlp.state_dict())
        # Exact equivalence before optimizing the actor.
        obs = wrapped.get_observations()
        with torch.inference_mode():
            assert torch.allclose(runner.alg.actor(obs),baseline(obs['policy']),atol=1e-6)
        if args.bootstrap_gains:
            with torch.no_grad():
                runner.alg.actor.mlp[0].weight[:,6:9] *= torch.tensor(args.bootstrap_gains,device=env.device)
        if args.calibration:
            import json
            commands=json.loads(Path(args.calibration).read_text())['best_commands']
            matrix=torch.tensor(commands,device=env.device)/.05
            with torch.no_grad():
                weight=runner.alg.actor.mlp[0].weight[:,6:9].clone()
                runner.alg.actor.mlp[0].weight[:,6:9]=weight@matrix.T
        initial = runner.alg.save()
        initial.update(iter=0,infos={'source':'official ONNX baseline; fresh critic'})
        torch.save(initial,str(Path(args.output)/'initial.pt'))
    if args.critic_warmup and not args.checkpoint:
        for parameter in runner.alg.actor.parameters():
            parameter.requires_grad_(False)
        runner.learn(args.critic_warmup,init_at_random_ep_len=True)
        runner.current_learning_iteration+=1
        for parameter in runner.alg.actor.parameters():
            parameter.requires_grad_(True)
    runner.learn(args.iterations,init_at_random_ep_len=True)
