# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

# Copyright (c) 2024-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Script to train RL agent with RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys
import os

from isaaclab.app import AppLauncher

# local imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import cli_args

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument(
    "--init_onnx",
    type=str,
    default=None,
    help="Optional path to an ONNX policy file to warm-start the actor network losslessly.",
)
parser.add_argument(
    "--init_std",
    type=float,
    default=None,
    help="Optional initial action noise std to set after --init_onnx warm-start.",
)
parser.add_argument(
    "--max_std",
    type=float,
    default=None,
    help="Optional upper clamp on action noise std during fine-tuning (forces deterministic self-exciting gait).",
)
parser.add_argument(
    "--critic_warmup_iters",
    type=int,
    default=0,
    help="Optional number of critic-only warmup iterations (actor frozen) after --init_onnx.",
)
parser.add_argument(
    "--actor_lr",
    type=float,
    default=None,
    help="Optional fixed actor learning rate for warm-start fine-tuning (keeps critic LR independent).",
)
parser.add_argument(
    "--input_layer_lr_mult",
    type=float,
    default=1.0,
    help="Optional LR multiplier for the actor's first Linear layer (helps sharpen small-command sensitivity).",
)
parser.add_argument(
    "--critic_lr",
    type=float,
    default=None,
    help="Optional critic learning rate during warmup & warm-start fine-tuning.",
)
parser.add_argument(
    "--anchor_onnx",
    type=str,
    default=None,
    help="Optional separate ONNX reference policy for speed-gated anchoring (defaults to --init_onnx).",
)
parser.add_argument(
    "--anchor_coef",
    type=float,
    default=0.0,
    help="Optional speed-gated L2 action-mean anchor coefficient toward reference ONNX on normal/high speeds.",
)
parser.add_argument(
    "--anchor_cmd_low",
    type=float,
    default=0.25,
    help="Command magnitude below which anchor weight is 0.0 (full PPO freedom for low speeds).",
)
parser.add_argument(
    "--anchor_cmd_high",
    type=float,
    default=0.50,
    help="Command magnitude above which anchor weight is 1.0 (preserves normal/high-speed behavior).",
)
parser.add_argument(
    "--calibrated_anchor",
    action="store_true",
    default=False,
    help="Use command-calibrated teacher guidance across low speeds (DAgger-in-PPO Stage 1 warm-start).",
)
parser.add_argument(
    "--distributed", action="store_true", default=False, help="Run training with multiple GPUs or nodes."
)
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# suppress noisy omni.usd warnings (e.g. unresolved visual prim references)
import carb
carb.logging.acquire_logging().set_level_threshold_for_source(
    "omni.usd", carb.logging.LogSettingBehavior.OVERRIDE, carb.logging.LEVEL_ERROR
)

"""Check for minimum supported RSL-RL version."""

import importlib.metadata as metadata
from packaging import version

# check minimum supported rsl-rl version
RSL_RL_VERSION = "5.0.1"
installed_version = metadata.version("rsl-rl-lib")
if version.parse(installed_version) < version.parse(RSL_RL_VERSION):
    cmd = [sys.executable, "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    print(
        f"Please install the correct version of RSL-RL.\nExisting version is: '{installed_version}'"
        f" and required version is: '{RSL_RL_VERSION}'.\nTo install the correct version, run:"
        f"\n\n\t{' '.join(cmd)}\n"
    )
    exit(1)

"""Rest everything follows."""

import gymnasium as gym
import torch
from datetime import datetime

from rsl_rl.runners import OnPolicyRunner
from rsl_rl.utils import resolve_callable

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import rl_training.tasks  # noqa: F401
from rl_training.tasks.manager_based.locomotion.amp.envs.amp_locomotion_env import (
    AmpLocomotionEnv,
    AmpRslRlVecEnvWrapper,
)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Train with RSL-RL agent."""
    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )

    runner_class_name = getattr(agent_cfg, "class_name", "OnPolicyRunner")
    is_custom_runner = runner_class_name not in ("OnPolicyRunner", "DistillationRunner")

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # multi-gpu training configuration
    if args_cli.distributed:
        env_cfg.sim.device = f"cuda:{app_launcher.local_rank}"
        agent_cfg.device = f"cuda:{app_launcher.local_rank}"

        # set seed to have diversity in different threads
        seed = agent_cfg.seed + app_launcher.local_rank
        env_cfg.seed = seed
        agent_cfg.seed = seed

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    # specify directory for logging runs: {time-stamp}_{run_name}
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    # The Ray Tune workflow extracts experiment name using the logging line below, hence, do not change it (see PR #2346, comment-2819298849)
    print(f"Exact experiment name requested from command line: {log_dir}")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # save resume path before creating a new log_dir
    _algo_class_name = getattr(getattr(agent_cfg, "algorithm", None), "class_name", None)
    if agent_cfg.resume or _algo_class_name == "Distillation":
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    if isinstance(env.unwrapped, AmpLocomotionEnv):
        env = AmpRslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    else:
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    # convert config to dict and create runner
    train_cfg = agent_cfg.to_dict()
    if version.parse(installed_version) >= version.parse("5.0.0"):
        train_cfg = cli_args.convert_rsl_rl_cfg_dict(train_cfg)
    runner_class = resolve_callable(runner_class_name) if is_custom_runner else OnPolicyRunner
    runner = runner_class(env, train_cfg, log_dir=log_dir, device=agent_cfg.device)
    
    # write git state to logs
    runner.add_git_repo_to_log(__file__)
    # load the checkpoint
    if agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # load previously trained model
        runner.load(resume_path)
    elif args_cli.init_onnx:
        tools_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        from init_s10_from_onnx import install_speed_gated_anchor, load_onnx_into_rsl_rl_runner

        load_onnx_into_rsl_rl_runner(runner, args_cli.init_onnx, init_std=args_cli.init_std)
        if args_cli.anchor_coef > 0.0:
            anchor_path = args_cli.anchor_onnx if args_cli.anchor_onnx is not None else args_cli.init_onnx
            install_speed_gated_anchor(
                runner,
                anchor_path,
                anchor_coef=args_cli.anchor_coef,
                cmd_low=args_cli.anchor_cmd_low,
                cmd_high=args_cli.anchor_cmd_high,
                max_std=args_cli.max_std,
                calibrated_anchor=args_cli.calibrated_anchor,
            )
        # Ensure full gait/torque regularization from iter 0 when fine-tuning a pre-trained policy
        import rl_training.tasks.manager_based.locomotion.velocity.mdp.rewards as vel_rewards

        vel_rewards.gait_level = 1.0

    # dump the configuration into log-directory
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

    did_critic_warmup = False
    # optional critic-only warmup to prevent value-estimation shock to warm-started actor
    if args_cli.init_onnx and args_cli.critic_warmup_iters > 0:
        actor_mod = getattr(runner.alg, "actor", None) or getattr(runner.alg, "policy", None)
        critic_mod = getattr(runner.alg, "critic", None)
        if actor_mod is not None:
            saved_lr = float(runner.alg.learning_rate)
            saved_schedule = getattr(runner.alg, "schedule", "adaptive")
            warmup_lr = float(args_cli.critic_lr) if args_cli.critic_lr is not None else 1.0e-3
            print(
                f"[INFO] Critic warmup for {args_cli.critic_warmup_iters} iterations "
                f"(actor frozen, fixed critic lr={warmup_lr:.2e})..."
            )
            runner.alg.schedule = "fixed"
            runner.alg.learning_rate = warmup_lr
            for pg in runner.alg.optimizer.param_groups:
                pg["lr"] = warmup_lr
            for p in actor_mod.parameters():
                p.requires_grad_(False)
            runner.learn(num_learning_iterations=args_cli.critic_warmup_iters, init_at_random_ep_len=True)
            did_critic_warmup = True
            for p in actor_mod.parameters():
                p.requires_grad_(True)

            target_actor_lr = float(args_cli.actor_lr) if args_cli.actor_lr is not None else saved_lr
            target_critic_lr = float(args_cli.critic_lr) if args_cli.critic_lr is not None else max(saved_lr, 5.0e-4)
            target_schedule = "fixed" if args_cli.actor_lr is not None else saved_schedule
            runner.alg.schedule = target_schedule
            runner.alg.learning_rate = target_actor_lr

            if critic_mod is not None and (args_cli.actor_lr is not None or args_cli.critic_lr is not None):
                # Keep independent actor/critic learning rates and preserve warmed critic Adam moments
                old_opt = runner.alg.optimizer
                critic_states = {p: old_opt.state[p] for p in critic_mod.parameters() if p in old_opt.state}
                first_layer_params: list[torch.nn.Parameter] = []
                if args_cli.input_layer_lr_mult != 1.0 and hasattr(actor_mod, "mlp"):
                    for m in actor_mod.mlp.modules():
                        if isinstance(m, torch.nn.Linear):
                            first_layer_params = list(m.parameters())
                            break
                first_ids = {id(p) for p in first_layer_params}
                other_actor_params = [p for p in actor_mod.parameters() if id(p) not in first_ids]
                param_groups = []
                if first_layer_params:
                    param_groups.append(
                        {
                            "params": first_layer_params,
                            "lr": target_actor_lr * float(args_cli.input_layer_lr_mult),
                            "fixed_lr": False,
                        }
                    )
                param_groups.append({"params": other_actor_params, "lr": target_actor_lr, "fixed_lr": False})
                param_groups.append({"params": list(critic_mod.parameters()), "lr": target_critic_lr, "fixed_lr": True})
                new_opt = torch.optim.Adam(param_groups)
                for p, st in critic_states.items():
                    new_opt.state[p] = st
                runner.alg.optimizer = new_opt
            else:
                for pg in runner.alg.optimizer.param_groups:
                    pg["lr"] = target_actor_lr
                for p in actor_mod.parameters():
                    runner.alg.optimizer.state.pop(p, None)

            print(
                f"[INFO] Critic warmup complete; unfroze actor with actor_lr={target_actor_lr:.2e}, "
                f"critic_lr={target_critic_lr:.2e} (schedule={target_schedule})."
            )

    # run training
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=not did_critic_warmup)

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()