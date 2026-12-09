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
    "--distributed", action="store_true", default=False, help="Run training with multiple GPUs or nodes."
)
# Generic warm-start & frozen-teacher anchoring hooks (no-op unless passed)
parser.add_argument(
    "--init_actor_from_onnx",
    type=str,
    default=None,
    help="Optional ONNX policy path to warm-start actor MLP weights directly.",
)
parser.add_argument(
    "--init_actor_std",
    type=float,
    default=0.25,
    help="Initial actor action std when warm-starting from ONNX (default: 0.25).",
)
parser.add_argument(
    "--init_wheel_std",
    type=float,
    default=None,
    help="Optional separate initial std for wheel joints (indices 12..15) during ONNX warm-start.",
)
parser.add_argument(
    "--critic_warmup_iters",
    type=int,
    default=None,
    help="Number of initial PPO iterations to train only the critic while keeping actor frozen.",
)
parser.add_argument(
    "--teacher_onnx_path",
    type=str,
    default=None,
    help="Optional frozen factory teacher ONNX path for command/terrain-gated action anchoring.",
)
parser.add_argument(
    "--teacher_anchor_coef",
    type=float,
    default=None,
    help="Override teacher action-anchor MSE loss coefficient.",
)
parser.add_argument(
    "--init_gait_level",
    type=float,
    default=None,
    help="Optional initial global gait_level in [0, 1] (recommended 1.0 for warm-start fine-tuning).",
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

    # Apply optional warm-start / teacher-anchor overrides cleanly on algorithm & env configs
    if args_cli.critic_warmup_iters is not None and hasattr(agent_cfg.algorithm, "critic_warmup_iters"):
        agent_cfg.algorithm.critic_warmup_iters = int(args_cli.critic_warmup_iters)
    effective_teacher_onnx = args_cli.teacher_onnx_path
    if (
        effective_teacher_onnx is None
        and args_cli.init_actor_from_onnx is not None
        and getattr(agent_cfg.algorithm, "teacher_anchor_coef", 0.0) > 0.0
    ):
        effective_teacher_onnx = args_cli.init_actor_from_onnx
    if effective_teacher_onnx is not None and hasattr(agent_cfg.algorithm, "teacher_onnx_path"):
        agent_cfg.algorithm.teacher_onnx_path = os.path.abspath(effective_teacher_onnx)
    if args_cli.teacher_anchor_coef is not None and hasattr(agent_cfg.algorithm, "teacher_anchor_coef"):
        agent_cfg.algorithm.teacher_anchor_coef = float(args_cli.teacher_anchor_coef)
    if effective_teacher_onnx is not None and hasattr(env_cfg, "rewards"):
        anchor_term = getattr(env_cfg.rewards, "factory_action_anchor", None)
        if anchor_term is not None and isinstance(getattr(anchor_term, "params", None), dict):
            anchor_term.params["teacher_onnx_path"] = os.path.abspath(effective_teacher_onnx)
    if args_cli.init_gait_level is not None:
        from rl_training.tasks.manager_based.locomotion.velocity.mdp import rewards as vel_rewards

        vel_rewards.gait_level = float(max(0.0, min(1.0, args_cli.init_gait_level)))
        print(f"[INFO] Initialized global gait_level = {vel_rewards.gait_level:.3f}")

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
    # load the checkpoint (supports both full resume and actor-only ONNX warm-start checkpoints)
    if agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        ckpt_peek = torch.load(resume_path, map_location="cpu", weights_only=False)
        if isinstance(ckpt_peek, dict) and ckpt_peek.get("infos", {}).get("warmstart_actor_only"):
            print("[INFO]: Detected actor-only warm-start checkpoint; loading actor weights only.")
            runner.load(
                resume_path,
                load_cfg={"actor": True, "critic": False, "optimizer": False, "iteration": False, "rnd": False},
            )
        else:
            runner.load(resume_path)
    elif args_cli.init_actor_from_onnx:
        from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_s10.warmstart_utils import (
            load_onnx_into_rsl_rl_actor,
        )

        init_std: float | list[float] = float(args_cli.init_actor_std)
        if args_cli.init_wheel_std is not None:
            init_std = [float(args_cli.init_actor_std)] * 12 + [float(args_cli.init_wheel_std)] * 4
        max_diff = load_onnx_into_rsl_rl_actor(
            runner.alg.actor,
            args_cli.init_actor_from_onnx,
            init_std=init_std,
            verify_ort=True,
        )
        print(
            f"[INFO]: Warm-started actor from ONNX {args_cli.init_actor_from_onnx} "
            f"(max_abs_diff={max_diff:.3e}, init_std={init_std})"
        )

    # dump the configuration into log-directory
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    
    # run training
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()