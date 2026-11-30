# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD-3-Clause

"""DR02 depth parkour task registration."""

import gymnasium as gym

from . import agents  # noqa: F401


gym.register(
    id="Depth-Rough-Deeprobotics-DR02-v0",
    entry_point="rl_training.tasks.manager_based.locomotion.depth.depth_env:DepthEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.dr02_env_cfg:DR02DepthRoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DR02DepthPPORunnerCfg",
    },
)

gym.register(
    id="Depth-Rough-Deeprobotics-DR02-Play-v0",
    entry_point="rl_training.tasks.manager_based.locomotion.depth.depth_env:DepthEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.dr02_env_cfg:DR02DepthRoughEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DR02DepthPPORunnerCfg",
    },
)
