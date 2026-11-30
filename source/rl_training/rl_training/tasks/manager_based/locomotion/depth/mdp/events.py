# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Event terms specific to depth parkour."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def push_by_setting_velocity_without_stand(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    velocity_range: dict[str, tuple[float, float]],
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Push only environments with a non-zero locomotion command."""
    asset: Articulation = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=asset.device)
    velocity_w = asset.data.root_vel_w[env_ids].clone()
    ranges = torch.tensor(
        [velocity_range.get(key, (0.0, 0.0)) for key in ("x", "y", "z", "roll", "pitch", "yaw")],
        device=asset.device,
    )
    random_velocity = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], velocity_w.shape, asset.device)
    command = env.command_manager.get_command(command_name)[env_ids]
    should_push = (torch.norm(command[:, :2], dim=1) > 0.15) | (torch.abs(command[:, 2]) > 0.15)
    velocity_w += random_velocity * should_push.unsqueeze(-1)
    asset.write_root_velocity_to_sim(velocity_w, env_ids=env_ids)
