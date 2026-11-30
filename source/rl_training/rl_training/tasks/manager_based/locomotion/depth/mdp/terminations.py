# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Termination terms for generated parkour terrain."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
import isaaclab.utils.math as math_utils

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def sub_terrain_out_of_bounds(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    distance_buffer: float = 3.0,
) -> torch.Tensor:
    terrain_type = env.scene.cfg.terrain.terrain_type
    if terrain_type == "plane":
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    if terrain_type != "generator":
        raise ValueError(f"Unsupported terrain type: {terrain_type}")
    grid_width, grid_length = env.scene.terrain.cfg.terrain_generator.size
    asset: Articulation = env.scene[asset_cfg.name]
    relative_pos = asset.data.root_pos_w[:, :2] - env.scene.terrain.env_origins[:, :2]
    x_out = torch.abs(relative_pos[:, 0]) > 0.5 * grid_width - distance_buffer
    y_out = torch.abs(relative_pos[:, 1]) > 0.5 * grid_length - distance_buffer
    return x_out | y_out


def root_height_below_env_origin_minimum(
    env: ManagerBasedRLEnv,
    minimum_height: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    terrain_base_height = torch.clamp(env.scene.env_origins[:, 2], max=0.0)
    return asset.data.root_pos_w[:, 2] - terrain_base_height < minimum_height


def bad_orientation_pitch_roll(
    env: ManagerBasedRLEnv,
    pitch_limit: float = 1.1,
    roll_limit: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Terminate when pitch or roll exceeds independent thresholds."""
    asset: Articulation = env.scene[asset_cfg.name]
    roll, pitch, _ = math_utils.euler_xyz_from_quat(asset.data.root_quat_w)
    return (torch.abs(pitch) > pitch_limit) | (torch.abs(roll) > roll_limit)
