# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Terrain and per-environment reward-weight curricula."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _env_indices(env: ManagerBasedRLEnv, env_ids: Sequence[int] | torch.Tensor | slice) -> torch.Tensor:
    if isinstance(env_ids, slice):
        return torch.arange(env.num_envs, device=env.device)[env_ids]
    return torch.as_tensor(env_ids, dtype=torch.long, device=env.device)


def _tracking_move_flags(
    env: ManagerBasedRLEnv,
    env_idx: torch.Tensor,
    lin_vel_threshold: tuple[float, float],
    ang_vel_threshold: tuple[float, float],
) -> tuple[torch.Tensor, torch.Tensor]:
    command = env.command_manager.get_term("base_velocity")
    tracking_xy = command.metrics["tracking_exp_vel_xy"][env_idx]
    tracking_yaw = command.metrics["tracking_exp_vel_yaw"][env_idx]
    move_up = (tracking_xy > lin_vel_threshold[1]) & (tracking_yaw > ang_vel_threshold[1])
    move_down = (tracking_xy < lin_vel_threshold[0]) & ~move_up
    return move_up, move_down


def tracking_exp_vel(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    lin_vel_threshold: tuple[float, float] = (0.3, 0.6),
    ang_vel_threshold: tuple[float, float] = (0.3, 0.5),
) -> torch.Tensor:
    del asset_cfg
    env_idx = _env_indices(env, env_ids)
    move_up, move_down = _tracking_move_flags(env, env_idx, lin_vel_threshold, ang_vel_threshold)
    env.scene.terrain.update_env_origins(env_idx, move_up, move_down)
    return torch.mean(env.scene.terrain.terrain_levels.float())


def modify_rewards_weight(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    term_name: str,
    init_weight: float,
    final_weight: float,
    lin_vel_threshold: tuple[float, float] = (0.3, 0.6),
    ang_vel_threshold: tuple[float, float] = (0.3, 0.5),
    step_size: float = 0.02,
    group_name: str | None = None,
) -> torch.Tensor:
    env_idx = _env_indices(env, env_ids)
    move_up, move_down = _tracking_move_flags(env, env_idx, lin_vel_threshold, ang_vel_threshold)
    per_env_weights = env.reward_manager.get_per_env_term_weights(term_name, group_name=group_name)
    current = per_env_weights[env_idx]
    current = current + (final_weight - current) * step_size * move_up.to(current.dtype)
    current = current + (init_weight - current) * step_size * move_down.to(current.dtype)
    env.reward_manager.set_term_weight_for_envs(term_name, env_idx, current, group_name=group_name)
    return per_env_weights.mean()
