# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""Curriculum terms for S10 low-speed response and thermal load balancing."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def low_speed_band_curriculum(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    command_name: str = "base_velocity",
    start_min: float = 0.06,
    end_min: float = 0.025,
    start_max: float = 0.25,
    end_max: float = 0.15,
    anneal_steps: int = 12000,
) -> torch.Tensor:
    """Smoothly anneal the low-speed sampling band from [0.06, 0.25] down to [0.025, 0.15]."""
    cmd_term = env.command_manager.get_term(command_name)
    progress = min(max(float(env.common_step_counter) / max(float(anneal_steps), 1.0), 0.0), 1.0)
    cur_min = start_min + (end_min - start_min) * progress
    cur_max = start_max + (end_max - start_max) * progress
    cmd_term.cfg.low_speed_min = cur_min
    cmd_term.cfg.low_speed_max = cur_max
    return torch.tensor(cur_min, device=env.device)


def thermal_weight_curriculum(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    term_name: str = "thermal_steady_state_lse",
    base_weight: float = -2.5,
    start_scale: float = 0.30,
    end_scale: float = 1.00,
    warmup_steps: int = 4000,
    ramp_steps: int = 16000,
) -> torch.Tensor:
    """Ramp thermal LSE penalty weight after initial low-speed responsiveness forms."""
    term_cfg = env.reward_manager.get_term_cfg(term_name)
    if env.common_step_counter <= warmup_steps:
        scale = start_scale
    else:
        progress = min(max(float(env.common_step_counter - warmup_steps) / max(float(ramp_steps), 1.0), 0.0), 1.0)
        scale = start_scale + (end_scale - start_scale) * progress
    term_cfg.weight = base_weight * scale
    return torch.tensor(abs(term_cfg.weight), device=env.device)


def fixed_gait_level_curriculum(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    terrain_level_mean: float = 5.0,
) -> torch.Tensor:
    """Keep global gait_level active (1.0 when terrain_level_mean >= 3.0) without terrain_levels_vel."""
    from rl_training.tasks.manager_based.locomotion.velocity.mdp.rewards import (
        update_gait_level_from_terrain_mean,
    )

    val = update_gait_level_from_terrain_mean(terrain_level_mean)
    return torch.tensor(val, device=env.device)
