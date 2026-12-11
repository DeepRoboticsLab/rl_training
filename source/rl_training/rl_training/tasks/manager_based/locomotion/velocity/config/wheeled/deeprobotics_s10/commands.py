# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""Stratified low-speed velocity command generator for S10."""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import torch

from isaaclab.utils import configclass

import rl_training.tasks.manager_based.locomotion.velocity.mdp as mdp
from rl_training.tasks.manager_based.locomotion.velocity.mdp.commands import (
    UniformThresholdVelocityCommand,
    UniformThresholdVelocityCommandCfg,
)

from .sampling_utils import sample_stratified_single_axis_values

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class S10StratifiedVelocityCommand(UniformThresholdVelocityCommand):
    """Extends UniformThresholdVelocityCommand with log-uniform low-speed sampling.

    Fixes two obstacles for 0.05 low-speed learning:
    1) Removes the < 0.20 XY zero-clamping that erased low-speed linear commands.
    2) Samples a stratified low-speed fraction log-uniformly in [low_speed_min, low_speed_max]
       within single-axis envs, keeping is_heading_env=False for direct ang_vel_z
       commands so _update_command() does not overwrite them with heading control.
    """

    cfg: S10StratifiedVelocityCommandCfg

    def __init__(self, cfg: S10StratifiedVelocityCommandCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)

    def _resample_command(self, env_ids: Sequence[int]):
        # Call UniformVelocityCommand._resample_command directly (skip <0.2 zeroing)
        super(UniformThresholdVelocityCommand, self)._resample_command(env_ids)

        env_ids_t = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        n = len(env_ids_t)
        if n == 0:
            return

        slot = torch.empty(n, device=self.device).uniform_(0.0, 1.0)
        cum = 0.0

        rel_zero_vel = self.cfg.rel_zero_vel_envs
        mask_zero = slot < cum + rel_zero_vel
        cum += rel_zero_vel

        rel_only_lin_y = self.cfg.rel_only_lin_y_envs
        mask_only_y = (slot >= cum) & (slot < cum + rel_only_lin_y)
        cum += rel_only_lin_y

        rel_only_lin_x = self.cfg.rel_only_lin_x_envs
        mask_only_x = (slot >= cum) & (slot < cum + rel_only_lin_x)
        cum += rel_only_lin_x

        rel_only_ang_z = self.cfg.rel_only_ang_z_envs
        mask_only_ang = (slot >= cum) & (slot < cum + rel_only_ang_z)

        ids_zero = env_ids_t[mask_zero]
        ids_only_y = env_ids_t[mask_only_y]
        ids_only_x = env_ids_t[mask_only_x]
        ids_only_ang = env_ids_t[mask_only_ang]

        if len(ids_zero) > 0:
            self.vel_command_b[ids_zero, :] = 0.0
            self.is_standing_env[ids_zero] = True
            self.is_heading_env[ids_zero] = False

        if len(ids_only_y) > 0:
            self.vel_command_b[ids_only_y, 0] = 0.0
            self.vel_command_b[ids_only_y, 1] = sample_stratified_single_axis_values(
                len(ids_only_y),
                self._full_ranges_lin_vel_y,
                self.cfg.low_speed_fraction,
                self.cfg.low_speed_min,
                self.cfg.low_speed_max,
                device=self.device,
            )
            self.vel_command_b[ids_only_y, 2] = 0.0
            self.is_standing_env[ids_only_y] = False
            self.is_heading_env[ids_only_y] = False

        if len(ids_only_x) > 0:
            self.vel_command_b[ids_only_x, 0] = sample_stratified_single_axis_values(
                len(ids_only_x),
                self._full_ranges_lin_vel_x,
                self.cfg.low_speed_fraction,
                self.cfg.low_speed_min,
                self.cfg.low_speed_max,
                device=self.device,
            )
            self.vel_command_b[ids_only_x, 1] = 0.0
            self.vel_command_b[ids_only_x, 2] = 0.0
            self.is_standing_env[ids_only_x] = False
            self.is_heading_env[ids_only_x] = False

        if len(ids_only_ang) > 0:
            self.vel_command_b[ids_only_ang, 0] = 0.0
            self.vel_command_b[ids_only_ang, 1] = 0.0
            self.vel_command_b[ids_only_ang, 2] = sample_stratified_single_axis_values(
                len(ids_only_ang),
                self._full_ranges_ang_vel_z,
                self.cfg.low_speed_fraction,
                self.cfg.low_speed_min,
                self.cfg.low_speed_max,
                device=self.device,
            )
            self.is_standing_env[ids_only_ang] = False
            self.is_heading_env[ids_only_ang] = False


@configclass
class S10StratifiedVelocityCommandCfg(UniformThresholdVelocityCommandCfg):
    """Configuration for S10 stratified low-speed velocity sampling."""

    class_type: type = S10StratifiedVelocityCommand

    low_speed_fraction: float = 0.50
    """Fraction of single-axis envs sampled log-uniformly in [low_speed_min, low_speed_max]."""

    low_speed_min: float = 0.06
    """Lower bound of low-speed magnitude stratum (annealed down by curriculum)."""

    low_speed_max: float = 0.25
    """Upper bound of low-speed magnitude stratum (annealed down by curriculum)."""
