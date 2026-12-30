# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""S10-specific terrain-aware stratified velocity command generator.

Kept strictly inside ``deeprobotics_s10`` so shared locomotion tasks
(Lite3, M20, M20S, DR02) remain completely untouched.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import torch
from isaaclab.utils import configclass

import rl_training.tasks.manager_based.locomotion.velocity.mdp as mdp

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class S10StratifiedVelocityCommand(mdp.UniformThresholdVelocityCommand):
    """Stratified SE(2) command generator supporting micro-speed single-axis sampling on flat ground."""

    cfg: S10StratifiedVelocityCommandCfg

    def _resample_command(self, env_ids: Sequence[int]):
        mdp.UniformVelocityCommand._resample_command(self, env_ids)
        threshold = float(getattr(self.cfg, "small_cmd_threshold", 0.014))
        self.vel_command_b[env_ids, :2] *= (
            torch.norm(self.vel_command_b[env_ids, :2], dim=1) > threshold
        ).unsqueeze(1)

        n = len(env_ids)
        if n == 0:
            return

        if not isinstance(env_ids, torch.Tensor):
            env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)

        # Terrain-aware stratification: allocate micro-speed / zero-hold samples primarily to flat ground
        # while ensuring rough obstacle terrains always train at realistic traversal speeds.
        is_flat = None
        terrain = getattr(self._env.scene, "terrain", None)
        if terrain is not None and hasattr(terrain, "terrain_types"):
            t_types = terrain.terrain_types[env_ids]
            flat_idx = 0
            cfg_t = getattr(terrain, "cfg", None)
            t_gen = getattr(cfg_t, "terrain_generator", None) if cfg_t is not None else None
            sub_t = getattr(t_gen, "sub_terrains", None) if t_gen is not None else None
            if isinstance(sub_t, dict) and "flat" in sub_t:
                flat_idx = list(sub_t.keys()).index("flat")
                is_flat = t_types == flat_idx

        rel_low_x = float(self.cfg.rel_low_speed_lin_x_envs)
        rel_low_y = float(self.cfg.rel_low_speed_lin_y_envs)
        rel_low_ang = float(self.cfg.rel_low_speed_ang_z_envs)
        has_low_speed = (rel_low_x + rel_low_y + rel_low_ang) > 0.0

        slot = torch.empty(n, device=self.device).uniform_(0.0, 1.0)
        if is_flat is None or not has_low_speed or not bool(getattr(self.cfg, "terrain_aware_stratification", True)):
            cum = 0.0
            mask_zero = slot < cum + self.cfg.rel_zero_vel_envs
            cum += self.cfg.rel_zero_vel_envs
            mask_only_y = (slot >= cum) & (slot < cum + self.cfg.rel_only_lin_y_envs)
            cum += self.cfg.rel_only_lin_y_envs
            mask_only_x = (slot >= cum) & (slot < cum + self.cfg.rel_only_lin_x_envs)
            cum += self.cfg.rel_only_lin_x_envs
            mask_only_ang = (slot >= cum) & (slot < cum + self.cfg.rel_only_ang_z_envs)
            cum += self.cfg.rel_only_ang_z_envs
            mask_low_x = (slot >= cum) & (slot < cum + rel_low_x)
            cum += rel_low_x
            mask_low_y = (slot >= cum) & (slot < cum + rel_low_y)
            cum += rel_low_y
            mask_low_ang = (slot >= cum) & (slot < cum + rel_low_ang)

            ids_zero = env_ids[mask_zero]
            ids_only_y = env_ids[mask_only_y]
            ids_only_x = env_ids[mask_only_x]
            ids_only_ang = env_ids[mask_only_ang]
            ids_low_x = env_ids[mask_low_x]
            ids_low_y = env_ids[mask_low_y]
            ids_low_ang = env_ids[mask_low_ang]
        else:
            is_rough = ~is_flat
            ids_zero = env_ids[is_flat & (slot < 0.14)]
            ids_low_x = env_ids[is_flat & (slot >= 0.14) & (slot < 0.30)]
            ids_low_y = env_ids[is_flat & (slot >= 0.30) & (slot < 0.56)]
            ids_low_ang = env_ids[is_flat & (slot >= 0.56) & (slot < 0.80)]
            ids_only_x = env_ids[(is_flat & (slot >= 0.80) & (slot < 0.88)) | (is_rough & (slot < 0.30))]
            ids_only_y = env_ids[is_flat & (slot >= 0.88) & (slot < 0.94)]
            ids_only_ang = env_ids[is_flat & (slot >= 0.94)]

            # Ensure rough-terrain envs always receive obstacle-climbing speed (||cmd_xy|| >= 0.40)
            ids_rough_climb = env_ids[is_rough]
            if len(ids_rough_climb) > 0:
                small_rough = torch.norm(self.vel_command_b[ids_rough_climb, :2], dim=1) < 0.40
                boost_ids = ids_rough_climb[small_rough]
                if len(boost_ids) > 0:
                    lo, hi = self.cfg.rough_min_vx_range
                    self.vel_command_b[boost_ids, 0] = torch.empty(len(boost_ids), device=self.device).uniform_(lo, hi)
                    self.vel_command_b[boost_ids, 1] = 0.0
                    self.is_standing_env[boost_ids] = False

        if len(ids_zero) > 0:
            self.vel_command_b[ids_zero, :] = 0.0
            self.is_standing_env[ids_zero] = True
            self.is_heading_env[ids_zero] = False

        if len(ids_only_y) > 0:
            self.vel_command_b[ids_only_y, 0] = 0.0
            self.vel_command_b[ids_only_y, 1] = torch.empty(len(ids_only_y), device=self.device).uniform_(
                *self._full_ranges_lin_vel_y
            )
            self.vel_command_b[ids_only_y, 2] = 0.0
            self.is_standing_env[ids_only_y] = False
            self.is_heading_env[ids_only_y] = False

        if len(ids_only_x) > 0:
            self.vel_command_b[ids_only_x, 0] = torch.empty(len(ids_only_x), device=self.device).uniform_(
                *self._full_ranges_lin_vel_x
            )
            self.vel_command_b[ids_only_x, 1] = 0.0
            self.vel_command_b[ids_only_x, 2] = 0.0
            self.is_standing_env[ids_only_x] = False
            self.is_heading_env[ids_only_x] = False

        if len(ids_only_ang) > 0:
            self.vel_command_b[ids_only_ang, 0] = 0.0
            self.vel_command_b[ids_only_ang, 1] = 0.0
            self.is_standing_env[ids_only_ang] = False
            self.is_heading_env[ids_only_ang] = True
            if self.cfg.heading_command:
                self.heading_target[ids_only_ang] = torch.empty(len(ids_only_ang), device=self.device).uniform_(
                    *self.cfg.ranges.heading
                )

        def _sample_signed_magnitude(count: int, mag_range: tuple[float, float]) -> torch.Tensor:
            unif_mags = torch.empty(count, device=self.device).uniform_(mag_range[0], mag_range[1])
            focus_pts = torch.tensor([0.025, 0.030, 0.050, 0.050, 0.075], device=self.device)
            focus_idx = torch.randint(0, focus_pts.numel(), (count,), device=self.device)
            focus_jitter = torch.empty(count, device=self.device).uniform_(-0.003, 0.003)
            focus_mags = torch.clamp(focus_pts[focus_idx] + focus_jitter, mag_range[0], mag_range[1])
            use_focus = torch.rand(count, device=self.device) < 0.55
            mags = torch.where(use_focus, focus_mags, unif_mags)
            signs = torch.where(
                torch.rand(count, device=self.device) < 0.5,
                torch.ones(count, device=self.device),
                -torch.ones(count, device=self.device),
            )
            return mags * signs

        if len(ids_low_x) > 0:
            self.vel_command_b[ids_low_x, 0] = _sample_signed_magnitude(len(ids_low_x), self.cfg.low_speed_lin_x_range)
            self.vel_command_b[ids_low_x, 1] = 0.0
            self.vel_command_b[ids_low_x, 2] = 0.0
            self.is_standing_env[ids_low_x] = False
            self.is_heading_env[ids_low_x] = False

        if len(ids_low_y) > 0:
            self.vel_command_b[ids_low_y, 0] = 0.0
            self.vel_command_b[ids_low_y, 1] = _sample_signed_magnitude(len(ids_low_y), self.cfg.low_speed_lin_y_range)
            self.vel_command_b[ids_low_y, 2] = 0.0
            self.is_standing_env[ids_low_y] = False
            self.is_heading_env[ids_low_y] = False

        if len(ids_low_ang) > 0:
            self.vel_command_b[ids_low_ang, 0] = 0.0
            self.vel_command_b[ids_low_ang, 1] = 0.0
            self.vel_command_b[ids_low_ang, 2] = _sample_signed_magnitude(
                len(ids_low_ang), self.cfg.low_speed_ang_z_range
            )
            self.is_standing_env[ids_low_ang] = False
            self.is_heading_env[ids_low_ang] = False


@configclass
class S10StratifiedVelocityCommandCfg(mdp.UniformThresholdVelocityCommandCfg):
    """Configuration for the S10-only stratified velocity command generator."""

    class_type: type = S10StratifiedVelocityCommand

    small_cmd_threshold: float = 0.014
    terrain_aware_stratification: bool = True
    rough_min_vx_range: tuple[float, float] = (0.45, 1.55)

    rel_low_speed_lin_x_envs: float = 0.0
    rel_low_speed_lin_y_envs: float = 0.0
    rel_low_speed_ang_z_envs: float = 0.0

    low_speed_lin_x_range: tuple[float, float] = (0.020, 0.14)
    low_speed_lin_y_range: tuple[float, float] = (0.020, 0.14)
    low_speed_ang_z_range: tuple[float, float] = (0.020, 0.14)
