# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Flat-patch goal commands converted to bounded base velocities."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm
from isaaclab.markers import VisualizationMarkers
from isaaclab.utils.math import quat_apply_inverse, wrap_to_pi, yaw_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
    from .commands_cfg import PoseVelocityCommandCfg


def sample_uniform(ranges: torch.Tensor) -> torch.Tensor:
    if ranges.ndim != 2 or ranges.shape[1] != 2:
        raise ValueError("ranges must have shape (batch, 2).")
    if torch.any(ranges[:, 1] < ranges[:, 0]):
        raise ValueError("range upper bounds must be greater than or equal to lower bounds.")
    return ranges[:, 0] + torch.rand(len(ranges), device=ranges.device, dtype=ranges.dtype) * (
        ranges[:, 1] - ranges[:, 0]
    )


def clamp_to_ranges(values: torch.Tensor, ranges: torch.Tensor) -> torch.Tensor:
    if values.ndim != 1 or ranges.shape != (len(values), 2):
        raise ValueError("values and ranges must have shapes (batch,) and (batch, 2).")
    if torch.any(ranges[:, 1] < ranges[:, 0]):
        raise ValueError("range upper bounds must be greater than or equal to lower bounds.")
    return torch.maximum(torch.minimum(values, ranges[:, 1]), ranges[:, 0])


def target_distance_reached(target_xy: torch.Tensor, root_xy: torch.Tensor, distance_threshold: float) -> torch.Tensor:
    if distance_threshold < 0.0:
        raise ValueError("distance_threshold must be non-negative.")
    return torch.norm(target_xy - root_xy, dim=1) <= distance_threshold


def signed_target_heading_offset(axis: torch.Tensor, signed_speed: torch.Tensor) -> torch.Tensor:
    if axis.shape != signed_speed.shape:
        raise ValueError("axis and signed_speed must have matching shapes.")
    if torch.any((axis != 1) & (axis != 2)):
        raise ValueError("axis values must be 1 (x) or 2 (y).")
    offset = torch.zeros_like(signed_speed)
    offset[(axis == 1) & (signed_speed < 0.0)] = math.pi
    offset[(axis == 2) & (signed_speed > 0.0)] = -0.5 * math.pi
    offset[(axis == 2) & (signed_speed < 0.0)] = 0.5 * math.pi
    return offset


def signed_target_linear_velocity(
    axis: torch.Tensor, signed_speed: torch.Tensor, target_distance: torch.Tensor, velocity_stiffness: float
) -> torch.Tensor:
    if not (axis.shape == signed_speed.shape == target_distance.shape):
        raise ValueError("signed-target inputs must have matching shapes.")
    if torch.any((axis != 1) & (axis != 2)):
        raise ValueError("axis values must be 1 (x) or 2 (y).")
    if velocity_stiffness < 0.0:
        raise ValueError("velocity_stiffness must be non-negative.")
    magnitude = torch.minimum(target_distance.clamp_min(0.0) * velocity_stiffness, signed_speed.abs())
    command = torch.zeros(len(axis), 2, device=axis.device, dtype=signed_speed.dtype)
    command[axis == 1, 0] = signed_speed[axis == 1].sign() * magnitude[axis == 1]
    command[axis == 2, 1] = signed_speed[axis == 2].sign() * magnitude[axis == 2]
    return command


def select_distant_target_indices(
    targets_xy: torch.Tensor,
    root_xy: torch.Tensor,
    distance_threshold: float,
    random_scores: torch.Tensor | None = None,
) -> torch.Tensor:
    if distance_threshold < 0.0:
        raise ValueError("distance_threshold must be non-negative.")
    if targets_xy.ndim != 3 or targets_xy.shape[-1] != 2:
        raise ValueError("targets_xy must have shape (batch, targets, 2).")
    if root_xy.shape != (targets_xy.shape[0], 2):
        raise ValueError("root_xy must have shape (batch, 2).")
    if targets_xy.shape[1] == 0:
        raise ValueError("targets_xy must contain at least one candidate per batch.")
    if random_scores is None:
        random_scores = torch.rand(targets_xy.shape[:2], device=targets_xy.device, dtype=targets_xy.dtype)
    elif random_scores.shape != targets_xy.shape[:2]:
        raise ValueError("random_scores must have shape (batch, targets).")
    distances = torch.norm(targets_xy - root_xy.unsqueeze(1), dim=-1)
    valid = distances > distance_threshold
    random_choice = random_scores.masked_fill(~valid, float("-inf")).argmax(dim=1)
    return torch.where(valid.any(dim=1), random_choice, distances.argmax(dim=1))


class PoseVelocityCommand(CommandTerm):
    cfg: PoseVelocityCommandCfg

    def __init__(self, cfg: PoseVelocityCommandCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.robot: Articulation = env.scene[cfg.asset_name]
        self.terrain = env.scene["terrain"]
        shape = (self.num_envs, 3)
        self.pos_command_w = torch.zeros(shape, device=self.device)
        self.pos_command_b = torch.zeros(shape, device=self.device)
        self.heading_command_w = torch.zeros(self.num_envs, device=self.device)
        self.heading_command_b = torch.zeros_like(self.heading_command_w)
        self.vel_command_b = torch.zeros(shape, device=self.device)
        self.max_command_b = torch.zeros(self.num_envs, 2, device=self.device)
        self.is_standing_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        for name in ("error_vel_xy", "error_vel_yaw", "tracking_exp_vel_xy", "tracking_exp_vel_yaw"):
            self.metrics[name] = torch.zeros(self.num_envs, device=self.device)
        self.lin_vel_x_range = torch.zeros(self.num_envs, 2, device=self.device)
        self.lin_vel_y_range = torch.zeros_like(self.lin_vel_x_range)
        self.ang_vel_z_range = torch.zeros_like(self.lin_vel_x_range)
        self.random_lin_vel_x_range = torch.zeros_like(self.lin_vel_x_range)
        self.random_lin_vel_y_range = torch.zeros_like(self.lin_vel_x_range)
        self.random_ang_vel_z_range = torch.zeros_like(self.lin_vel_x_range)
        self.random_velocity_indices = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.random_lin_vel_x = torch.zeros(self.num_envs, device=self.device)
        self.random_lin_vel_y = torch.zeros_like(self.random_lin_vel_x)
        self.random_ang_vel_z = torch.zeros_like(self.random_lin_vel_x)
        self.signed_target_axis = torch.zeros(self.num_envs, dtype=torch.int8, device=self.device)
        self.signed_target_speed = torch.zeros(self.num_envs, device=self.device)
        for attr, limits in (
            ("random_lin_vel_x_range", cfg.ranges.lin_vel_x),
            ("random_lin_vel_y_range", cfg.ranges.lin_vel_y),
            ("random_ang_vel_z_range", cfg.ranges.ang_vel_z),
        ):
            getattr(self, attr)[:] = torch.tensor(limits, device=self.device)
        self._configure_terrain_ranges()
        if "target" not in self.terrain.flat_patches:
            raise RuntimeError(f"Terrain requires flat patch 'target'; found {list(self.terrain.flat_patches)}")
        self.valid_targets = self.terrain.flat_patches["target"]

    def _configure_terrain_ranges(self):
        if self.cfg.signed_target_velocity_axes and self.cfg.velocity_ranges is None:
            raise ValueError("signed_target_velocity_axes requires velocity_ranges.")
        if self.cfg.velocity_ranges is None:
            return
        generator = self.terrain.cfg.terrain_generator
        terrain_generator = getattr(self.terrain, "terrain_generator", None)
        grid = getattr(terrain_generator, "subterrain_index_grid", None)
        if grid is not None:
            sub_indices = np.asarray(grid[0], dtype=np.int32)
        else:
            proportions = np.array([cfg.proportion for cfg in generator.sub_terrains.values()])
            proportions /= proportions.sum()
            sub_indices = np.array([
                np.min(np.where(col / generator.num_cols + 0.001 < np.cumsum(proportions))[0])
                for col in range(generator.num_cols)
            ], dtype=np.int32)
        names = list(generator.sub_terrains)
        if set(self.cfg.velocity_ranges) != set(names):
            raise ValueError("velocity_ranges keys must exactly match terrain sub_terrains")
        for name, ranges in self.cfg.velocity_ranges.items():
            terrain_type = names.index(name)
            for column in np.where(sub_indices == terrain_type)[0]:
                env_ids = torch.where(self.terrain.terrain_types == column)[0]
                for buf, key in (
                    (self.lin_vel_x_range, "lin_vel_x"),
                    (self.lin_vel_y_range, "lin_vel_y"),
                    (self.ang_vel_z_range, "ang_vel_z"),
                ):
                    buf[env_ids] = torch.tensor(ranges[key], device=self.device)
        for name in self.cfg.random_velocity_terrain or []:
            if name not in names:
                raise ValueError(f"Random-velocity terrain {name!r} is not configured.")
            terrain_type = names.index(name)
            ranges = self.cfg.velocity_ranges[name]
            for column in np.where(sub_indices == terrain_type)[0]:
                env_ids = torch.where(self.terrain.terrain_types == column)[0]
                self.random_velocity_indices[env_ids] = True
                for buf, key in (
                    (self.random_lin_vel_x_range, "lin_vel_x"),
                    (self.random_lin_vel_y_range, "lin_vel_y"),
                    (self.random_ang_vel_z_range, "ang_vel_z"),
                ):
                    buf[env_ids] = torch.tensor(ranges[key], device=self.device)
        for name, axis_name in (self.cfg.signed_target_velocity_axes or {}).items():
            if name not in names:
                raise ValueError(f"Signed-target terrain {name!r} is not configured.")
            if axis_name not in ("x", "y"):
                raise ValueError(f"Signed-target axis for {name} must be 'x' or 'y'.")
            terrain_type = names.index(name)
            for column in np.where(sub_indices == terrain_type)[0]:
                env_ids = torch.where(self.terrain.terrain_types == column)[0]
                if torch.any(self.random_velocity_indices[env_ids]):
                    raise ValueError(f"Terrain {name} cannot use random and signed-target velocity control together.")
                self.signed_target_axis[env_ids] = 1 if axis_name == "x" else 2

    @property
    def command(self) -> torch.Tensor:
        return self.vel_command_b

    @property
    def pose_command(self) -> torch.Tensor:
        return torch.cat((self.pos_command_b[:, :2], self.vel_command_b[:, :1]), dim=1)

    def _update_metrics(self):
        max_steps = self.cfg.resampling_time_range[1] / self._env.step_dt
        self.metrics["error_vel_xy"] += torch.norm(self.command[:, :2] - self.robot.data.root_lin_vel_b[:, :2], dim=-1) / max_steps
        self.metrics["error_vel_yaw"] += torch.abs(self.command[:, 2] - self.robot.data.root_ang_vel_b[:, 2]) / max_steps
        lin_err = torch.sum(torch.square(self.command[:, :2] - self.robot.data.root_lin_vel_b[:, :2]), dim=1)
        ang_err = torch.square(self.command[:, 2] - self.robot.data.root_ang_vel_b[:, 2])
        self.metrics["tracking_exp_vel_xy"] += torch.exp(-lin_err / self.cfg.lin_vel_metrics_std**2) / self._env.max_episode_length
        self.metrics["tracking_exp_vel_yaw"] += torch.exp(-ang_err / self.cfg.ang_vel_metrics_std**2) / self._env.max_episode_length

    def _resample_command(self, env_ids: Sequence[int] | slice | None):
        if env_ids is None:
            env_ids = slice(None)
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        else:
            env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        candidate_targets = self.valid_targets[
            self.terrain.terrain_levels[env_ids], self.terrain.terrain_types[env_ids]
        ]
        target_ids = select_distant_target_indices(
            candidate_targets[:, :, :2],
            self.robot.data.root_pos_w[env_ids, :2],
            self.cfg.target_dis_threshold,
        )
        batch_ids = torch.arange(len(env_ids), device=self.device)
        self.pos_command_w[env_ids] = candidate_targets[batch_ids, target_ids]
        self.max_command_b[env_ids, 0] = sample_uniform(self.lin_vel_x_range[env_ids])
        self.max_command_b[env_ids, 1] = sample_uniform(self.lin_vel_y_range[env_ids])
        self.is_standing_env[env_ids] = torch.rand(len(env_ids), device=self.device) <= self.cfg.rel_standing_envs
        random_ids = env_ids[self.random_velocity_indices[env_ids]]
        self._resample_random_velocity(random_ids)
        signed_ids = env_ids[self.signed_target_axis[env_ids] != 0]
        if signed_ids.numel() > 0:
            use_x = self.signed_target_axis[signed_ids] == 1
            speed_range = torch.where(
                use_x.unsqueeze(1), self.lin_vel_x_range[signed_ids], self.lin_vel_y_range[signed_ids]
            )
            self.signed_target_speed[signed_ids] = sample_uniform(speed_range)

    def _resample_random_velocity(self, env_ids: torch.Tensor):
        if env_ids.numel() == 0:
            return
        self.random_lin_vel_x[env_ids] = sample_uniform(self.random_lin_vel_x_range[env_ids])
        self.random_lin_vel_y[env_ids] = sample_uniform(self.random_lin_vel_y_range[env_ids])
        self.random_ang_vel_z[env_ids] = sample_uniform(self.random_ang_vel_z_range[env_ids])

    def _update_command(self):
        target = self.pos_command_w - self.robot.data.root_pos_w
        distance = torch.norm(target[:, :2], dim=1)
        reached = (
            ~self.random_velocity_indices
            & ~self.is_standing_env
            & target_distance_reached(
                self.pos_command_w[:, :2], self.robot.data.root_pos_w[:, :2], self.cfg.target_dis_threshold
            )
        )
        reached_ids = reached.nonzero(as_tuple=False).flatten()
        if reached_ids.numel() > 0:
            self._resample(reached_ids)
            target = self.pos_command_w - self.robot.data.root_pos_w
            distance = torch.norm(target[:, :2], dim=1)

        self.pos_command_b[:] = quat_apply_inverse(yaw_quat(self.robot.data.root_quat_w), target)
        direction = torch.atan2(target[:, 1], target[:, 0])
        desired_heading = direction.clone()
        signed_ids = (self.signed_target_axis != 0).nonzero(as_tuple=False).flatten()
        if signed_ids.numel() > 0:
            signed_speed = self.signed_target_speed[signed_ids]
            desired_heading[signed_ids] += signed_target_heading_offset(
                self.signed_target_axis[signed_ids], signed_speed
            )
            idle_ids = signed_ids[signed_speed == 0.0]
            desired_heading[idle_ids] = self.robot.data.heading_w[idle_ids]
        self.heading_command_w = wrap_to_pi(desired_heading - self.robot.data.heading_w)
        raw_yaw = self.heading_command_w * self.cfg.heading_control_stiffness
        self.vel_command_b[:, 2] = clamp_to_ranges(raw_yaw, self.ang_vel_z_range)

        raw_velocity = self.pos_command_b[:, :2] * self.cfg.velocity_control_stiffness
        vx, vy = raw_velocity[:, 0], raw_velocity[:, 1]
        min_x = torch.zeros_like(vx) if self.cfg.only_positive_lin_vel_x else -self.max_command_b[:, 0]
        if self.cfg.only_positive_lin_vel_x:
            max_forward = self.max_command_b[:, 0].clamp_min(0.0)
            self.vel_command_b[:, 0] = torch.minimum(vx.clamp_min(0.0), max_forward)
            self.vel_command_b[:, 1] = 0.0
        else:
            abs_vx, abs_vy = vx.abs(), vy.abs()
            scale_x = abs_vx.clamp(min=min_x, max=self.max_command_b[:, 0]) / (abs_vx + 1.0e-6)
            scale_y = abs_vy.clamp(min=-self.max_command_b[:, 1], max=self.max_command_b[:, 1]) / (abs_vy + 1.0e-6)
            scale = torch.where(abs_vx >= abs_vy, scale_x, scale_y)
            self.vel_command_b[:, :2] = raw_velocity * scale.unsqueeze(1)
        if signed_ids.numel() > 0:
            self.vel_command_b[signed_ids, :2] = signed_target_linear_velocity(
                self.signed_target_axis[signed_ids],
                self.signed_target_speed[signed_ids],
                distance[signed_ids],
                self.cfg.velocity_control_stiffness,
            )
        self.vel_command_b[:] *= (distance > self.cfg.target_dis_threshold).unsqueeze(-1)
        self.vel_command_b[:, :2] *= (
            torch.norm(self.vel_command_b[:, :2], dim=1) > self.cfg.lin_vel_threshold
        ).unsqueeze(-1)
        self.vel_command_b[:, 2] *= self.vel_command_b[:, 2].abs() > self.cfg.ang_vel_threshold
        random_ids = self.random_velocity_indices.nonzero(as_tuple=False).flatten()
        self.vel_command_b[random_ids] = torch.stack(
            (self.random_lin_vel_x[random_ids], self.random_lin_vel_y[random_ids], self.random_ang_vel_z[random_ids]),
            dim=1,
        )
        self.vel_command_b[self.is_standing_env] = 0.0

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis and not hasattr(self, "flat_patch_visualizer"):
            self.cfg.flat_patch_visualizer_cfg.markers["Goal"].radius = self.cfg.target_dis_threshold
            self.cfg.flat_patch_visualizer_cfg.markers["Patches"].radius = self.cfg.target_dis_threshold
            self.flat_patch_visualizer = VisualizationMarkers(self.cfg.flat_patch_visualizer_cfg)
            self.goal_vel_visualizer = VisualizationMarkers(self.cfg.goal_vel_visualizer_cfg)
            self.current_vel_visualizer = VisualizationMarkers(self.cfg.current_vel_visualizer_cfg)
        if hasattr(self, "flat_patch_visualizer"):
            for vis in (self.flat_patch_visualizer, self.goal_vel_visualizer, self.current_vel_visualizer):
                vis.set_visibility(debug_vis)

    def _debug_vis_callback(self, event):
        if not self.robot.is_initialized:
            return
        patches = self.valid_targets.reshape(-1, 3) if getattr(self.cfg, "patch_vis", True) else self.pos_command_w[:0]
        poses = torch.cat((self.pos_command_w, patches))
        indices = torch.cat((torch.zeros(self.num_envs, dtype=torch.int, device=self.device), torch.ones(len(patches), dtype=torch.int, device=self.device)))
        self.flat_patch_visualizer.visualize(poses, marker_indices=indices)
        base_pos = self.robot.data.root_pos_w.clone()
        base_pos[:, 2] += 0.5
        for vis, velocity in ((self.goal_vel_visualizer, self.command[:, :2]), (self.current_vel_visualizer, self.robot.data.root_lin_vel_b[:, :2])):
            scale = torch.tensor(vis.cfg.markers["arrow"].scale, device=self.device).repeat(self.num_envs, 1)
            scale[:, 0] *= torch.linalg.norm(velocity, dim=1) * 8.0
            zeros = torch.zeros(self.num_envs, device=self.device)
            quat = math_utils.quat_from_euler_xyz(zeros, zeros, torch.atan2(velocity[:, 1], velocity[:, 0]))
            vis.visualize(base_pos, math_utils.quat_mul(self.robot.data.root_quat_w, quat), scale)
