# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Reward terms for pure-PPO depth parkour."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np
import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import ManagerTermBase, ManagerTermBaseCfg, SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import euler_xyz_from_quat, quat_apply_inverse

from rl_training.tasks.manager_based.locomotion.depth.sensors.volume_points import grid3d_points_generator

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from rl_training.tasks.manager_based.locomotion.depth.sensors.volume_points import VolumePoints


def _body_names(asset, cfg: SceneEntityCfg) -> list[str]:
    if isinstance(cfg.body_ids, slice):
        return asset.body_names[cfg.body_ids]
    return asset.find_bodies(cfg.body_names, preserve_order=cfg.preserve_order)[1]


def _matching_body_ids(asset, body_names: list[str]) -> list[int]:
    return asset.find_bodies([re.escape(name) for name in body_names], preserve_order=True)[0]


def _normal_contact_forces(contact_sensor: ContactSensor, history: bool = False) -> torch.Tensor:
    """Read normal forces across Isaac Lab APIs without including tangential friction."""
    # Current Isaac Lab names its normal-only buffer ``net_forces_w``; RoboLab uses
    # the explicit ``net_normal_forces_w`` name. Prefer the latter when available.
    name = "net_normal_forces_w" if hasattr(contact_sensor.data, "net_normal_forces_w") else "net_forces_w"
    if history:
        name += "_history"
    return getattr(contact_sensor.data, name)


def track_lin_vel_xy_exp(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    error = torch.sum(torch.square(command[:, :2] - asset.data.root_lin_vel_b[:, :2]), dim=1)
    reward = torch.exp(-error / std**2)
    return reward * torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 1.0)


def track_ang_vel_z_exp(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    error = torch.square(command[:, 2] - asset.data.root_ang_vel_b[:, 2])
    reward = torch.exp(-error / std**2)
    return reward * torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 1.0)


def stand_still(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    joint_pos_weight: float = 0.6,
    joint_vel_weight: float = 0.05,
    body_vel_weight: float = 0.35,
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    joint_ids = asset_cfg.joint_ids
    command = env.command_manager.get_command(command_name)
    command_norm = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
    body_vel = torch.linalg.norm(asset.data.root_lin_vel_b[:, :2], dim=1) + torch.abs(
        asset.data.root_ang_vel_b[:, 2]
    )
    pos_error = torch.sum(
        torch.abs(asset.data.joint_pos[:, joint_ids] - asset.data.default_joint_pos[:, joint_ids]), dim=1
    )
    joint_vel = torch.sum(torch.abs(asset.data.joint_vel[:, joint_ids]), dim=1)
    penalty = joint_pos_weight * pos_error + joint_vel_weight * joint_vel + body_vel_weight * body_vel
    return torch.where(command_norm > 0.1, 0.0, penalty)


def hipz_deviation(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize positive left hip yaw and negative right hip yaw."""
    asset: Articulation = env.scene[asset_cfg.name]
    left_id = asset.joint_names.index("left_hip_z_joint")
    right_id = asset.joint_names.index("right_hip_z_joint")
    left = asset.data.joint_pos[:, left_id]
    right = asset.data.joint_pos[:, right_id]
    return left.clamp_min(0.0) + (-right).clamp_min(0.0)


class dof_err(ManagerTermBase):
    """AMP-equivalent joint error with optional per-joint coefficients cached at initialization."""

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._jerr_coeffs_vec = None
        asset_cfg = cfg.params["asset_cfg"]
        jerr_coeffs = cfg.params.get("jerr_coeffs")
        if jerr_coeffs is not None:
            asset: Articulation = env.scene[asset_cfg.name]
            joint_ids = asset_cfg.joint_ids
            if isinstance(joint_ids, slice):
                joint_names = asset.joint_names[joint_ids]
            else:
                joint_names = [asset.joint_names[index] for index in joint_ids]
            self._jerr_coeffs_vec = torch.tensor(
                [jerr_coeffs.get(name, 1.0) for name in joint_names],
                dtype=asset.data.joint_pos.dtype,
                device=env.device,
            )

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        jerr_coeffs: dict | None = None,
    ) -> torch.Tensor:
        asset: Articulation = env.scene[asset_cfg.name]
        joint_ids = asset_cfg.joint_ids
        angle = asset.data.joint_pos[:, joint_ids] - asset.data.default_joint_pos[:, joint_ids]
        if self._jerr_coeffs_vec is not None:
            angle = angle * self._jerr_coeffs_vec
        return torch.sum(torch.square(angle), dim=1)


def joint_deviation_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    scale: float = 1.0,
) -> torch.Tensor:
    """Penalize squared joint deviation from the default pose."""
    asset: Articulation = env.scene[asset_cfg.name]
    joint_ids = asset_cfg.joint_ids
    angle = asset.data.joint_pos[:, joint_ids] - asset.data.default_joint_pos[:, joint_ids]
    return torch.sum(torch.square(scale * angle), dim=1)


def link_close_y_gauss(
    env: ManagerBasedRLEnv,
    threshold: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    std: float = 0.1,
) -> torch.Tensor:
    """Penalize two links approaching each other along the heading-frame y axis."""
    asset: Articulation = env.scene[asset_cfg.name]
    left_xy = asset.data.body_pos_w[:, asset_cfg.body_ids[0], :2]
    right_xy = asset.data.body_pos_w[:, asset_cfg.body_ids[1], :2]
    heading_w = asset.data.heading_w
    cos_heading = torch.cos(heading_w)
    sin_heading = torch.sin(heading_w)
    left_y = -sin_heading * left_xy[:, 0] + cos_heading * left_xy[:, 1]
    right_y = -sin_heading * right_xy[:, 0] + cos_heading * right_xy[:, 1]
    distance_y = torch.abs(left_y - right_y)
    return 1.0 - torch.exp(-torch.clamp(threshold - distance_y, min=0.0) / std**2)


def orientation_gaussian(env: ManagerBasedRLEnv, decay: float = 0.02) -> torch.Tensor:
    """Reward upright root orientation with a Gaussian kernel."""
    asset: Articulation = env.scene["robot"]
    error = torch.sum(torch.square(asset.data.projected_gravity_b[:, :2]), dim=1)
    return torch.exp(-error / decay)


def orientation_exp_l1(
    env: ManagerBasedRLEnv, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward flat root orientation using an exponential L1 roll/pitch kernel."""
    asset: Articulation = env.scene[asset_cfg.name]
    roll, pitch, _ = euler_xyz_from_quat(asset.data.root_quat_w)
    orientation_error = torch.abs(roll) + torch.abs(pitch)
    return torch.exp(-orientation_error / std**2)


def ang_vel_xy_gaussian(env: ManagerBasedRLEnv, decay: float = 0.02) -> torch.Tensor:
    """Reward low root angular velocity about the body x and y axes."""
    asset: Articulation = env.scene["robot"]
    error = torch.sum(torch.square(asset.data.root_ang_vel_b[:, :2]), dim=1)
    return torch.exp(-error / decay)


def link_ang_vel_xy_l2(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize world-frame xy angular velocity of the selected links."""
    asset: Articulation = env.scene[asset_cfg.name]
    link_ang_vel_xy = asset.data.body_ang_vel_w[:, asset_cfg.body_ids, :2]
    return torch.sum(torch.square(link_ang_vel_xy), dim=(1, 2))


def heading_error(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    return torch.abs(env.command_manager.get_command(command_name)[:, 2])


def dont_wait(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    command_x = env.command_manager.get_command(command_name)[:, 0]
    velocity_x = asset.data.root_lin_vel_b[:, 0]
    stalled = (velocity_x < 0.15).float() + (velocity_x < 0.0).float() + (velocity_x < -0.15).float()
    return (command_x > 0.3).float() * stalled


def link_orientation(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    link_quat = asset.data.body_quat_w[:, asset_cfg.body_ids][:, 0]
    gravity_w = torch.nn.functional.normalize(asset.data.GRAVITY_VEC_W, dim=-1)
    projected_gravity = quat_apply_inverse(link_quat, gravity_w)
    return torch.sum(torch.square(projected_gravity[:, :2]), dim=1)


def feet_orientation_contact(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    gravity_w = torch.nn.functional.normalize(asset.data.GRAVITY_VEC_W, dim=-1)
    feet_quat = asset.data.body_quat_w[:, asset_cfg.body_ids]
    projected_gravity = quat_apply_inverse(
        feet_quat, gravity_w.unsqueeze(1).expand(-1, feet_quat.shape[1], -1)
    )
    contact_ids = _matching_body_ids(contact_sensor, _body_names(asset, asset_cfg))
    contact_history = _normal_contact_forces(contact_sensor, history=True)[:, :, contact_ids]
    in_contact = torch.max(torch.norm(contact_history, dim=-1), dim=1)[0] > 1.0
    tilt = torch.linalg.norm(projected_gravity[..., :2], dim=-1)
    return torch.sum(tilt * in_contact, dim=1)


def feet_at_plane(
    env: ManagerBasedRLEnv,
    contact_sensor_cfg: SceneEntityCfg,
    left_height_scanner_cfg: SceneEntityCfg,
    right_height_scanner_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    height_offset: float = 0.035,
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[contact_sensor_cfg.name]
    contact_ids = _matching_body_ids(contact_sensor, _body_names(asset, asset_cfg))
    contact_history = _normal_contact_forces(contact_sensor, history=True)[:, :, contact_ids]
    in_contact = torch.max(torch.norm(contact_history, dim=-1), dim=1)[0] > 1.0
    ground_heights = []
    for sensor_cfg in (left_height_scanner_cfg, right_height_scanner_cfg):
        sensor_data = env.scene[sensor_cfg.name].data.ray_hits_w[..., 2]
        ground_heights.append(torch.where(torch.isinf(sensor_data), 0.0, sensor_data))
    feet_height = asset.data.body_pos_w[:, asset_cfg.body_ids, 2]
    left_height = torch.clamp(
        feet_height[:, 0:1] - ground_heights[0] - height_offset, min=0.0, max=0.3
    )
    right_height = torch.clamp(
        feet_height[:, 1:2] - ground_heights[1] - height_offset, min=0.0, max=0.3
    )
    return torch.sum(left_height * in_contact[:, 0:1] + right_height * in_contact[:, 1:2], dim=-1)


class foot_support_quality(ManagerTermBase):
    """Penalize contacting feet whose scanned sole area lacks terrain support."""

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._terrain_coeff = torch.ones(env.num_envs, device=env.device)
        terrain = env.scene.terrain
        generator = terrain.cfg.terrain_generator
        if generator is None:
            return

        terrain_generator = getattr(terrain, "terrain_generator", None)
        grid = getattr(terrain_generator, "subterrain_index_grid", None)
        if grid is not None:
            sub_indices = np.asarray(grid[0], dtype=np.int32)
        else:
            proportions = np.array([sub_cfg.proportion for sub_cfg in generator.sub_terrains.values()])
            proportions /= proportions.sum()
            sub_indices = np.array([
                np.min(np.where(col / generator.num_cols + 0.001 < np.cumsum(proportions))[0])
                for col in range(generator.num_cols)
            ], dtype=np.int32)

        names = list(generator.sub_terrains)
        coeff_by_column = torch.ones(len(sub_indices), device=env.device)
        for name in cfg.params.get("gap_terrain_names", ("square_gaps",)):
            if name not in names:
                continue
            for column in np.where(sub_indices == names.index(name))[0]:
                coeff_by_column[column] = cfg.params.get("gap_coefficient", 2.5)
        for name in cfg.params.get("slope_terrain_names", ("hf_pyramid_slope_inv",)):
            if name not in names:
                continue
            for column in np.where(sub_indices == names.index(name))[0]:
                coeff_by_column[column] = 0.0
        self._terrain_coeff = coeff_by_column[terrain.terrain_types]

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        contact_sensor_cfg: SceneEntityCfg,
        left_height_scanner_cfg: SceneEntityCfg,
        right_height_scanner_cfg: SceneEntityCfg,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        height_offset: float = 0.035,
        support_threshold: float = 0.03,
        gap_terrain_names: tuple[str, ...] = ("square_gaps",),
        slope_terrain_names: tuple[str, ...] = ("hf_pyramid_slope_inv",),
        gap_coefficient: float = 2.5,
    ) -> torch.Tensor:
        asset: Articulation = env.scene[asset_cfg.name]
        contact_sensor: ContactSensor = env.scene.sensors[contact_sensor_cfg.name]
        forces = _normal_contact_forces(contact_sensor)[:, contact_sensor_cfg.body_ids]
        in_contact = torch.linalg.norm(forces, dim=-1) > contact_sensor.cfg.force_threshold

        ground_heights = torch.stack([
            env.scene[sensor_cfg.name].data.ray_hits_w[..., 2]
            for sensor_cfg in (left_height_scanner_cfg, right_height_scanner_cfg)
        ], dim=1)
        sole_heights = asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - height_offset
        height_error = sole_heights.unsqueeze(-1) - ground_heights
        supported = torch.isfinite(ground_heights) & (torch.abs(height_error) <= support_threshold)
        unsupported_proportion = 1.0 - supported.float().mean(dim=-1)
        penalty = torch.sum(unsupported_proportion * in_contact.float(), dim=1)
        return self._terrain_coeff * penalty


class feet_impact_vel(ManagerTermBase):
    """AMP-equivalent landing impact penalty without requiring AmpHelperManager."""

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        contact_sensor_cfg = cfg.params["contact_sensor_cfg"]
        asset: Articulation = env.scene["robot"]
        contact_sensor: ContactSensor = env.scene.sensors[contact_sensor_cfg.name]
        self._body_ids = _matching_body_ids(asset, _body_names(contact_sensor, contact_sensor_cfg))
        self._last_foot_velocities = torch.zeros(
            env.num_envs, len(self._body_ids), 3, dtype=asset.data.body_lin_vel_w.dtype, device=env.device
        )

    def reset(self, env_ids=None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self._last_foot_velocities[env_ids] = 0.0

    def __call__(self, env: ManagerBasedRLEnv, contact_sensor_cfg: SceneEntityCfg) -> torch.Tensor:
        asset: Articulation = env.scene["robot"]
        contact_sensor: ContactSensor = env.scene.sensors[contact_sensor_cfg.name]
        forces = _normal_contact_forces(contact_sensor)[:, contact_sensor_cfg.body_ids]
        contact = torch.linalg.norm(forces, dim=-1) > contact_sensor.cfg.force_threshold
        downward_vel = torch.clamp(self._last_foot_velocities[..., 2], max=0.0)
        penalty = torch.sum(contact.float() * torch.square(downward_vel), dim=1)
        self._last_foot_velocities.copy_(asset.data.body_lin_vel_w[:, self._body_ids])
        return penalty


def feet_soft_landing(
    env: ManagerBasedRLEnv,
    contact_sensor_cfg: SceneEntityCfg,
    height_threshold: float = 0.08,
) -> torch.Tensor:
    """Penalize downward foot velocity near the ground before contact."""
    asset: Articulation = env.scene["robot"]
    contact_sensor: ContactSensor = env.scene.sensors[contact_sensor_cfg.name]
    body_ids = _matching_body_ids(asset, _body_names(contact_sensor, contact_sensor_cfg))
    forces = _normal_contact_forces(contact_sensor)[:, contact_sensor_cfg.body_ids]
    contact = torch.linalg.norm(forces, dim=-1) > contact_sensor.cfg.force_threshold
    foot_pos_z = asset.data.body_pos_w[:, body_ids, 2]
    foot_vel_z = asset.data.body_lin_vel_w[:, body_ids, 2]
    downward_vel = torch.clamp(foot_vel_z, max=0.0)
    near_ground = (foot_pos_z < height_threshold) & (~contact)
    return torch.sum(near_ground.float() * torch.square(downward_vel), dim=1)


def feet_stumble(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = _normal_contact_forces(contact_sensor)[:, sensor_cfg.body_ids]
    forces_z = torch.abs(forces[..., 2])
    forces_xy = torch.linalg.norm(forces[..., :2], dim=-1)
    return torch.any(forces_xy > 4.0 * forces_z, dim=1).float()


def contact_slide(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ang_vel_penalty: bool = False,
    threshold: float = 0.1,
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: Articulation = env.scene[asset_cfg.name]
    contact_ids = _matching_body_ids(contact_sensor, _body_names(asset, asset_cfg))
    contact_history = _normal_contact_forces(contact_sensor, history=True)[:, :, contact_ids]
    contacts = torch.norm(contact_history, dim=-1).max(dim=1)[0] > threshold
    body_vel = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    penalty = torch.sum(torch.linalg.norm(body_vel, dim=-1) * contacts, dim=1)
    if ang_vel_penalty:
        body_ang_vel = asset.data.body_ang_vel_w[:, asset_cfg.body_ids, :2]
        penalty += torch.sum(torch.linalg.norm(body_ang_vel, dim=-1) * contacts, dim=1)
    return penalty


def feet_slide(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    threshold: float = 1.0,
) -> torch.Tensor:
    """Penalize foot xy linear speed and yaw angular speed during contact."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: Articulation = env.scene[asset_cfg.name]
    forces = _normal_contact_forces(contact_sensor)[:, sensor_cfg.body_ids]
    contacts = torch.linalg.norm(forces, dim=-1) > threshold
    foot_lin_vel_xy = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    foot_yaw_vel = asset.data.body_ang_vel_w[:, asset_cfg.body_ids, 2]
    penalty = torch.linalg.norm(foot_lin_vel_xy, dim=-1) + torch.abs(foot_yaw_vel)
    return torch.sum(penalty * contacts, dim=1)


def feet_air_time(
    env: ManagerBasedRLEnv,
    contact_sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Compute the fixed 0.36 s air-time error using only ContactSensor state."""
    contact_sensor: ContactSensor = env.scene.sensors[contact_sensor_cfg.name]
    # Float32 timestamps can exceed step_dt by a few microseconds after long episodes.
    # A 0.1 ms tolerance is much smaller than the 5 ms physics step and prevents missed contacts.
    first_contact = contact_sensor.compute_first_contact(env.step_dt, abs_tol=1.0e-4)[
        :, contact_sensor_cfg.body_ids
    ]
    last_air_time = contact_sensor.data.last_air_time[:, contact_sensor_cfg.body_ids]
    diff = torch.clamp(0.36 - last_air_time, min=0.0)
    return torch.sum(diff / 0.36 * first_contact, dim=1)


class feet_contact(ManagerTermBase):
    """AMP-equivalent single-support reward with a 0.2-second contact history."""

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        contact_sensor_cfg = cfg.params["contact_sensor_cfg"]
        history_length = max(1, round(0.2 / env.step_dt))
        self._contact_history = torch.zeros(
            env.num_envs,
            len(contact_sensor_cfg.body_ids),
            history_length,
            dtype=torch.bool,
            device=env.device,
        )

    def reset(self, env_ids=None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self._contact_history[env_ids] = False

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        contact_sensor_cfg: SceneEntityCfg,
        command_name: str,
    ) -> torch.Tensor:
        contact_sensor: ContactSensor = env.scene.sensors[contact_sensor_cfg.name]
        forces = _normal_contact_forces(contact_sensor)[:, contact_sensor_cfg.body_ids]
        contact = torch.linalg.norm(forces, dim=-1) > contact_sensor.cfg.force_threshold
        self._contact_history = torch.cat(
            (contact.unsqueeze(-1), self._contact_history[..., :-1]), dim=-1
        )

        single_contact_steps = torch.sum(self._contact_history, dim=1) == 1
        single_contact_ratio = single_contact_steps.float().mean(dim=1)
        single_contact = (single_contact_ratio >= 0.1).float()

        command = env.command_manager.get_command(command_name)
        zero_xy = torch.linalg.norm(command[:, :2], dim=1) <= 0.15
        zero_yaw = torch.abs(command[:, 2]) <= 0.15
        zero_command = torch.logical_and(zero_xy, zero_yaw)
        return torch.where(zero_command, torch.ones_like(single_contact), single_contact)


def volume_points_penetration(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, tolerance: float = 0.0
) -> torch.Tensor:
    volume_sensor: VolumePoints = env.scene.sensors[sensor_cfg.name]
    penetration = volume_sensor.data.penetration_offset.flatten(1, 2)
    penetration_depth = torch.linalg.norm(penetration, dim=-1)
    in_obstacle = penetration_depth > tolerance
    points_vel = volume_sensor.data.points_vel_w.flatten(1, 2)
    points_speed = torch.linalg.norm(points_vel, dim=-1)
    return torch.sum(in_obstacle * (points_speed + 1.0e-6) * penetration_depth, dim=-1)


def volume_points_penetration_feet(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    tolerance: float = 0.0,
    enable_terrain_foot_weights: bool = False,
    stairs_weight_min: float = 0.2,
    stairs_weight_max: float = 1.0,
) -> torch.Tensor:
    """Penalize sole penetration with a unified mid-foot-heavy weighting profile."""
    volume_sensor: VolumePoints = env.scene.sensors[sensor_cfg.name]
    penetration = volume_sensor.data.penetration_offset
    num_envs, num_bodies, num_points, _ = penetration.shape
    penetration_depth = torch.linalg.norm(penetration.flatten(1, 2), dim=-1)
    in_obstacle = penetration_depth > tolerance
    points_speed = torch.linalg.norm(volume_sensor.data.points_vel_w.flatten(1, 2), dim=-1)
    penalty = in_obstacle * (points_speed + 1.0e-6) * penetration_depth

    if enable_terrain_foot_weights:
        local_x = grid3d_points_generator(volume_sensor.cfg.points_generator).to(env.device)[:, 0]
        x_frac = ((local_x - local_x.min()) / (local_x.max() - local_x.min() + 1.0e-8)).clamp(0.0, 1.0)
        weights = stairs_weight_min + (stairs_weight_max - stairs_weight_min) * (
            1.0 - 2.0 * torch.abs(x_frac - 0.5)
        )
        penalty = (
            penalty.view(num_envs, num_bodies, num_points) * weights.view(1, 1, -1)
        ).flatten(1, 2)
    return torch.sum(penalty, dim=-1)


def dof_pos_limits(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize each joint outside its soft position limits, as in AMP."""
    asset: Articulation = env.scene[asset_cfg.name]
    joint_ids = asset_cfg.joint_ids
    soft_limits = asset.data.soft_joint_pos_limits[:, joint_ids]
    upper = (asset.data.joint_pos[:, joint_ids] > soft_limits[:, :, 1]).float()
    lower = (asset.data.joint_pos[:, joint_ids] < soft_limits[:, :, 0]).float()
    return torch.sum(upper + lower, dim=1)


def dof_vel_limits(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    soft_ratio: float = 0.8,
) -> torch.Tensor:
    """Penalize each joint whose speed exceeds its scaled soft limit."""
    asset: Articulation = env.scene[asset_cfg.name]
    joint_ids = asset_cfg.joint_ids
    violation = torch.abs(asset.data.joint_vel[:, joint_ids]) > (
        asset.data.soft_joint_vel_limits[:, joint_ids] * soft_ratio
    )
    return torch.sum(violation.float(), dim=1)


def dof_torque_limits(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    soft_ratio: float = 0.95,
) -> torch.Tensor:
    """Penalize each joint whose applied torque exceeds its scaled effort limit."""
    asset: Articulation = env.scene[asset_cfg.name]
    joint_ids = asset_cfg.joint_ids
    violation = torch.abs(asset.data.applied_torque[:, joint_ids]) > (
        asset.data.joint_effort_limits[:, joint_ids] * soft_ratio
    )
    return torch.sum(violation.float(), dim=1)


def dof_vel_l2(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize squared joint velocity normalized by each soft velocity limit."""
    asset: Articulation = env.scene[asset_cfg.name]
    joint_ids = asset_cfg.joint_ids
    velocity = asset.data.joint_vel[:, joint_ids]
    max_velocity = asset.data.soft_joint_vel_limits[:, joint_ids]
    return torch.sum(torch.square(velocity / (max_velocity + 1.0e-6)), dim=1)


def dof_torque_l2(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize squared applied torque normalized by each joint effort limit."""
    asset: Articulation = env.scene[asset_cfg.name]
    joint_ids = asset_cfg.joint_ids
    torque = asset.data.applied_torque[:, joint_ids]
    max_torque = asset.data.joint_effort_limits[:, joint_ids]
    return torch.sum(torch.square(torque / (max_torque + 1.0e-6)), dim=1)


def power(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize absolute mechanical power normalized by joint torque and velocity limits."""
    asset: Articulation = env.scene[asset_cfg.name]
    joint_ids = asset_cfg.joint_ids
    torque = asset.data.applied_torque[:, joint_ids]
    velocity = asset.data.joint_vel[:, joint_ids]
    max_torque = asset.data.joint_effort_limits[:, joint_ids]
    max_velocity = asset.data.soft_joint_vel_limits[:, joint_ids]
    normalized_power = torch.abs(torque * velocity) / (max_torque * max_velocity + 1.0e-6)
    return torch.sum(normalized_power, dim=1)


class smoothness_l2(ManagerTermBase):
    """Penalize second-order action changes without requiring AMP helper state."""

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._prev_prev_action = torch.zeros_like(env.action_manager.action)

    def reset(self, env_ids=None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self._prev_prev_action[env_ids] = 0.0

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        action = env.action_manager.action
        prev_action = env.action_manager.prev_action
        penalty = torch.sum(
            torch.square(action - 2.0 * prev_action + self._prev_prev_action), dim=1
        )
        self._prev_prev_action.copy_(prev_action)
        return penalty


def motors_power_square(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    normalize_by_stiffness: bool = True,
    normalize_by_num_joints: bool = False,
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    power_per_joint = asset.data.applied_torque * asset.data.joint_vel
    if normalize_by_stiffness:
        for actuator in asset.actuators.values():
            power_per_joint[:, actuator.joint_indices] /= actuator.stiffness
    power_per_joint = power_per_joint[:, asset_cfg.joint_ids]
    power = torch.sum(torch.square(power_per_joint), dim=-1)
    if normalize_by_num_joints:
        power /= power_per_joint.shape[-1]
    return power


def applied_torque_limits_by_ratio(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    limit_ratio: float = 0.8,
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    joint_ids = asset_cfg.joint_ids
    effort_limits = asset.data.joint_effort_limits[:, joint_ids]
    applied_torque = torch.abs(asset.data.applied_torque[:, joint_ids])
    excess = (applied_torque - effort_limits * limit_ratio).clip(min=0.0)
    return torch.sum(torch.square(excess), dim=-1)
