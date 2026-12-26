# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCaster

from rl_training.tasks.manager_based.locomotion.velocity.mdp.rewards import joint_pos_penalty


def joint_pos_penalty_turn_side(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    stand_still_scale: float,
    velocity_threshold: float,
    command_threshold: float,
    ang_cmd_threshold: float = 0.1,
    y_cmd_threshold: float = 0.1,
    xy_norm_max: float = 0.1,
    xz_norm_max: float = 0.1,
    sensor_cfg: SceneEntityCfg | None = None,
    terrain_height_threshold: float = 0.05,
    high_terrain_penalty_scale: float = 0.5,
) -> torch.Tensor:
    """Retain 20% of the S10 posture penalty for turn and sideways commands.

    Reduce when either:
    1) |cmd_z| > ang_cmd_threshold and ||[cmd_x, cmd_y]|| < xy_norm_max
    2) |cmd_y| > y_cmd_threshold and ||[cmd_x, cmd_z]|| < xz_norm_max

    If ``sensor_cfg`` is provided, reduce the penalty on high terrain (e.g. stairs)
    so hip-y/knee joints can deviate more from default posture.
    """
    reward = joint_pos_penalty(
        env=env,
        command_name=command_name,
        asset_cfg=asset_cfg,
        stand_still_scale=stand_still_scale,
        velocity_threshold=velocity_threshold,
        command_threshold=command_threshold,
    )

    cmd = env.command_manager.get_command(command_name)
    gate_turn = (torch.abs(cmd[:, 2]) > ang_cmd_threshold) & (torch.linalg.norm(cmd[:, :2], dim=1) < xy_norm_max)
    gate_side = (torch.abs(cmd[:, 1]) > y_cmd_threshold) & (
        torch.linalg.norm(torch.stack((cmd[:, 0], cmd[:, 2]), dim=1), dim=1) < xz_norm_max
    )
    reduced_gate = gate_turn | gate_side
    reward = reward * (~reduced_gate).float() + reward * (reduced_gate).float() * 0.2

    if sensor_cfg is not None:
        height_sensor: RayCaster = env.scene[sensor_cfg.name]
        ray_hits = height_sensor.data.ray_hits_w[..., 2]
        valid_hits = torch.isfinite(ray_hits) & (torch.abs(ray_hits) <= 1e6)
        valid_count = torch.sum(valid_hits, dim=1)
        safe_hits = torch.where(valid_hits, ray_hits, torch.zeros_like(ray_hits))
        terrain_height = torch.sum(safe_hits, dim=1) / torch.clamp(valid_count, min=1)
        terrain_height = terrain_height - env.scene.env_origins[:, 2]
        high_terrain = (terrain_height > terrain_height_threshold) & (valid_count > 0)
        scale = torch.where(
            high_terrain,
            torch.full_like(reward, high_terrain_penalty_scale),
            torch.ones_like(reward),
        )
        reward = reward * scale

    return reward


def track_lin_vel_xy_low_speed(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    max_cmd_norm: float = 0.20,
    min_cmd_norm: float = 0.01,
    rel_sigma: float = 0.45,
) -> torch.Tensor:
    """Non-vanishing linear + fine Gaussian tracking reward active in the low-speed regime.

    Provides a strong monotonic gradient right at v = 0 (breaking the wheel/leg stiction
    deadband) and sharp precision locking around exact +-0.05 m/s single-axis commands.
    """
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    lin_vel = asset.data.root_lin_vel_b[:, :2]
    cmd_xy = cmd[:, :2]
    cmd_norm = torch.linalg.norm(cmd_xy, dim=1)
    is_low = (cmd_norm >= min_cmd_norm) & (cmd_norm <= max_cmd_norm)

    mag = torch.clamp(cmd_norm, min=0.02)
    rel_err = torch.linalg.norm(lin_vel - cmd_xy, dim=1) / mag
    r_lin = 1.0 - torch.clamp(rel_err, max=2.0)
    r_gauss = torch.exp(-torch.square(rel_err / rel_sigma))
    return torch.where(is_low, 0.5 * (r_lin + r_gauss), torch.zeros_like(cmd_norm))


def track_ang_vel_z_low_speed(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    max_cmd_ang: float = 0.20,
    min_cmd_ang: float = 0.01,
    rel_sigma: float = 0.45,
) -> torch.Tensor:
    """Non-vanishing linear + fine Gaussian yaw-rate tracking for low-speed rotation (+-0.05 rad/s)."""
    asset = env.scene[asset_cfg.name]
    cmd_z = env.command_manager.get_command(command_name)[:, 2]
    ang_z = asset.data.root_ang_vel_b[:, 2]
    cmd_abs = torch.abs(cmd_z)
    is_low = (cmd_abs >= min_cmd_ang) & (cmd_abs <= max_cmd_ang)

    mag = torch.clamp(cmd_abs, min=0.02)
    rel_err = torch.abs(ang_z - cmd_z) / mag
    r_lin = 1.0 - torch.clamp(rel_err, max=2.0)
    r_gauss = torch.exp(-torch.square(rel_err / rel_sigma))
    return torch.where(is_low, 0.5 * (r_lin + r_gauss), torch.zeros_like(cmd_abs))


def cross_axis_decoupling_l2(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    axis_zero_threshold: float = 0.005,
    yaw_weight: float = 2.0,
) -> torch.Tensor:
    """Penalize unintended motion on non-commanded axes during single-axis or zero commands.

    Specifically suppresses parasitic yaw drift during pure lateral (+-0.05 m/s) motion
    and unintended xy translation during pure yaw (+-0.05 rad/s) rotation.
    """
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    vx = asset.data.root_lin_vel_b[:, 0]
    vy = asset.data.root_lin_vel_b[:, 1]
    wz = asset.data.root_ang_vel_b[:, 2]

    zero_x = (torch.abs(cmd[:, 0]) < axis_zero_threshold).float()
    zero_y = (torch.abs(cmd[:, 1]) < axis_zero_threshold).float()
    zero_z = (torch.abs(cmd[:, 2]) < axis_zero_threshold).float()

    return zero_x * torch.square(vx) + zero_y * torch.square(vy) + yaw_weight * zero_z * torch.square(wz)


def zero_cmd_wheel_brake_l2(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    command_threshold: float = 0.015,
) -> torch.Tensor:
    """Penalize wheel spinning when total velocity command is zero (prevents idle drift)."""
    asset = env.scene[asset_cfg.name]
    cmd_norm = torch.linalg.norm(env.command_manager.get_command(command_name), dim=1)
    is_zero = (cmd_norm < command_threshold).float()
    wheel_vel = asset.data.joint_vel[:, asset_cfg.joint_ids]
    return is_zero * torch.sum(torch.square(wheel_vel), dim=1)
