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
    smooth_transition_width: float = 0.0,
) -> torch.Tensor:
    """Retain 20% of the S10 posture penalty for turn and sideways commands.

    Reduce when either:
    1) |cmd_z| > ang_cmd_threshold and ||[cmd_x, cmd_y]|| < xy_norm_max
    2) |cmd_y| > y_cmd_threshold and ||[cmd_x, cmd_z]|| < xz_norm_max

    When ``smooth_transition_width > 0``, transitions continuously between 1.0 and 0.2
    across the command thresholds to avoid discontinuous reward cliffs.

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
    xy_norm = torch.linalg.norm(cmd[:, :2], dim=1)
    xz_norm = torch.linalg.norm(torch.stack((cmd[:, 0], cmd[:, 2]), dim=1), dim=1)

    if smooth_transition_width > 0.0:
        w = smooth_transition_width
        turn_primary = torch.clamp((torch.abs(cmd[:, 2]) - ang_cmd_threshold) / w, 0.0, 1.0)
        turn_ortho = torch.clamp((xy_norm_max - xy_norm) / max(0.5 * xy_norm_max, 1e-4), 0.0, 1.0)
        side_primary = torch.clamp((torch.abs(cmd[:, 1]) - y_cmd_threshold) / w, 0.0, 1.0)
        side_ortho = torch.clamp((xz_norm_max - xz_norm) / max(0.5 * xz_norm_max, 1e-4), 0.0, 1.0)
        reduction_alpha = torch.maximum(turn_primary * turn_ortho, side_primary * side_ortho)
        cmd_scale = 1.0 - 0.8 * reduction_alpha
        reward = reward * cmd_scale
    else:
        gate_turn = (torch.abs(cmd[:, 2]) > ang_cmd_threshold) & (xy_norm < xy_norm_max)
        gate_side = (torch.abs(cmd[:, 1]) > y_cmd_threshold) & (xz_norm < xz_norm_max)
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


def _smooth_band_window(
    mag: torch.Tensor,
    min_cmd: float,
    max_cmd: float,
    ramp_in: float = 0.030,
    fade_out: float = 0.08,
) -> torch.Tensor:
    """Smooth [0, 1] activation window for low-speed command magnitudes."""
    up = torch.clamp((mag - min_cmd) / max(ramp_in, 1e-4), 0.0, 1.0)
    down = torch.clamp((max_cmd - mag) / max(fade_out, 1e-4), 0.0, 1.0)
    return up * down


def track_lin_vel_xy_fine_exp(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    min_cmd: float = 0.02,
    max_cmd: float = 0.30,
    fade_width: float = 0.08,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Fine-grained exponential tracking reward focused on low planar velocity commands."""
    asset = env.scene[asset_cfg.name]
    cmd_xy = env.command_manager.get_command(command_name)[:, :2]
    cmd_norm = torch.linalg.norm(cmd_xy, dim=1)
    window = _smooth_band_window(cmd_norm, min_cmd=min_cmd, max_cmd=max_cmd, fade_out=fade_width)
    lin_vel_error = torch.sum(torch.square(cmd_xy - asset.data.root_lin_vel_b[:, :2]), dim=1)
    return torch.exp(-lin_vel_error / (std**2)) * window


def track_ang_vel_z_fine_exp(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    min_cmd: float = 0.02,
    max_cmd: float = 0.30,
    fade_width: float = 0.08,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Fine-grained exponential tracking reward focused on low yaw-rate commands."""
    asset = env.scene[asset_cfg.name]
    cmd_z = env.command_manager.get_command(command_name)[:, 2]
    cmd_abs = torch.abs(cmd_z)
    window = _smooth_band_window(cmd_abs, min_cmd=min_cmd, max_cmd=max_cmd, fade_out=fade_width)
    ang_vel_error = torch.square(cmd_z - asset.data.root_ang_vel_b[:, 2])
    return torch.exp(-ang_vel_error / (std**2)) * window


def low_speed_directional_progress(
    env: ManagerBasedRLEnv,
    command_name: str,
    min_cmd: float = 0.02,
    max_cmd: float = 0.25,
    fade_width: float = 0.05,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Encourage positive velocity progress aligned with low-speed commands to break stiction."""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)

    # Planar linear progress
    cmd_xy = cmd[:, :2]
    cmd_xy_norm = torch.linalg.norm(cmd_xy, dim=1)
    win_xy = _smooth_band_window(cmd_xy_norm, min_cmd=min_cmd, max_cmd=max_cmd, fade_out=fade_width)
    denom_xy = torch.clamp(torch.square(cmd_xy_norm), min=1e-6)
    ratio_xy = torch.sum(asset.data.root_lin_vel_b[:, :2] * cmd_xy, dim=1) / denom_xy
    prog_xy = torch.clamp(ratio_xy, -0.5, 1.2) * win_xy

    # Yaw angular progress
    cmd_z = cmd[:, 2]
    cmd_z_abs = torch.abs(cmd_z)
    win_z = _smooth_band_window(cmd_z_abs, min_cmd=min_cmd, max_cmd=max_cmd, fade_out=fade_width)
    denom_z = torch.clamp(torch.square(cmd_z), min=1e-6)
    ratio_z = (asset.data.root_ang_vel_b[:, 2] * cmd_z) / denom_z
    prog_z = torch.clamp(ratio_z, -0.5, 1.2) * win_z

    return prog_xy + prog_z


def zero_cmd_wheel_vel_l2(
    env: ManagerBasedRLEnv,
    command_name: str,
    command_threshold: float = 0.02,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize wheel spinning only when all commanded velocity components are near zero."""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    cmd_norm = torch.linalg.norm(cmd[:, :2], dim=1) + torch.abs(cmd[:, 2])
    wheel_vel_l2 = torch.sum(torch.square(asset.data.joint_vel[:, asset_cfg.joint_ids]), dim=1)
    return wheel_vel_l2 * (cmd_norm < command_threshold).float()


def low_speed_cross_axis_penalty(
    env: ManagerBasedRLEnv,
    command_name: str,
    min_cmd: float = 0.02,
    max_cmd: float = 0.20,
    lin_std: float = 0.035,
    ang_std: float = 0.025,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize unintended orthogonal velocity/yaw coupling during pure single-axis low-speed commands."""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    lin_vel = asset.data.root_lin_vel_b[:, :2]
    ang_vel_z = asset.data.root_ang_vel_b[:, 2]

    eps = 1e-3
    ax, ay, az = torch.abs(cmd[:, 0]), torch.abs(cmd[:, 1]), torch.abs(cmd[:, 2])
    pure_x = (ax >= min_cmd) & (ax <= max_cmd) & (ay < eps) & (az < eps)
    pure_y = (ay >= min_cmd) & (ay <= max_cmd) & (ax < eps) & (az < eps)
    pure_z = (az >= min_cmd) & (az <= max_cmd) & (ax < eps) & (ay < eps)

    pen_x = (1.0 - torch.exp(-((lin_vel[:, 1] / lin_std) ** 2 + (ang_vel_z / ang_std) ** 2))) * pure_x.float()
    pen_y = (1.0 - torch.exp(-((lin_vel[:, 0] / lin_std) ** 2 + (ang_vel_z / ang_std) ** 2))) * pure_y.float()
    pen_z = (1.0 - torch.exp(-((lin_vel[:, 0] / lin_std) ** 2 + (lin_vel[:, 1] / lin_std) ** 2))) * pure_z.float()
    return pen_x + pen_y + pen_z
