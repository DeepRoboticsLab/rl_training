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


def track_lin_vel_xy_fine_exp(
    env: ManagerBasedRLEnv,
    std: float = 0.035,
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """High-resolution linear velocity tracking kernel for low-speed precision (e.g., 0.05 m/s)."""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, :2]
    err_sq = torch.sum(torch.square(cmd - asset.data.root_lin_vel_b[:, :2]), dim=1)
    return torch.exp(-err_sq / (std ** 2))


def track_ang_vel_z_fine_exp(
    env: ManagerBasedRLEnv,
    std: float = 0.035,
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """High-resolution yaw angular velocity tracking kernel for low-speed precision (e.g., 0.05 rad/s)."""
    asset = env.scene[asset_cfg.name]
    cmd_z = env.command_manager.get_command(command_name)[:, 2]
    err_sq = torch.square(cmd_z - asset.data.root_ang_vel_b[:, 2])
    return torch.exp(-err_sq / (std ** 2))


def yaw_drift_penalty_no_yaw_cmd(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ang_cmd_threshold: float = 0.005,
) -> torch.Tensor:
    """Strictly penalize yaw drift whenever angular yaw command is zero (critical on vy=0.05 m/s)."""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    wz = asset.data.root_ang_vel_b[:, 2]
    gate = (torch.abs(cmd[:, 2]) < ang_cmd_threshold).float()
    return (torch.square(wz) + 0.25 * torch.abs(wz)) * gate


def lateral_wheel_slip_penalty(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    y_cmd_threshold: float = 0.02,
    ang_cmd_threshold: float = 0.02,
    slip_deadzone: float = 0.005,
) -> torch.Tensor:
    """Penalize contact lateral wheel scrubbing during low/normal-speed lateral or yaw commands."""
    from isaaclab.sensors import ContactSensor
    import isaaclab.utils.math as math_utils

    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    need_step = (torch.abs(cmd[:, 1]) >= y_cmd_threshold) | (
        (torch.abs(cmd[:, 2]) >= ang_cmd_threshold) & (torch.abs(cmd[:, 0]) < 0.15)
    )

    contacts = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    foot_vel_w = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :]
    lat_slip = torch.zeros(env.num_envs, len(asset_cfg.body_ids), device=env.device)
    for i in range(len(asset_cfg.body_ids)):
        v_b = math_utils.quat_apply_inverse(asset.data.root_quat_w, foot_vel_w[:, i, :])
        lat_slip[:, i] = torch.clamp(torch.abs(v_b[:, 1]) - slip_deadzone, min=0.0)
    return torch.sum(lat_slip * contacts.float(), dim=1) * need_step.float()


def diagonal_step_clearance_reward(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    group_a_body_names: list[str],
    group_b_body_names: list[str],
    target_clearance: float = 0.04,
    y_cmd_threshold: float = 0.02,
    ang_cmd_threshold: float = 0.02,
) -> torch.Tensor:
    """Reward alternating diagonal wheel-lift clearance (>= 3-4 cm) for both lateral (vy) and pure yaw (wz) commands."""
    cache_key = "_diag_step_clearance_cache"
    if not hasattr(env, cache_key):
        _sensor = env.scene.sensors[sensor_cfg.name]
        _asset = env.scene[asset_cfg.name]
        setattr(env, cache_key, {
            "a_s": [_sensor.find_bodies(n)[0][0] for n in group_a_body_names],
            "b_s": [_sensor.find_bodies(n)[0][0] for n in group_b_body_names],
            "a_b": [_asset.find_bodies(n)[0][0] for n in group_a_body_names],
            "b_b": [_asset.find_bodies(n)[0][0] for n in group_b_body_names],
        })
    c = getattr(env, cache_key)
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    need_step = (torch.abs(cmd[:, 1]) >= y_cmd_threshold) | (
        (torch.abs(cmd[:, 2]) >= ang_cmd_threshold) & (torch.abs(cmd[:, 0]) < 0.15)
    )

    ct = contact_sensor.data.current_contact_time
    a_c = ct[:, c["a_s"]] > 0.0
    b_c = ct[:, c["b_s"]] > 0.0
    z_a = asset.data.body_pos_w[:, c["a_b"], 2]
    z_b = asset.data.body_pos_w[:, c["b_b"], 2]

    a_stance_b_air = a_c.all(dim=1) & (~b_c).all(dim=1)
    b_stance_a_air = b_c.all(dim=1) & (~a_c).all(dim=1)
    clr_b = torch.clamp((z_b.min(dim=1)[0] - z_a.mean(dim=1)) / target_clearance, 0.0, 1.0)
    clr_a = torch.clamp((z_a.min(dim=1)[0] - z_b.mean(dim=1)) / target_clearance, 0.0, 1.0)
    score = torch.maximum(a_stance_b_air.float() * clr_b, b_stance_a_air.float() * clr_a)
    return score * need_step.float()
