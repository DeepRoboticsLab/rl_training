# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor, RayCaster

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
    std: float = 0.06,
    min_cmd: float = 0.02,
    envelope_std: float = 0.25,
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Zero-baseline-subtracted fine Gaussian tracking reward for low-speed xy commands.

    By subtracting the standstill score exp(-||cmd||^2 / std^2) and normalizing to [0, 1],
    standing completely still yields strictly 0.0 reward while matching the low-speed
    target yields 1.0, eliminating the standstill local optimum.
    """
    asset = env.scene[asset_cfg.name]
    cmd_xy = env.command_manager.get_command(command_name)[:, :2]
    vel_xy = asset.data.root_lin_vel_b[:, :2]
    cmd_sq = torch.sum(torch.square(cmd_xy), dim=1)
    cmd_norm = torch.sqrt(cmd_sq + 1e-12)
    active = (cmd_norm >= min_cmd).float()

    envelope = torch.exp(-cmd_sq / (envelope_std**2))
    err_sq = torch.sum(torch.square(cmd_xy - vel_xy), dim=1)
    score = torch.exp(-err_sq / (std**2))
    standstill_score = torch.exp(-cmd_sq / (std**2))
    norm_gain = torch.clamp((score - standstill_score) / torch.clamp(1.0 - standstill_score, min=1e-3), min=0.0, max=1.0)
    return active * envelope * norm_gain


def track_ang_vel_z_fine_exp(
    env: ManagerBasedRLEnv,
    std: float = 0.06,
    min_cmd: float = 0.02,
    envelope_std: float = 0.25,
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Zero-baseline-subtracted fine Gaussian tracking reward for low-speed yaw commands."""
    asset = env.scene[asset_cfg.name]
    cmd_z = env.command_manager.get_command(command_name)[:, 2]
    vel_z = asset.data.root_ang_vel_b[:, 2]
    cmd_sq = torch.square(cmd_z)
    active = (torch.abs(cmd_z) >= min_cmd).float()

    envelope = torch.exp(-cmd_sq / (envelope_std**2))
    err_sq = torch.square(cmd_z - vel_z)
    score = torch.exp(-err_sq / (std**2))
    standstill_score = torch.exp(-cmd_sq / (std**2))
    norm_gain = torch.clamp((score - standstill_score) / torch.clamp(1.0 - standstill_score, min=1e-3), min=0.0, max=1.0)
    return active * envelope * norm_gain


def low_speed_direction_progress(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    min_cmd: float = 0.02,
    max_cmd: float = 0.25,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Bounded [0, 1] signed velocity progress reward along commanded low-speed axis.

    Strictly bounded in [0, 1] (zero when stalled or reversed, 1.0 at target speed,
    smoothly tapered on overshoot) so high-to-low command resampling transients can
    never trigger unbounded penalties.
    """
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    vel_xy = asset.data.root_lin_vel_b[:, :2]
    vel_z = asset.data.root_ang_vel_b[:, 2]

    lin_norm = torch.linalg.norm(cmd[:, :2], dim=1)
    ang_abs = torch.abs(cmd[:, 2])

    lin_mask = (lin_norm >= min_cmd) & (lin_norm <= max_cmd)
    safe_lin = torch.clamp(lin_norm, min=1e-4)
    dir_xy = cmd[:, :2] / safe_lin.unsqueeze(1)
    proj_lin = torch.sum(vel_xy * dir_xy, dim=1) / safe_lin
    lin_prog = torch.clamp(proj_lin, min=0.0, max=1.0) * torch.exp(
        -torch.square(torch.clamp(proj_lin - 1.05, min=0.0))
    )

    ang_mask = (ang_abs >= min_cmd) & (ang_abs <= max_cmd)
    safe_ang = torch.clamp(ang_abs, min=1e-4)
    proj_ang = (vel_z * torch.sign(cmd[:, 2])) / safe_ang
    ang_prog = torch.clamp(proj_ang, min=0.0, max=1.0) * torch.exp(
        -torch.square(torch.clamp(proj_ang - 1.05, min=0.0))
    )

    return lin_prog * lin_mask.float() + ang_prog * ang_mask.float()


def low_speed_orth_drift_penalty(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    min_cmd: float = 0.02,
    max_cmd: float = 0.40,
    scale_std: float = 0.045,
    ema_alpha: float = 0.035,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Bounded [0, 1] penalty on sustained (0.6s EMA) orthogonal & yaw drift during single-axis motion.

    Using an EMA of body velocity filters out benign zero-mean 2 Hz footstep oscillations so
    straight stepping pays ~0.0 penalty, while sustained heading drift (e.g. spinning during
    pure vy=0.05 or vy=0.30) receives a clean continuous straightening gradient.
    """
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    vel_xy_raw = asset.data.root_lin_vel_b[:, :2].detach()
    vel_z_raw = asset.data.root_ang_vel_b[:, 2].detach()

    cache_key = "_s10_vel_ema_buf"
    vel_3 = torch.cat([vel_xy_raw, vel_z_raw.unsqueeze(1)], dim=1)
    if not hasattr(env, cache_key):
        setattr(env, cache_key, vel_3.clone())
    vel_ema = getattr(env, cache_key)
    reset_mask = env.episode_length_buf <= 1
    if reset_mask.any():
        vel_ema[reset_mask] = vel_3[reset_mask]
    vel_ema.mul_(1.0 - ema_alpha).add_(vel_3, alpha=ema_alpha)

    vel_xy = vel_ema[:, :2]
    vel_z = vel_ema[:, 2]

    lin_norm = torch.linalg.norm(cmd[:, :2], dim=1)
    ang_abs = torch.abs(cmd[:, 2])

    pure_lin = (lin_norm >= min_cmd) & (lin_norm <= max_cmd) & (ang_abs < min_cmd)
    safe_lin = torch.clamp(lin_norm, min=1e-4)
    dir_xy = cmd[:, :2] / safe_lin.unsqueeze(1)
    orth_xy = vel_xy - torch.sum(vel_xy * dir_xy, dim=1, keepdim=True) * dir_xy
    # Strongly penalize sustained mean yaw coupling & orthogonal drift during pure X/Y motion
    orth_lin_sq = 1.5 * torch.sum(torch.square(orth_xy), dim=1) + 4.0 * torch.square(vel_z)
    pen_lin = 1.0 - torch.exp(-orth_lin_sq / (scale_std**2))

    pure_ang = (ang_abs >= min_cmd) & (ang_abs <= max_cmd) & (lin_norm < min_cmd)
    orth_ang_sq = 1.5 * torch.sum(torch.square(vel_xy), dim=1)
    pen_ang = 1.0 - torch.exp(-orth_ang_sq / (scale_std**2))

    return pen_lin * pure_lin.float() + pen_ang * pure_ang.float()


def low_speed_straight_bonus(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    min_cmd: float = 0.02,
    max_cmd: float = 0.40,
    scale_std: float = 0.045,
    ema_alpha: float = 0.035,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Strictly non-negative [0, 1] bonus for straight, low-drift single-axis motion.

    Multiplies signed directional progress by exp(-ema_drift^2 / scale_std^2), so standing
    still yields 0.0, crooked stepping keeps full base tracking reward (never creating a
    standstill trap), and straight stepping earns a large positive bonus.
    """
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    vel_xy_raw = asset.data.root_lin_vel_b[:, :2].detach()
    vel_z_raw = asset.data.root_ang_vel_b[:, 2].detach()

    cache_key = "_s10_vel_ema_straight_buf"
    vel_3 = torch.cat([vel_xy_raw, vel_z_raw.unsqueeze(1)], dim=1)
    if not hasattr(env, cache_key):
        setattr(env, cache_key, vel_3.clone())
    vel_ema = getattr(env, cache_key)
    reset_mask = env.episode_length_buf <= 1
    if reset_mask.any():
        vel_ema[reset_mask] = vel_3[reset_mask]
    vel_ema.mul_(1.0 - ema_alpha).add_(vel_3, alpha=ema_alpha)

    vel_xy_ema = vel_ema[:, :2]
    vel_z_ema = vel_ema[:, 2]

    lin_norm = torch.linalg.norm(cmd[:, :2], dim=1)
    ang_abs = torch.abs(cmd[:, 2])

    pure_lin = (lin_norm >= min_cmd) & (lin_norm <= max_cmd) & (ang_abs < min_cmd)
    safe_lin = torch.clamp(lin_norm, min=1e-4)
    dir_xy = cmd[:, :2] / safe_lin.unsqueeze(1)
    proj_lin = torch.clamp(torch.sum(vel_xy_ema * dir_xy, dim=1) / safe_lin, min=0.0, max=1.0)
    orth_xy = vel_xy_ema - torch.sum(vel_xy_ema * dir_xy, dim=1, keepdim=True) * dir_xy
    drift_lin_sq = 1.5 * torch.sum(torch.square(orth_xy), dim=1) + 4.0 * torch.square(vel_z_ema)
    bonus_lin = proj_lin * torch.exp(-drift_lin_sq / (scale_std**2))

    pure_ang = (ang_abs >= min_cmd) & (ang_abs <= max_cmd) & (lin_norm < min_cmd)
    safe_ang = torch.clamp(ang_abs, min=1e-4)
    proj_ang = torch.clamp((vel_z_ema * torch.sign(cmd[:, 2])) / safe_ang, min=0.0, max=1.0)
    drift_ang_sq = 1.5 * torch.sum(torch.square(vel_xy_ema), dim=1)
    bonus_ang = proj_ang * torch.exp(-drift_ang_sq / (scale_std**2))

    return bonus_lin * pure_lin.float() + bonus_ang * pure_ang.float()


def zero_cmd_vel_penalty(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    command_threshold: float = 0.015,
    scale_std: float = 0.05,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Bounded [0, 1] penalty on residual base velocity strictly when command is near zero."""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    is_zero = torch.linalg.norm(cmd, dim=1) < command_threshold
    vel_sq = torch.sum(torch.square(asset.data.root_lin_vel_b[:, :2]), dim=1) + torch.square(
        asset.data.root_ang_vel_b[:, 2]
    )
    return (1.0 - torch.exp(-vel_sq / (scale_std**2))) * is_zero.float()


def low_speed_lateral_yaw_step_assist(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
    group_a_body_names: tuple[str, ...] = ("fl_wheel", "hr_wheel"),
    group_b_body_names: tuple[str, ...] = ("fr_wheel", "hl_wheel"),
    min_cmd: float = 0.02,
    max_cmd_y: float = 0.22,
    max_cmd_z: float = 0.48,
    max_air_time: float = 0.28,
) -> torch.Tensor:
    """Unhackable diagonal stepping-gait reward for pure low-speed lateral (Y) and Yaw commands.

    Strictly returns 0.0 when all four wheels stay grounded (preventing static-lean reward
    hacking) and tapers to 0.0 if a foot hovers longer than ``max_air_time``. Rewards:
      1) Genuine alternating diagonal swing (one diagonal pair airborne >15ms while the
         opposite pair supports the body), and
      2) Clean touchdown impulses ``first_contact * clamp(last_air_time - 0.04, 0, 0.22)``.
    """
    cache_key = "_s10_low_speed_step_assist_cache"
    if not hasattr(env, cache_key):
        sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
        ids_a = [sensor.find_bodies(n)[0][0] for n in group_a_body_names]
        ids_b = [sensor.find_bodies(n)[0][0] for n in group_b_body_names]
        setattr(env, cache_key, (ids_a, ids_b))
    ids_a, ids_b = getattr(env, cache_key)
    all_ids = ids_a + ids_b

    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    abs_x = torch.abs(cmd[:, 0])
    abs_y = torch.abs(cmd[:, 1])
    abs_z = torch.abs(cmd[:, 2])

    # Active ONLY for pure low-speed lateral Y or pure low/mid-speed Yaw (never X rolling or zero)
    pure_y = (abs_y >= min_cmd) & (abs_y <= max_cmd_y) & (abs_x < min_cmd) & (abs_z < min_cmd)
    pure_yaw = (abs_z >= min_cmd) & (abs_z <= max_cmd_z) & (abs_x < min_cmd) & (abs_y < min_cmd)
    active = (pure_y | pure_yaw).float()

    air_t = contact_sensor.data.current_air_time
    cnt_t = contact_sensor.data.current_contact_time
    a_air = (air_t[:, ids_a] > 0.015).all(dim=1)
    b_air = (air_t[:, ids_b] > 0.015).all(dim=1)
    a_gnd = (cnt_t[:, ids_a] > 0.0).all(dim=1)
    b_gnd = (cnt_t[:, ids_b] > 0.0).all(dim=1)

    max_air = air_t[:, all_ids].max(dim=1).values
    anti_hover = torch.exp(-torch.square(torch.clamp(max_air - max_air_time, min=0.0)) / (0.08**2))
    diag_swing = ((a_air & b_gnd) | (b_air & a_gnd)).float() * anti_hover

    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, all_ids].float()
    last_air = contact_sensor.data.last_air_time[:, all_ids]
    touchdown = (first_contact * torch.clamp(last_air - 0.04, min=0.0, max=0.22)).sum(dim=1)

    return active * (0.65 * diag_swing + 3.5 * touchdown)


def joint_torque_balance_l4(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    torque_scale: float = 10.0,
) -> torch.Tensor:
    """L4 per-joint torque penalty to suppress localized single-joint thermal hotspots."""
    asset = env.scene[asset_cfg.name]
    tau = asset.data.applied_torque[:, asset_cfg.joint_ids]
    normed = torch.clamp(torch.abs(tau) / torque_scale, max=3.0)
    return torch.sum(torch.pow(normed, 4), dim=1)


def joint_torque_hinge_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    torque_threshold: float = 9.0,
) -> torch.Tensor:
    """Deadzone quadratic torque-ceiling penalty: strictly 0 below ``torque_threshold``."""
    asset = env.scene[asset_cfg.name]
    tau = asset.data.applied_torque[:, asset_cfg.joint_ids]
    excess = torch.clamp(torch.abs(tau) - torque_threshold, min=0.0, max=15.0)
    return torch.sum(torch.square(excess), dim=1)


def joint_torque_thermal_hinge(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    command_name: str = "base_velocity",
    torque_threshold: float = 9.5,
    ema_alpha: float = 0.05,
    exempt_pure_y_max: float = 0.22,
) -> torch.Tensor:
    """Physics-faithful thermal RMS hinge penalty using a 0.4s EMA of applied torque^2.

    Brief 40ms footstep touchdown impulses keep sqrt(EMA(tau^2)) <= torque_threshold and pay
    strictly 0.0 penalty, whereas sustained DC static-twist hotspots (e.g. 17 Nm hipx on
    yaw_0.05 or 18 Nm on y_0.30) exceed torque_threshold and are smoothly eliminated.
    Optionally exempts low-speed pure lateral commands (|cmd_y| <= exempt_pure_y_max) so
    rough-terrain lateral stepping is never choked.
    """
    asset = env.scene[asset_cfg.name]
    tau = asset.data.applied_torque[:, asset_cfg.joint_ids]
    tau_sq = torch.square(tau).detach()
    cache_key = f"_s10_tau_sq_ema_{id(asset_cfg)}"
    if not hasattr(env, cache_key):
        setattr(env, cache_key, tau_sq.clone())
    ema = getattr(env, cache_key)
    reset_mask = env.episode_length_buf <= 1
    if reset_mask.any():
        ema[reset_mask] = tau_sq[reset_mask]
    ema.mul_(1.0 - ema_alpha).add_(tau_sq, alpha=ema_alpha)
    tau_rms_ema = torch.sqrt(ema + 1e-6)
    excess = torch.clamp(tau_rms_ema - torque_threshold, min=0.0, max=15.0)
    pen = torch.sum(torch.square(excess), dim=1)
    if exempt_pure_y_max > 0.0:
        cmd = env.command_manager.get_command(command_name)
        pure_y_low = (
            (torch.abs(cmd[:, 1]) >= 0.02)
            & (torch.abs(cmd[:, 1]) <= exempt_pure_y_max)
            & (torch.abs(cmd[:, 0]) < 0.02)
            & (torch.abs(cmd[:, 2]) < 0.02)
        )
        pen = pen * (~pure_y_low).float()
    return pen

