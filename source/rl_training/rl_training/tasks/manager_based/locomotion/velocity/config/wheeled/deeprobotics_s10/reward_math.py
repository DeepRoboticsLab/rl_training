# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""Pure-PyTorch reward and thermal-proxy math for S10 low-speed locomotion.

Kept free of IsaacLab / Omniverse imports so every formula and stateful tracker
can be unit-tested directly on CPU without launching SimulationApp.
"""

from __future__ import annotations

import math

import torch


def compute_stand_still_all_axes_penalty(
    joint_pos: torch.Tensor,
    default_joint_pos: torch.Tensor,
    cmd: torch.Tensor,
    command_threshold: float = 0.02,
) -> torch.Tensor:
    """Penalize L1 joint deviation from default pose only when ALL 3 cmd axes are near zero."""
    diff_angle = joint_pos - default_joint_pos
    l1_dev = torch.sum(torch.abs(diff_angle), dim=1)
    is_zero_cmd = (torch.linalg.norm(cmd[:, :3], dim=1) < command_threshold).float()
    return l1_dev * is_zero_cmd


def compute_joint_pos_penalty_base(
    joint_pos: torch.Tensor,
    default_joint_pos: torch.Tensor,
    cmd: torch.Tensor,
    body_lin_vel_xy: torch.Tensor,
    stand_still_scale: float = 5.0,
    velocity_threshold: float = 0.5,
    command_threshold: float = 0.02,
) -> torch.Tensor:
    """L2 posture deviation with stand-still amplification when all 3 command axes are zero."""
    cmd_norm = torch.linalg.norm(cmd[:, :3], dim=1)
    body_vel = torch.linalg.norm(body_lin_vel_xy, dim=1)
    running = torch.linalg.norm(joint_pos - default_joint_pos, dim=1)
    is_active = torch.logical_or(cmd_norm > command_threshold, body_vel > velocity_threshold)
    return torch.where(is_active, running, stand_still_scale * running)


def compute_turn_side_relaxation_mask(
    cmd: torch.Tensor,
    ang_cmd_threshold: float = 0.025,
    y_cmd_threshold: float = 0.025,
    xy_norm_max: float = 0.1,
    xz_norm_max: float = 0.1,
) -> torch.Tensor:
    """Return boolean mask for pure turn or pure sideways commands (including 0.05 low speed)."""
    gate_turn = (torch.abs(cmd[:, 2]) > ang_cmd_threshold) & (torch.linalg.norm(cmd[:, :2], dim=1) < xy_norm_max)
    xz_norm = torch.linalg.norm(torch.stack((cmd[:, 0], cmd[:, 2]), dim=1), dim=1)
    gate_side = (torch.abs(cmd[:, 1]) > y_cmd_threshold) & (xz_norm < xz_norm_max)
    return gate_turn | gate_side


def compute_low_speed_lin_vel_xy_exp(
    cmd_xy: torch.Tensor,
    lin_vel_xy: torch.Tensor,
    std: float = 0.10,
    min_cmd: float = 0.02,
    max_cmd: float = 0.30,
) -> torch.Tensor:
    """Exponential XY velocity tracking reward gated to low-speed commands."""
    cmd_norm = torch.linalg.norm(cmd_xy, dim=1)
    gate = ((cmd_norm > min_cmd) & (cmd_norm <= max_cmd)).float()
    err_sq = torch.sum(torch.square(cmd_xy - lin_vel_xy), dim=1)
    return torch.exp(-err_sq / (std**2)) * gate


def compute_low_speed_ang_vel_z_exp(
    cmd_z: torch.Tensor,
    ang_vel_z: torch.Tensor,
    std: float = 0.10,
    min_cmd: float = 0.02,
    max_cmd: float = 0.30,
) -> torch.Tensor:
    """Exponential yaw rate tracking reward gated to low-speed yaw commands."""
    abs_cmd = torch.abs(cmd_z)
    gate = ((abs_cmd > min_cmd) & (abs_cmd <= max_cmd)).float()
    err_sq = torch.square(cmd_z - ang_vel_z)
    return torch.exp(-err_sq / (std**2)) * gate


def _compute_low_speed_net_tracking(
    cmd_mag: torch.Tensor,
    err_sq: torch.Tensor,
    min_cmd: float = 0.02,
    full_max_cmd: float = 0.25,
    fade_max_cmd: float = 0.45,
    sigma_floor: float = 0.06,
    sigma_rel: float = 1.0,
) -> torch.Tensor:
    """Zero-baseline low-speed tracking kernel with smooth high-speed fade-out.

    Returns 0.0 when actual velocity is zero, +1.0 on exact tracking, <= 0 on
    2x overshoot or wrong direction, and fades linearly from 1.0 -> 0.0 over
    (full_max_cmd, fade_max_cmd).
    """
    full_gate = (cmd_mag > min_cmd) & (cmd_mag <= full_max_cmd)
    fade_span = max(fade_max_cmd - full_max_cmd, 1e-4)
    ramp = torch.clamp((fade_max_cmd - cmd_mag) / fade_span, min=0.0, max=1.0)
    fade = torch.where(full_gate, torch.ones_like(cmd_mag), torch.where(cmd_mag > min_cmd, ramp, torch.zeros_like(cmd_mag)))

    sigma = torch.clamp(sigma_rel * cmd_mag, min=sigma_floor)
    denom = 2.0 * torch.square(sigma)
    base = torch.exp(-torch.square(cmd_mag) / denom)
    track = torch.exp(-err_sq / denom)
    raw = (track - base) / torch.clamp(1.0 - base, min=1e-4)
    return torch.clamp(raw, min=-0.5, max=1.0) * fade


def compute_low_speed_lin_vel_xy_net(
    cmd_xy: torch.Tensor,
    lin_vel_xy: torch.Tensor,
    min_cmd: float = 0.02,
    full_max_cmd: float = 0.25,
    fade_max_cmd: float = 0.45,
    sigma_floor: float = 0.06,
    sigma_rel: float = 1.0,
) -> torch.Tensor:
    """Zero-baseline linear XY tracking reward active in low-speed band."""
    cmd_mag = torch.linalg.norm(cmd_xy, dim=1)
    err_sq = torch.sum(torch.square(cmd_xy - lin_vel_xy), dim=1)
    return _compute_low_speed_net_tracking(
        cmd_mag=cmd_mag,
        err_sq=err_sq,
        min_cmd=min_cmd,
        full_max_cmd=full_max_cmd,
        fade_max_cmd=fade_max_cmd,
        sigma_floor=sigma_floor,
        sigma_rel=sigma_rel,
    )


def compute_low_speed_lin_vel_y_net(
    cmd: torch.Tensor,
    lin_vel_y: torch.Tensor,
    min_cmd: float = 0.02,
    full_max_cmd: float = 0.20,
    fade_max_cmd: float = 0.35,
    zero_tol: float = 0.05,
    sigma_floor: float = 0.05,
    sigma_rel: float = 1.0,
) -> torch.Tensor:
    """Zero-baseline pure-lateral Y tracking reward active in low-speed band."""
    pure_y_gate = (torch.abs(cmd[:, 0]) < zero_tol) & (torch.abs(cmd[:, 2]) < zero_tol)
    cmd_mag = torch.abs(cmd[:, 1])
    err_sq = torch.square(cmd[:, 1] - lin_vel_y)
    return _compute_low_speed_net_tracking(
        cmd_mag=cmd_mag,
        err_sq=err_sq,
        min_cmd=min_cmd,
        full_max_cmd=full_max_cmd,
        fade_max_cmd=fade_max_cmd,
        sigma_floor=sigma_floor,
        sigma_rel=sigma_rel,
    ) * pure_y_gate.float()


def compute_low_speed_ang_vel_z_net(
    cmd_z: torch.Tensor,
    ang_vel_z: torch.Tensor,
    min_cmd: float = 0.02,
    full_max_cmd: float = 0.25,
    fade_max_cmd: float = 0.45,
    sigma_floor: float = 0.06,
    cmd_xy: torch.Tensor | None = None,
    zero_tol: float = 0.05,
    sigma_rel: float = 1.0,
) -> torch.Tensor:
    """Zero-baseline yaw rate tracking reward active in low-speed band."""
    cmd_mag = torch.abs(cmd_z)
    err_sq = torch.square(cmd_z - ang_vel_z)
    res = _compute_low_speed_net_tracking(
        cmd_mag=cmd_mag,
        err_sq=err_sq,
        min_cmd=min_cmd,
        full_max_cmd=full_max_cmd,
        fade_max_cmd=fade_max_cmd,
        sigma_floor=sigma_floor,
        sigma_rel=sigma_rel,
    )
    if cmd_xy is not None:
        pure_yaw = (torch.abs(cmd_xy[:, 0]) < zero_tol) & (torch.abs(cmd_xy[:, 1]) < zero_tol)
        res = res * pure_yaw.float()
    return res


def compute_smooth_diagonal_step_score(
    force_a: torch.Tensor,
    force_b: torch.Tensor,
    mean_z_a: torch.Tensor,
    mean_z_b: torch.Tensor,
    target_height: float = 0.030,
    air_force_threshold: float = 1.0,
    stance_force_threshold: float = 5.0,
) -> torch.Tensor:
    """Airborne-gated diagonal stepping score in [0, 1].

    Requires true foot unloading (`force < air_force_threshold`) so weight shifts
    with all four wheels grounded score strictly 0.0.
    """
    air_a = (force_a < air_force_threshold).float().mean(dim=1)
    air_b = (force_b < air_force_threshold).float().mean(dim=1)
    gnd_a = (force_a > stance_force_threshold).float().mean(dim=1)
    gnd_b = (force_b > stance_force_threshold).float().mean(dim=1)

    h_scale = max(target_height, 1e-4)
    clear_a = torch.clamp((mean_z_a - mean_z_b) / h_scale, min=0.0, max=1.0)
    clear_b = torch.clamp((mean_z_b - mean_z_a) / h_scale, min=0.0, max=1.0)
    pair_a_swing = air_a * gnd_b * (0.4 + 0.6 * clear_a)
    pair_b_swing = air_b * gnd_a * (0.4 + 0.6 * clear_b)
    return torch.maximum(pair_a_swing, pair_b_swing)


def compute_low_speed_lin_vel_progress(
    cmd_xy: torch.Tensor,
    lin_vel_xy: torch.Tensor,
    min_cmd: float = 0.02,
    max_cmd: float = 0.30,
) -> torch.Tensor:
    """Linear progress reward along desired XY direction for non-vanishing low-speed gradient."""
    cmd_norm = torch.linalg.norm(cmd_xy, dim=1)
    gate = ((cmd_norm > min_cmd) & (cmd_norm <= max_cmd)).float()
    safe_norm = torch.clamp(cmd_norm, min=1e-4)
    unit_dir = cmd_xy / safe_norm.unsqueeze(1)
    v_proj = torch.sum(lin_vel_xy * unit_dir, dim=1)
    return torch.clamp(v_proj / safe_norm, min=-0.5, max=1.0) * gate


def compute_low_speed_ang_vel_progress(
    cmd_z: torch.Tensor,
    ang_vel_z: torch.Tensor,
    min_cmd: float = 0.02,
    max_cmd: float = 0.30,
) -> torch.Tensor:
    """Linear progress reward along desired yaw sign for non-vanishing low-speed gradient."""
    abs_cmd = torch.abs(cmd_z)
    gate = ((abs_cmd > min_cmd) & (abs_cmd <= max_cmd)).float()
    safe_norm = torch.clamp(abs_cmd, min=1e-4)
    signed_vel = ang_vel_z * torch.sign(cmd_z)
    return torch.clamp(signed_vel / safe_norm, min=-0.5, max=1.0) * gate


def compute_low_speed_cross_axis_penalty(
    cmd: torch.Tensor,
    root_lin_vel_b: torch.Tensor,
    root_ang_vel_b: torch.Tensor,
    active_min: float = 0.02,
    active_max: float = 0.30,
    zero_tol: float = 0.01,
    yaw_weight: float = 2.0,
    deadband: float = 0.015,
) -> torch.Tensor:
    """Penalize orthogonal velocity/yaw drift exceeding a small stepping deadband."""
    vx_cmd = torch.abs(cmd[:, 0])
    vy_cmd = torch.abs(cmd[:, 1])
    wz_cmd = torch.abs(cmd[:, 2])

    only_x = (vx_cmd > active_min) & (vx_cmd <= active_max) & (vy_cmd < zero_tol) & (wz_cmd < zero_tol)
    only_y = (vy_cmd > active_min) & (vy_cmd <= active_max) & (vx_cmd < zero_tol) & (wz_cmd < zero_tol)
    only_z = (wz_cmd > active_min) & (wz_cmd <= active_max) & (vx_cmd < zero_tol) & (vy_cmd < zero_tol)

    vx_exc = torch.clamp(torch.abs(root_lin_vel_b[:, 0]) - deadband, min=0.0)
    vy_exc = torch.clamp(torch.abs(root_lin_vel_b[:, 1]) - deadband, min=0.0)
    wz_exc = torch.clamp(torch.abs(root_ang_vel_b[:, 2]) - deadband, min=0.0)

    pen_x = torch.square(vy_exc) + yaw_weight * torch.square(wz_exc)
    pen_y = torch.square(vx_exc) + yaw_weight * torch.square(wz_exc)
    pen_z = torch.square(vx_exc) + torch.square(vy_exc)

    return (
        only_x.float() * pen_x
        + only_y.float() * pen_y
        + only_z.float() * pen_z
    )


def compute_zero_cmd_wheel_vel_l2(
    cmd: torch.Tensor,
    wheel_vel: torch.Tensor,
    command_threshold: float = 0.02,
    projected_gravity_xy: torch.Tensor | None = None,
    max_tilt_sin: float = 0.05,
) -> torch.Tensor:
    """Penalize wheel spinning when commanded velocity is zero across all 3 axes."""
    is_zero = (torch.linalg.norm(cmd[:, :3], dim=1) < command_threshold).float()
    if projected_gravity_xy is not None:
        is_flat = (torch.linalg.norm(projected_gravity_xy, dim=1) < max_tilt_sin).float()
        is_zero = is_zero * is_flat
    return torch.sum(torch.square(wheel_vel), dim=1) * is_zero


def compute_zero_cmd_vel_lock_exp(
    cmd: torch.Tensor,
    root_lin_vel_b: torch.Tensor,
    root_ang_vel_b: torch.Tensor,
    std: float = 0.025,
    command_threshold: float = 0.02,
    projected_gravity_xy: torch.Tensor | None = None,
    max_tilt_sin: float = 0.05,
) -> torch.Tensor:
    """Reward exact zero base linear/yaw velocity under zero-velocity commands on flat terrain."""
    is_zero = torch.linalg.norm(cmd[:, :3], dim=1) < command_threshold
    if projected_gravity_xy is not None:
        is_zero = is_zero & (torch.linalg.norm(projected_gravity_xy, dim=1) < max_tilt_sin)
    vel_sq = torch.square(root_lin_vel_b[:, 0]) + torch.square(root_lin_vel_b[:, 1]) + torch.square(root_ang_vel_b[:, 2])
    return torch.exp(-vel_sq / (std**2)) * is_zero.float()


def compute_pure_wz_lin_vel_lock_exp(
    cmd: torch.Tensor,
    root_lin_vel_b: torch.Tensor,
    std: float = 0.030,
    wz_min: float = 0.02,
    wz_max: float = 0.30,
    zero_tol: float = 0.02,
) -> torch.Tensor:
    """Reward zero linear XY drift during low-speed pure yaw rotation commands."""
    wz_abs = torch.abs(cmd[:, 2])
    is_pure_wz = (
        (wz_abs > wz_min)
        & (wz_abs <= wz_max)
        & (torch.abs(cmd[:, 0]) < zero_tol)
        & (torch.abs(cmd[:, 1]) < zero_tol)
    )
    lin_sq = torch.square(root_lin_vel_b[:, 0]) + torch.square(root_lin_vel_b[:, 1])
    return torch.exp(-lin_sq / (std**2)) * is_pure_wz.float()


def compute_pure_vy_wheel_vel_l2(
    cmd: torch.Tensor,
    wheel_vel: torch.Tensor,
    vy_min: float = 0.02,
    vy_max: float = 0.20,
    zero_tol: float = 0.02,
) -> torch.Tensor:
    """Penalize wheel spinning during low-speed pure lateral commands to block wheel-skid yawing."""
    vy_abs = torch.abs(cmd[:, 1])
    gate = (vy_abs > vy_min) & (vy_abs <= vy_max) & (torch.abs(cmd[:, 0]) < zero_tol) & (torch.abs(cmd[:, 2]) < zero_tol)
    return torch.sum(torch.square(wheel_vel), dim=1) * gate.float()


def compute_non_stepping_feet_air_penalty(
    contact_forces: torch.Tensor,
    cmd: torch.Tensor,
    y_vel_threshold: float = 0.02,
    ang_vel_threshold: float = 0.25,
    air_force_threshold: float = 1.0,
    terrain_height: torch.Tensor | None = None,
    terrain_height_threshold: float = 0.06,
    x_vel_max: float | None = None,
) -> torch.Tensor:
    """Penalize foot unloading/airborne stepping in rolling regimes (zero/pure-vx/low-wz) on flat terrain."""
    rolling_regime = (torch.abs(cmd[:, 1]) < y_vel_threshold) & (torch.abs(cmd[:, 2]) < ang_vel_threshold)
    if x_vel_max is not None:
        rolling_regime = rolling_regime & (torch.abs(cmd[:, 0]) <= x_vel_max)
    if terrain_height is not None:
        rolling_regime = rolling_regime & (terrain_height < terrain_height_threshold)
    air_frac = (contact_forces < air_force_threshold).float().mean(dim=1)
    return air_frac * rolling_regime.float()


def compute_low_speed_flat_orientation_l2(
    projected_gravity_b: torch.Tensor,
    cmd: torch.Tensor,
    x_vel_max: float = 0.25,
    roll_weight: float = 4.0,
    pitch_weight: float = 1.0,
    terrain_height: torch.Tensor | None = None,
    terrain_height_threshold: float = 0.06,
) -> torch.Tensor:
    """Penalize roll/pitch tilt during low-speed commands on flat terrain without affecting slopes."""
    gate = torch.abs(cmd[:, 0]) < x_vel_max
    if terrain_height is not None:
        gate = gate & (terrain_height < terrain_height_threshold)
    tilt = pitch_weight * torch.square(projected_gravity_b[:, 0]) + roll_weight * torch.square(projected_gravity_b[:, 1])
    return tilt * gate.float()


class ThermalEmaTracker:
    """Per-joint EMA thermal proxy with LogSumExp hotspot penalization.

    Inspired by steady-state asymptote thermal RL (arXiv:2611.22231) without
    adding temperature to the policy observations:
      1. Computes instantaneous normalized heat rate per joint:
         h_i = (tau_i / tau_max_i)^2 + mech_coef * |tau_i * qd_i| / power_scale_i
      2. Updates a gait-window EMA `heat_ema` per env & joint (zeroed on reset).
      3. Returns `mean_coef * mean(heat_ema) + peak_coef * soft_max(heat_ema)`,
         where `soft_max(x) = (logsumexp(beta * x) - log(J)) / beta` upper-bounds
         mean(x) and smoothly targets the hottest joint to distribute load evenly.
    """

    def __init__(
        self,
        num_envs: int,
        effort_limits: torch.Tensor,
        alpha: float = 0.05,
        mech_coef: float = 0.15,
        power_scale: torch.Tensor | None = None,
        mean_coef: float = 0.5,
        peak_coef: float = 1.0,
        beta: float = 10.0,
        device: torch.device | str = "cpu",
    ) -> None:
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.effort_limits = effort_limits.to(device=self.device, dtype=torch.float32).clamp(min=1.0)
        self.num_joints = int(self.effort_limits.numel())
        if power_scale is None:
            self.power_scale = (self.effort_limits * 10.0).clamp(min=10.0)
        else:
            self.power_scale = power_scale.to(device=self.device, dtype=torch.float32).clamp(min=1.0)
        self.alpha = float(alpha)
        self.mech_coef = float(mech_coef)
        self.mean_coef = float(mean_coef)
        self.peak_coef = float(peak_coef)
        self.beta = float(beta)
        self.heat_ema = torch.zeros((self.num_envs, self.num_joints), dtype=torch.float32, device=self.device)

    def reset(self, env_ids: torch.Tensor | list[int] | None = None) -> None:
        if env_ids is None:
            self.heat_ema.zero_()
        elif len(env_ids) > 0:
            self.heat_ema[env_ids] = 0.0

    def update_and_compute(self, torques: torch.Tensor, joint_vel: torch.Tensor) -> torch.Tensor:
        joule_norm = torch.square(torques / self.effort_limits.unsqueeze(0))
        mech_norm = torch.abs(torques * joint_vel) / self.power_scale.unsqueeze(0)
        h_inst = joule_norm + self.mech_coef * mech_norm

        self.heat_ema.mul_(1.0 - self.alpha).add_(h_inst, alpha=self.alpha)

        mean_term = torch.mean(self.heat_ema, dim=1)
        lse_term = (torch.logsumexp(self.beta * self.heat_ema, dim=1) - math.log(self.num_joints)) / self.beta
        return self.mean_coef * mean_term + self.peak_coef * lse_term
