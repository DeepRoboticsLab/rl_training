# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
import torch

from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import ManagerTermBase, RewardTermCfg as RewTerm, SceneEntityCfg
from isaaclab.sensors import ContactSensor, RayCaster

from rl_training.tasks.manager_based.locomotion.velocity.mdp.rewards import joint_pos_penalty


def _lowspeed_band_gate(
    cmd_norm: torch.Tensor,
    min_cmd: float = 0.015,
    max_cmd: float = 0.30,
    fade_width: float = 0.04,
) -> torch.Tensor:
    """1.0 on [min_cmd, max_cmd], smooth cosine fade on (max_cmd, max_cmd + fade_width]."""
    active = (cmd_norm >= min_cmd) & (cmd_norm <= max_cmd + fade_width)
    t = torch.clamp((cmd_norm - max_cmd) / max(fade_width, 1e-6), 0.0, 1.0)
    fade = 0.5 * (1.0 + torch.cos(math.pi * t))
    return torch.where(active, fade, torch.zeros_like(cmd_norm))


def stand_still_3d_l1(
    env: ManagerBasedRLEnv,
    command_name: str,
    command_threshold: float = 0.015,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize leg pose deviation ONLY when full 3D ||[vx, vy, wz]|| < command_threshold."""
    asset: Articulation = env.scene[asset_cfg.name]
    diff = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    cmd_norm = torch.linalg.norm(env.command_manager.get_command(command_name), dim=1)
    return torch.sum(torch.abs(diff), dim=1) * (cmd_norm < command_threshold).float()


def joint_pos_penalty_turn_side(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    stand_still_scale: float,
    velocity_threshold: float,
    command_threshold: float = 0.015,
    ang_cmd_threshold: float = 0.02,
    y_cmd_threshold: float = 0.02,
    xy_norm_max: float = 0.08,
    xz_norm_max: float = 0.08,
    sensor_cfg: SceneEntityCfg | None = None,
    terrain_height_threshold: float = 0.06,
    high_terrain_penalty_scale: float = 0.1,
) -> torch.Tensor:
    """Retain 20% of the S10 posture penalty for low-speed & nominal turn/side commands (>= 0.02)."""
    reward = joint_pos_penalty(
        env=env,
        command_name=command_name,
        asset_cfg=asset_cfg,
        stand_still_scale=stand_still_scale,
        velocity_threshold=velocity_threshold,
        command_threshold=command_threshold,
    )

    cmd = env.command_manager.get_command(command_name)
    gate_turn = (torch.abs(cmd[:, 2]) >= ang_cmd_threshold) & (torch.linalg.norm(cmd[:, :2], dim=1) < xy_norm_max)
    gate_side = (torch.abs(cmd[:, 1]) >= y_cmd_threshold) & (
        torch.linalg.norm(torch.stack((cmd[:, 0], cmd[:, 2]), dim=1), dim=1) < xz_norm_max
    )
    reduced_gate = gate_turn | gate_side
    reward = reward * (~reduced_gate).float() + reward * reduced_gate.float() * 0.2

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


def track_lin_vel_xy_lowspeed_fine(
    env: ManagerBasedRLEnv,
    command_name: str,
    min_cmd: float = 0.015,
    max_cmd: float = 0.30,
    fade_width: float = 0.04,
    sigma_floor: float = 0.025,
    sigma_ratio: float = 0.45,
    yaw_gate_sigma: float = 0.06,
    vx_gate_sigma: float = 0.05,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Axis-gated Laplace+Gaussian fine XY tracking with multiplicative anti-yaw gating on pure lateral commands."""
    asset: RigidObject = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    cmd_xy = torch.linalg.norm(cmd[:, :2], dim=1)
    gate = _lowspeed_band_gate(cmd_xy, min_cmd, max_cmd, fade_width)
    sigma = torch.clamp(sigma_ratio * cmd_xy, min=sigma_floor)
    err_sq = torch.sum(torch.square(cmd[:, :2] - asset.data.root_lin_vel_b[:, :2]), dim=1)
    err_norm = torch.sqrt(err_sq + 1e-12)
    kernel = 0.5 * torch.exp(-err_sq / torch.square(sigma)) + 0.5 * torch.exp(-err_norm / sigma)
    # Suppress yaw/longitudinal drift specifically during pure lateral low-speed commands without hurting pure yaw.
    pure_y = (torch.abs(cmd[:, 1]) >= min_cmd) & (torch.abs(cmd[:, 0]) < 0.01) & (torch.abs(cmd[:, 2]) < 0.01)
    yaw_ok = torch.exp(-torch.square(asset.data.root_ang_vel_b[:, 2]) / (yaw_gate_sigma**2))
    vx_ok = torch.exp(-torch.square(asset.data.root_lin_vel_b[:, 0]) / (vx_gate_sigma**2))
    anti_yaw = torch.where(pure_y, yaw_ok * vx_ok, torch.ones_like(kernel))
    upright = torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    return gate * kernel * anti_yaw * upright


def track_ang_vel_z_lowspeed_fine(
    env: ManagerBasedRLEnv,
    command_name: str,
    min_cmd: float = 0.015,
    max_cmd: float = 0.30,
    fade_width: float = 0.04,
    sigma_floor: float = 0.025,
    sigma_ratio: float = 0.45,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Axis-gated Laplace+Gaussian fine yaw tracking (gated strictly on |cmd_z|)."""
    asset: RigidObject = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    cmd_z = torch.abs(cmd[:, 2])
    gate = _lowspeed_band_gate(cmd_z, min_cmd, max_cmd, fade_width)
    sigma = torch.clamp(sigma_ratio * cmd_z, min=sigma_floor)
    err_abs = torch.abs(cmd[:, 2] - asset.data.root_ang_vel_b[:, 2])
    kernel = 0.5 * torch.exp(-torch.square(err_abs) / torch.square(sigma)) + 0.5 * torch.exp(-err_abs / sigma)
    upright = torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    return gate * kernel * upright


def lowspeed_cross_axis_drift_l2(
    env: ManagerBasedRLEnv,
    command_name: str,
    min_cmd: float = 0.015,
    max_cmd: float = 0.30,
    fade_width: float = 0.04,
    zero_axis_tol: float = 0.005,
    deadband: float = 0.006,
    linear_coef: float = 0.25,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize sustained drift above a 0.008 stepping deadband on zero-commanded axes."""
    asset: RigidObject = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    cmd_norm = torch.linalg.norm(cmd, dim=1)
    gate = _lowspeed_band_gate(cmd_norm, min_cmd, max_cmd, fade_width)
    actual = torch.stack(
        (asset.data.root_lin_vel_b[:, 0], asset.data.root_lin_vel_b[:, 1], asset.data.root_ang_vel_b[:, 2]),
        dim=1,
    )
    zero_mask = (torch.abs(cmd) < zero_axis_tol).float()
    excess = torch.clamp(torch.abs(actual) - deadband, min=0.0)
    return gate * torch.sum(zero_mask * (torch.square(excess) + linear_coef * excess), dim=1)


def zero_cmd_vel_l2(
    env: ManagerBasedRLEnv,
    command_name: str,
    command_threshold: float = 0.015,
    fine_scale: float = 0.015,
    fine_weight: float = 0.5,
    wheel_vel_weight: float = 0.05,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    wheel_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Crisp zero-command velocity & wheel-creep penalty strictly for ||cmd|| < 0.015."""
    asset: Articulation = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    is_zero = (torch.linalg.norm(cmd, dim=1) < command_threshold).float()
    speed_sq = torch.sum(torch.square(asset.data.root_lin_vel_b[:, :2]), dim=1) + torch.square(
        asset.data.root_ang_vel_b[:, 2]
    )
    speed_norm = torch.sqrt(speed_sq + 1e-12)
    pen = speed_sq + fine_weight * (1.0 - torch.exp(-speed_norm / max(fine_scale, 1e-4)))
    if wheel_cfg is not None and wheel_vel_weight > 0.0:
        pen = pen + wheel_vel_weight * torch.mean(torch.abs(asset.data.joint_vel[:, wheel_cfg.joint_ids]), dim=1)
    return is_zero * pen


def lowspeed_axis_direction_progress(
    env: ManagerBasedRLEnv,
    command_name: str,
    min_cmd: float = 0.015,
    max_cmd: float = 0.30,
    other_axis_tol: float = 0.015,
    min_denom: float = 0.02,
    yaw_gate_sigma: float = 0.06,
    xy_gate_sigma: float = 0.05,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Non-negative anti-yaw gated direction progress for single-axis low-speed vy & wz."""
    asset: RigidObject = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    vy_c, wz_c = cmd[:, 1], cmd[:, 2]
    vy_abs, wz_abs = torch.abs(vy_c), torch.abs(wz_c)
    xz_norm = torch.linalg.norm(torch.stack((cmd[:, 0], cmd[:, 2]), dim=1), dim=1)
    xy_norm = torch.linalg.norm(cmd[:, :2], dim=1)
    pure_y = (vy_abs >= min_cmd) & (vy_abs <= max_cmd) & (xz_norm < other_axis_tol)
    pure_z = (wz_abs >= min_cmd) & (wz_abs <= max_cmd) & (xy_norm < other_axis_tol)
    prog_y = torch.clamp((asset.data.root_lin_vel_b[:, 1] * torch.sign(vy_c)) / torch.clamp(vy_abs, min=min_denom), 0.0, 1.0)
    prog_y = prog_y * torch.exp(-torch.square(asset.data.root_ang_vel_b[:, 2]) / (yaw_gate_sigma**2))
    prog_z = torch.clamp((asset.data.root_ang_vel_b[:, 2] * torch.sign(wz_c)) / torch.clamp(wz_abs, min=min_denom), 0.0, 1.0)
    xy_sq = torch.square(asset.data.root_lin_vel_b[:, 0]) + torch.square(asset.data.root_lin_vel_b[:, 1])
    prog_z = prog_z * torch.exp(-xy_sq / (xy_gate_sigma**2))
    upright = torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    return (prog_y * pure_y.float() + prog_z * pure_z.float()) * upright


class FeetAirTimeTouchdown(ManagerTermBase):
    """Unhackable touchdown-only stepping reward for low/mid vy & wz commands."""

    def __init__(self, cfg: RewTerm, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.command_name: str = cfg.params["command_name"]
        self.contact_sensor: ContactSensor = env.scene.sensors[cfg.params["sensor_cfg"].name]
        self.body_ids = cfg.params["sensor_cfg"].body_ids
        self.min_air_time: float = cfg.params.get("min_air_time", 0.04)
        self.max_reward_air_time: float = cfg.params.get("max_reward_air_time", 0.24)
        self.max_valid_air_time: float = cfg.params.get("max_valid_air_time", 0.45)
        self.y_vel_threshold: float = cfg.params.get("y_vel_threshold", 0.02)
        self.ang_vel_threshold: float = cfg.params.get("ang_vel_threshold", 0.02)
        self.max_cmd_norm: float = cfg.params.get("max_cmd_norm", 0.35)
        n_feet = len(self.body_ids) if isinstance(self.body_ids, (list, tuple)) else 4
        self.air_time = torch.zeros(env.num_envs, n_feet, device=env.device)
        self.prev_contact = torch.ones(env.num_envs, n_feet, dtype=torch.bool, device=env.device)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is not None and len(env_ids) > 0:
            self.air_time[env_ids] = 0.0
            self.prev_contact[env_ids] = True

    def __call__(self, env: ManagerBasedRLEnv, **kwargs) -> torch.Tensor:
        del kwargs
        cur_contact = self.contact_sensor.data.current_contact_time[:, self.body_ids] > 0
        prev_air = self.air_time.clone()
        touchdown = (~self.prev_contact) & cur_contact
        self.air_time = torch.where(cur_contact, torch.zeros_like(self.air_time), self.air_time + env.step_dt)
        self.prev_contact = cur_contact
        cmd = env.command_manager.get_command(self.command_name)
        cmd_norm = torch.linalg.norm(cmd, dim=1)
        gate = ((torch.abs(cmd[:, 1]) >= self.y_vel_threshold) | (torch.abs(cmd[:, 2]) >= self.ang_vel_threshold)) & (
            cmd_norm <= self.max_cmd_norm
        )
        step_rew = torch.clamp(prev_air - self.min_air_time, 0.0, self.max_reward_air_time) * (
            prev_air <= self.max_valid_air_time
        ).float()
        return torch.sum(touchdown.float() * step_rew, dim=1) * gate.float()


class ProlongedAirPenalty(ManagerTermBase):
    """Anti-static-lift guardrail: penalizes any foot held continuously airborne > max_air_time."""

    def __init__(self, cfg: RewTerm, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.contact_sensor: ContactSensor = env.scene.sensors[cfg.params["sensor_cfg"].name]
        self.body_ids = cfg.params["sensor_cfg"].body_ids
        self.max_air_time: float = cfg.params.get("max_air_time", 0.40)
        n_feet = len(self.body_ids) if isinstance(self.body_ids, (list, tuple)) else 4
        self.air_time = torch.zeros(env.num_envs, n_feet, device=env.device)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is not None and len(env_ids) > 0:
            self.air_time[env_ids] = 0.0

    def __call__(self, env: ManagerBasedRLEnv, **kwargs) -> torch.Tensor:
        del kwargs
        cur_contact = self.contact_sensor.data.current_contact_time[:, self.body_ids] > 0
        self.air_time = torch.where(cur_contact, torch.zeros_like(self.air_time), self.air_time + env.step_dt)
        return (self.air_time > self.max_air_time).float().sum(dim=-1)


def four_feet_grounded_for_zero_and_vx(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    cmd_threshold: float = 0.015,
) -> torch.Tensor:
    """Penalize lifted feet during zero-command & pure-vx commands."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    in_contact = (contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0).float()
    gate = (torch.abs(cmd[:, 1]) < cmd_threshold) & (torch.abs(cmd[:, 2]) < cmd_threshold)
    return torch.clamp(4.0 - in_contact.sum(dim=-1), min=0.0) * gate.float()


def worst_joint_torque_sq(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    leg_limit: float = 50.0,
    wheel_limit: float = 14.0,
    lse_beta: float = 8.0,
) -> torch.Tensor:
    """Soft + hard worst-joint normalized torque^2 guardrail across all 16 joints."""
    asset: Articulation = env.scene[asset_cfg.name]
    cache_key = "_s10_torque_limits_tensor"
    if not hasattr(env, cache_key):
        lims = [wheel_limit if "wheel" in n else leg_limit for n in asset.joint_names]
        setattr(env, cache_key, torch.tensor(lims, device=env.device, dtype=torch.float32))
    limits = getattr(env, cache_key)[asset_cfg.joint_ids]
    tau = asset.data.applied_torque[:, asset_cfg.joint_ids]
    norm_sq = torch.square(tau / limits)
    return 0.5 * torch.max(norm_sq, dim=1).values + 0.5 * (torch.logsumexp(lse_beta * norm_sq, dim=1) / lse_beta)


def foot_impact_velocity_l2(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Penalize downward wheel velocity at landing (first contact) for quiet, smooth footfalls."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: RigidObject = env.scene[asset_cfg.name]
    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids].float()
    vz = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, 2]
    return torch.sum(first_contact * torch.square(torch.clamp(-vz, min=0.0)), dim=1)


class DiagonalTrotAirborne(ManagerTermBase):
    """Encourage symmetric 4-wheel diagonal trotting clearance during low-speed vy/wz without single-wheel chatter."""

    def __init__(self, cfg: RewTerm, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.command_name: str = cfg.params["command_name"]
        self.contact_sensor: ContactSensor = env.scene.sensors[cfg.params["sensor_cfg"].name]
        self.body_ids = cfg.params["sensor_cfg"].body_ids
        self.asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        self.min_cmd: float = cfg.params.get("min_cmd", 0.015)
        self.max_cmd: float = cfg.params.get("max_cmd", 0.35)
        self.other_tol: float = cfg.params.get("other_tol", 0.015)
        self.target_clearance_m: float = cfg.params.get("target_clearance_m", 0.025)
        self.air_ema = torch.zeros(env.num_envs, 4, device=env.device)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is not None and len(env_ids) > 0:
            self.air_ema[env_ids] = 0.0

    def __call__(self, env: ManagerBasedRLEnv, **kwargs) -> torch.Tensor:
        cmd = env.command_manager.get_command(self.command_name)
        pure_y = (torch.abs(cmd[:, 1]) >= self.min_cmd) & (torch.abs(cmd[:, 1]) <= self.max_cmd) & (
            torch.linalg.norm(torch.stack((cmd[:, 0], cmd[:, 2]), dim=1), dim=1) < self.other_tol
        )
        pure_z = (torch.abs(cmd[:, 2]) >= self.min_cmd) & (torch.abs(cmd[:, 2]) <= self.max_cmd) & (
            torch.linalg.norm(cmd[:, :2], dim=1) < self.other_tol
        )
        gate = (pure_y | pure_z).float()

        forces = torch.linalg.norm(self.contact_sensor.data.net_forces_w[:, self.body_ids], dim=-1)
        in_c = forces > 1.0
        air = ~in_c
        air_f = air.float()
        self.air_ema = 0.96 * self.air_ema + 0.04 * air_f

        asset: Articulation = env.scene[self.asset_cfg.name]
        wheel_z = asset.data.body_pos_w[:, self.asset_cfg.body_ids, 2]
        in_c_f = in_c.float()
        grounded_cnt = in_c_f.sum(dim=-1, keepdim=True)
        fallback_z = env.scene.env_origins[:, 2:3] + 0.081
        ref_z = torch.where(
            grounded_cnt > 0.5,
            (wheel_z * in_c_f).sum(dim=-1, keepdim=True) / grounded_cnt.clamp(min=1.0),
            fallback_z,
        )
        clearance = torch.clamp(wheel_z - ref_z, min=0.0) * air_f

        pair_a = (air[:, 0] & air[:, 3] & in_c[:, 1] & in_c[:, 2]).float()
        pair_b = (air[:, 1] & air[:, 2] & in_c[:, 0] & in_c[:, 3]).float()
        clr_a = torch.clamp(torch.minimum(clearance[:, 0], clearance[:, 3]) / max(self.target_clearance_m, 1e-4), 0.0, 1.0)
        clr_b = torch.clamp(torch.minimum(clearance[:, 1], clearance[:, 2]) / max(self.target_clearance_m, 1e-4), 0.0, 1.0)
        diag_score = pair_a * clr_a + pair_b * clr_b
        min_duty = torch.min(torch.clamp(self.air_ema, 0.0, 0.30), dim=1).values / 0.30
        return gate * (0.60 * diag_score + 0.40 * min_duty)
