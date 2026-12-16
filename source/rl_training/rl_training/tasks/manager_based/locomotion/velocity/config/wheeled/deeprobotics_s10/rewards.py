# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""S10-scoped rewards, events, and curriculum utilities for responsive 0.05 low-speed control.

Fixes all official S10 low-speed deadzone root causes while adding:
  - Full-command stand-still gating (checks both ||cmd_xy|| and |cmd_z| < 0.015) + zero-cmd brake
  - Fine-kernel low-speed tracking (std ~ 0.04) + direction-signed progress alignment
  - Sharp pure-axis yaw decoupling (counteracting S10's +5.73 cm left COM offset) & orthogonal drift suppression
  - 16-joint per-joint L-infinity + L4 thermal balance penalty (preventing single-joint load migration)
  - Adaptive low-speed rotation gait (active at |wz| >= 0.025 with gentle lift height at low yaw)
  - Anti-lift shaping for pure low-speed X wheel rolling on flat terrain
  - Optional reward-level FrozenFactoryTeacher action anchoring
  - Dry Coulomb joint stiction randomization (zero artificial viscous drag)
  - Low-speed-safe terrain level curriculum preserving gait_level = 1.0 during fine-tuning
"""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from .warmstart_utils import FrozenFactoryTeacher, smoothstep

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import RewardTermCfg as RewTerm
    from isaaclab.managers import SceneEntityCfg

try:
    from isaaclab.managers import ManagerTermBase
    from rl_training.tasks.manager_based.locomotion.velocity.mdp.rewards import (
        get_gait_level_tensor,
        update_gait_level_from_terrain_mean,
    )
except ImportError:  # Lightweight fallback for standalone unit testing without IsaacLab
    class ManagerTermBase:  # type: ignore[no-redef]
        def __init__(self, cfg, env):
            self.cfg = cfg
            self._env = env

    def get_gait_level_tensor(env) -> torch.Tensor:  # type: ignore[misc]
        val = float(getattr(env, "_mock_gait_level", 1.0))
        return torch.full((env.num_envs,), val, device=env.device)

    def update_gait_level_from_terrain_mean(terrain_level_mean) -> float:  # type: ignore[misc]
        return float(terrain_level_mean)


# ---------------------------------------------------------------------------
# 1. Fixed stand-still + zero-command drift brake (Bug #2 fix)
# ---------------------------------------------------------------------------

def stand_still_joint_deviation_l1_full_cmd(
    env: "ManagerBasedRLEnv",
    command_name: str,
    asset_cfg: "SceneEntityCfg",
    lin_cmd_threshold: float = 0.015,
    ang_cmd_threshold: float = 0.015,
) -> torch.Tensor:
    """Penalize L1 leg posture deviation ONLY when BOTH linear and yaw commands are near zero.

    Fixes two official deadzone bugs in IsaacLab's ``stand_still_joint_deviation_l1``:
      1. Default threshold 0.06 locked joints at 0.05 commands -> lowered to 0.015.
      2. Checked only ``||cmd[:, :2]||``, permanently locking joints during pure yaw commands.
    """
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    lin_norm = torch.linalg.norm(cmd[:, :2], dim=1)
    ang_abs = torch.abs(cmd[:, 2])
    is_zero_cmd = (lin_norm < lin_cmd_threshold) & (ang_abs < ang_cmd_threshold)

    diff = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(diff), dim=1) * is_zero_cmd.float()


def zero_cmd_velocity_brake(
    env: "ManagerBasedRLEnv",
    command_name: str,
    asset_cfg: "SceneEntityCfg",
    wheel_asset_cfg: "SceneEntityCfg | None" = None,
    height_sensor_cfg: "SceneEntityCfg | None" = None,
    lin_cmd_threshold: float = 0.015,
    ang_cmd_threshold: float = 0.015,
    wheel_vel_weight: float = 0.01,
    huber_eps: float = 0.002,
    min_upright_gz: float = 0.985,
    flat_span_max: float = 0.05,
) -> torch.Tensor:
    """Brake residual base drift and wheel creep when command is zero on flat/gentle ground.

    Gated to flat ground (tilt < ~10 deg and height_scan span < 0.05m) so standing on 25 deg
    slopes does not produce massive downhill-rolling penalties that distort leg/wheel posture.
    """
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    is_zero = (torch.linalg.norm(cmd[:, :2], dim=1) < lin_cmd_threshold) & (
        torch.abs(cmd[:, 2]) < ang_cmd_threshold
    )

    if hasattr(asset.data, "projected_gravity_b"):
        is_flat = (-asset.data.projected_gravity_b[:, 2]) >= float(min_upright_gz)
        is_zero = is_zero & is_flat
    if height_sensor_cfg is not None:
        hs = env.scene[height_sensor_cfg.name]
        rays = hs.data.ray_hits_w[..., 2]
        valid = torch.isfinite(rays) & (torch.abs(rays) <= 1e6)
        safe = torch.where(valid, rays, torch.zeros_like(rays))
        h_span = torch.amax(safe, dim=1) - torch.amin(safe, dim=1)
        is_zero = is_zero & (h_span < float(flat_span_max))

    v_xy_sq = torch.sum(torch.square(asset.data.root_lin_vel_b[:, :2]), dim=1)
    wz_sq = torch.square(asset.data.root_ang_vel_b[:, 2])
    v_xy_huber = torch.sqrt(v_xy_sq + huber_eps**2) - huber_eps
    wz_huber = torch.sqrt(wz_sq + huber_eps**2) - huber_eps
    penalty = v_xy_sq + 0.5 * wz_sq + 0.75 * v_xy_huber + 0.35 * wz_huber

    if wheel_asset_cfg is not None and wheel_vel_weight > 0.0:
        dq_w = asset.data.joint_vel[:, wheel_asset_cfg.joint_ids]
        penalty = penalty + float(wheel_vel_weight) * torch.sum(torch.square(dq_w), dim=1)

    return penalty * is_zero.float()


def zero_cmd_stillness_exp(
    env: "ManagerBasedRLEnv",
    command_name: str,
    asset_cfg: "SceneEntityCfg",
    wheel_asset_cfg: "SceneEntityCfg | None" = None,
    height_sensor_cfg: "SceneEntityCfg | None" = None,
    lin_cmd_threshold: float = 0.015,
    ang_cmd_threshold: float = 0.015,
    lin_std: float = 0.008,
    lin_std_wide: float = 0.0,
    wide_mix: float = 0.0,
    ang_std: float = 0.015,
    wheel_std: float = 0.08,
    wheel_mix: float = 0.35,
    min_upright_gz: float = 0.985,
    flat_span_max: float = 0.08,
) -> torch.Tensor:
    """Sharp (optionally multi-scale) positive stillness bonus strictly on flat/gentle ground at zero command.

    Provides a large bounded positive reward cliff to collapse 10s zero-command drift below 0.008 m
    without destabilizing 15/25 deg slope stance. Enabling ``lin_std_wide`` + ``wide_mix`` ensures
    non-vanishing pull even when initial drift exceeds 0.015 m/s.
    """
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    is_zero = (torch.linalg.norm(cmd[:, :2], dim=1) < lin_cmd_threshold) & (
        torch.abs(cmd[:, 2]) < ang_cmd_threshold
    )

    if hasattr(asset.data, "projected_gravity_b"):
        is_flat = (-asset.data.projected_gravity_b[:, 2]) >= float(min_upright_gz)
        is_zero = is_zero & is_flat
    if height_sensor_cfg is not None:
        hs = env.scene[height_sensor_cfg.name]
        rays = hs.data.ray_hits_w[..., 2]
        valid = torch.isfinite(rays) & (torch.abs(rays) <= 1e6)
        safe = torch.where(valid, rays, torch.zeros_like(rays))
        h_span = torch.amax(safe, dim=1) - torch.amin(safe, dim=1)
        is_zero = is_zero & (h_span < float(flat_span_max))

    v_xy_sq = torch.sum(torch.square(asset.data.root_lin_vel_b[:, :2]), dim=1)
    wz_sq = torch.square(asset.data.root_ang_vel_b[:, 2])
    r_base = torch.exp(-(v_xy_sq / max(float(lin_std), 1e-4) ** 2 + wz_sq / max(float(ang_std), 1e-4) ** 2))
    if float(lin_std_wide) > 0.0 and float(wide_mix) > 0.0:
        r_wide = torch.exp(-(v_xy_sq / max(float(lin_std_wide), 1e-4) ** 2 + wz_sq / max(float(ang_std) * 2.0, 1e-4) ** 2))
        r_base = (1.0 - float(wide_mix)) * r_base + float(wide_mix) * r_wide

    if wheel_asset_cfg is not None and wheel_mix > 0.0:
        dq_w = asset.data.joint_vel[:, wheel_asset_cfg.joint_ids]
        r_wheel = torch.exp(-torch.mean(torch.square(dq_w), dim=1) / max(float(wheel_std), 1e-4) ** 2)
        score = (1.0 - float(wheel_mix)) * r_base + float(wheel_mix) * r_wheel
    else:
        score = r_base

    return score * is_zero.float()


def flat_orientation_l2_s10(
    env: "ManagerBasedRLEnv",
    asset_cfg: "SceneEntityCfg",
    height_sensor_cfg: "SceneEntityCfg | None" = None,
    flat_span_low: float = 0.04,
    flat_span_high: float = 0.06,
    rough_scale: float = 10.0 / 28.0,
) -> torch.Tensor:
    """Terrain-gated non-flat orientation penalty: strict on flat ground, Factory-level on obstacles.

    Maintains tight roll/pitch flatness (-28) on flat ground to prevent static leaning on 0.05
    and zero-cmd, while smoothly attenuating to Factory's -10 level (10/28 = 0.357x) on stairs,
    discrete boxes, and slopes (h_span > 0.04..0.06 m) so the nose pitches freely (-22 deg) onto
    12/16 cm steps and 12 cm boxes.
    """
    asset = env.scene[asset_cfg.name]
    pen = torch.sum(torch.square(asset.data.projected_gravity_b[:, :2]), dim=1)
    if height_sensor_cfg is not None:
        hs = env.scene[height_sensor_cfg.name]
        rays = hs.data.ray_hits_w[..., 2]
        valid = torch.isfinite(rays) & (torch.abs(rays) <= 1e6)
        safe = torch.where(valid, rays, torch.zeros_like(rays))
        h_span = torch.amax(safe, dim=1) - torch.amin(safe, dim=1)
        blend = smoothstep(h_span, flat_span_low, flat_span_high)
        scale = 1.0 - (1.0 - float(rough_scale)) * blend
        pen = pen * scale
    return pen


# ---------------------------------------------------------------------------
# 2. Fixed posture penalty with low-speed & turn/side relief (Bug #3 fix)
# ---------------------------------------------------------------------------

def joint_pos_penalty_s10(
    env: "ManagerBasedRLEnv",
    command_name: str,
    asset_cfg: "SceneEntityCfg",
    stand_still_scale: float = 5.0,
    velocity_threshold: float = 0.05,
    command_threshold: float = 0.015,
) -> torch.Tensor:
    """Posture L2 penalty applying ``stand_still_scale`` ONLY at true zero command (< 0.015)."""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    cmd_mag = torch.maximum(torch.linalg.norm(cmd[:, :2], dim=1), torch.abs(cmd[:, 2]))
    body_vel = torch.maximum(
        torch.linalg.norm(asset.data.root_lin_vel_b[:, :2], dim=1),
        torch.abs(asset.data.root_ang_vel_b[:, 2]),
    )
    running_reward = torch.linalg.norm(
        asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids],
        dim=1,
    )
    return torch.where(
        torch.logical_or(cmd_mag >= command_threshold, body_vel > velocity_threshold),
        running_reward,
        stand_still_scale * running_reward,
    )


def joint_pos_penalty_turn_side(
    env: "ManagerBasedRLEnv",
    command_name: str,
    asset_cfg: "SceneEntityCfg",
    stand_still_scale: float = 5.0,
    velocity_threshold: float = 0.05,
    command_threshold: float = 0.015,
    ang_cmd_threshold: float = 0.02,
    y_cmd_threshold: float = 0.02,
    xy_norm_max: float = 0.1,
    xz_norm_max: float = 0.1,
    turn_side_scale: float = 0.2,
    sensor_cfg: "SceneEntityCfg | None" = None,
    terrain_height_threshold: float = 0.06,
    high_terrain_penalty_scale: float = 0.1,
) -> torch.Tensor:
    """Retain ``turn_side_scale`` (20%) of the S10 posture penalty for turn and sideways commands.

    Fixes Bug #3:
      - ``command_threshold`` lowered from 0.1 -> 0.015 (no 5x freeze at 0.05).
      - ``ang_cmd_threshold`` & ``y_cmd_threshold`` lowered from 0.1 -> 0.02 (enables relief at 0.05).
    """
    reward = joint_pos_penalty_s10(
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
    reward = torch.where(reduced_gate, reward * float(turn_side_scale), reward)

    if sensor_cfg is not None:
        height_sensor = env.scene[sensor_cfg.name]
        ray_hits = height_sensor.data.ray_hits_w[..., 2]
        valid_hits = torch.isfinite(ray_hits) & (torch.abs(ray_hits) <= 1e6)
        valid_count = torch.sum(valid_hits, dim=1)
        safe_hits = torch.where(valid_hits, ray_hits, torch.zeros_like(ray_hits))
        terrain_height = torch.sum(safe_hits, dim=1) / torch.clamp(valid_count, min=1)
        terrain_height = terrain_height - env.scene.env_origins[:, 2]
        high_terrain = (terrain_height > terrain_height_threshold) & (valid_count > 0)
        reward = torch.where(high_terrain, reward * float(high_terrain_penalty_scale), reward)

    return reward


# ---------------------------------------------------------------------------
# 3. Causal EMA velocity tracker + fine low-speed tracking & progress (Bug #5 fix)
# ---------------------------------------------------------------------------

def _get_ema_base_velocities(
    env: "ManagerBasedRLEnv",
    command_name: str,
    asset_cfg: "SceneEntityCfg | None" = None,
    ema_tau: float = 0.8,
    cmd_reset_eps: float = 0.005,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shared per-env causal EMA of body (vx, vy) and yaw rate wz, updated strictly once per step.

    Legged lateral/rotational stepping on fixed-orientation wheels is pulsatile (instantaneous
    vy(t) swings +-0.15 m/s around a 0.050 m/s mean). Filtering over ``ema_tau`` (~0.8 s) aligns
    low-speed rewards with physical steady-state velocity while rejecting true average overspeed
    and resetting cleanly on episode reset (``episode_length_buf <= 1``) or command resample
    (``||cmd - prev_cmd|| > cmd_reset_eps``).
    """
    asset = env.scene[asset_cfg.name if asset_cfg is not None else "robot"]
    v_xy = asset.data.root_lin_vel_b[:, :2]
    wz = asset.data.root_ang_vel_b[:, 2]
    if float(ema_tau) <= 0.0:
        return v_xy, wz

    cmd = env.command_manager.get_command(command_name)
    step_id = getattr(env, "common_step_counter", None)
    ep_len = getattr(env, "episode_length_buf", None)
    step_dt = float(getattr(env, "step_dt", 0.02))
    alpha = min(max(step_dt / float(ema_tau), 1e-4), 1.0)

    cache_key = "_s10_vel_ema_cache"
    cache = getattr(env, cache_key, None)
    if cache is None or cache["v_xy"].shape != v_xy.shape or cache["v_xy"].device != v_xy.device:
        if ep_len is not None:
            fresh = ep_len <= 1
            v_init = torch.where(fresh.unsqueeze(1), alpha * v_xy.detach(), v_xy.detach().clone())
            w_init = torch.where(fresh, alpha * wz.detach(), wz.detach().clone())
        else:
            v_init = v_xy.detach().clone()
            w_init = wz.detach().clone()
        cache = {
            "v_xy": v_init,
            "wz": w_init,
            "prev_cmd": cmd.detach().clone(),
            "last_step": step_id,
        }
        setattr(env, cache_key, cache)
        return cache["v_xy"], cache["wz"]

    # Update strictly ONCE per env.common_step_counter even when 6+ reward terms query in one step
    if step_id is None or cache["last_step"] != step_id:
        cmd_changed = torch.linalg.norm(cmd - cache["prev_cmd"], dim=1) > float(cmd_reset_eps)
        if ep_len is not None:
            reset_mask = (ep_len <= 1) | cmd_changed
        else:
            reset_mask = cmd_changed

        v_prev = torch.where(reset_mask.unsqueeze(1), torch.zeros_like(cache["v_xy"]), cache["v_xy"])
        w_prev = torch.where(reset_mask, torch.zeros_like(cache["wz"]), cache["wz"])

        cache["v_xy"] = (1.0 - alpha) * v_prev + alpha * v_xy.detach()
        cache["wz"] = (1.0 - alpha) * w_prev + alpha * wz.detach()
        cache["prev_cmd"] = cmd.detach().clone()
        cache["last_step"] = step_id

    return cache["v_xy"], cache["wz"]


def track_lin_vel_xy_fine_exp(
    env: "ManagerBasedRLEnv",
    command_name: str,
    std: float = 0.032,
    min_cmd: float = 0.015,
    fade_start: float = 0.24,
    fade_end: float = 0.36,
    zero_baseline: bool = True,
    ema_tau: float = 0.8,
    neg_y_boost: float = 1.0,
    low_y_boost: float = 1.0,
    asset_cfg: "SceneEntityCfg | None" = None,
) -> torch.Tensor:
    """High-resolution zero-baseline EMA exponential tracking reward for low-speed linear commands.

    Subtracting ``exp(-||cmd||^2 / std^2)`` (clamped at 0) guarantees standing still at
    ``v = 0`` receives strictly ``0.0`` reward, while evaluating on the 0.8 s EMA velocity
    lets pulsatile legged stepping earn full tracking reward without punishing footstep peaks.
    Optional ``neg_y_boost`` (e.g. 1.35 for pure cmd_y in [-0.14, -0.025]) neutralizes S10's
    +5.73 cm left COM offset so -Y tracks symmetrically with +Y.
    """
    cmd = env.command_manager.get_command(command_name)
    lin_cmd_norm = torch.linalg.norm(cmd[:, :2], dim=1)

    active = (lin_cmd_norm >= min_cmd).float()
    fade = 1.0 - smoothstep(lin_cmd_norm, fade_start, fade_end)
    gate = active * fade

    if float(low_y_boost) != 1.0 or float(neg_y_boost) != 1.0:
        abs_y = torch.abs(cmd[:, 1])
        pure_y = (torch.abs(cmd[:, 0]) < 0.015) & (torch.abs(cmd[:, 2]) < 0.015)
        boost = torch.ones_like(gate)
        if float(low_y_boost) != 1.0:
            in_low_y = pure_y & (abs_y >= 0.025) & (abs_y <= 0.09)
            boost = torch.where(in_low_y, boost * float(low_y_boost), boost)
        if float(neg_y_boost) != 1.0:
            in_neg_y = pure_y & (cmd[:, 1] <= -0.025) & (cmd[:, 1] >= -0.14)
            boost = torch.where(in_neg_y, boost * float(neg_y_boost), boost)
        gate = gate * boost

    v_xy, _ = _get_ema_base_velocities(env, command_name, asset_cfg=asset_cfg, ema_tau=ema_tau)
    inv_var = 1.0 / (max(std, 1e-4) ** 2)
    err_sq = torch.sum(torch.square(cmd[:, :2] - v_xy), dim=1)
    raw = torch.exp(-err_sq * inv_var)
    if zero_baseline:
        base = torch.exp(-torch.square(lin_cmd_norm) * inv_var)
        val = torch.clamp(raw - base, min=0.0)
    else:
        val = raw
    return val * gate


def track_ang_vel_z_fine_exp(
    env: "ManagerBasedRLEnv",
    command_name: str,
    std: float = 0.032,
    min_cmd: float = 0.015,
    fade_start: float = 0.38,
    fade_end: float = 0.54,
    zero_baseline: bool = True,
    ema_tau: float = 0.8,
    asset_cfg: "SceneEntityCfg | None" = None,
) -> torch.Tensor:
    """High-resolution zero-baseline EMA exponential tracking reward for low-speed yaw commands."""
    cmd = env.command_manager.get_command(command_name)
    ang_cmd_abs = torch.abs(cmd[:, 2])

    active = (ang_cmd_abs >= min_cmd).float()
    fade = 1.0 - smoothstep(ang_cmd_abs, fade_start, fade_end)
    gate = active * fade

    _, wz = _get_ema_base_velocities(env, command_name, asset_cfg=asset_cfg, ema_tau=ema_tau)
    inv_var = 1.0 / (max(std, 1e-4) ** 2)
    err_sq = torch.square(cmd[:, 2] - wz)
    raw = torch.exp(-err_sq * inv_var)
    if zero_baseline:
        base = torch.exp(-torch.square(ang_cmd_abs) * inv_var)
        val = torch.clamp(raw - base, min=0.0)
    else:
        val = raw
    return val * gate


def low_speed_progress_alignment(
    env: "ManagerBasedRLEnv",
    command_name: str,
    min_cmd: float = 0.015,
    fade_start: float = 0.28,
    fade_end: float = 0.42,
    ang_fade_start: float | None = None,
    ang_fade_end: float | None = None,
    overspeed_margin: float = 1.08,
    overspeed_slope: float = 0.8,
    ema_tau: float = 0.8,
    neg_y_boost: float = 1.0,
    low_y_boost: float = 1.0,
    asset_cfg: "SceneEntityCfg | None" = None,
) -> torch.Tensor:
    """EMA direction-signed progress ratio reward preventing half-speed stagnation under stiction.

    Evaluated on the causal 0.8 s EMA velocity so pulsatile footstep peaks are never punished as
    overspeed while true average overspeed (> 108% of commanded speed) is still cleanly rejected.
    """
    cmd = env.command_manager.get_command(command_name)
    v_xy, wz = _get_ema_base_velocities(env, command_name, asset_cfg=asset_cfg, ema_tau=ema_tau)

    a_start = float(fade_start if ang_fade_start is None else ang_fade_start)
    a_end = float(fade_end if ang_fade_end is None else ang_fade_end)

    # Linear component
    lin_norm = torch.linalg.norm(cmd[:, :2], dim=1)
    lin_active = (lin_norm >= min_cmd).float() * (1.0 - smoothstep(lin_norm, fade_start, fade_end))
    safe_lin = torch.clamp(lin_norm, min=1e-4)
    v_proj = torch.sum(v_xy * cmd[:, :2], dim=1) / safe_lin
    lin_ratio = v_proj / safe_lin
    lin_score = torch.clamp(lin_ratio, min=-0.5, max=1.0) - float(overspeed_slope) * torch.clamp(
        lin_ratio - float(overspeed_margin), min=0.0, max=2.0
    )

    if float(low_y_boost) != 1.0 or float(neg_y_boost) != 1.0:
        abs_y = torch.abs(cmd[:, 1])
        pure_y = (torch.abs(cmd[:, 0]) < 0.015) & (torch.abs(cmd[:, 2]) < 0.015)
        y_boost = torch.ones_like(lin_score)
        if float(low_y_boost) != 1.0:
            in_low_y = pure_y & (abs_y >= 0.025) & (abs_y <= 0.09)
            y_boost = torch.where(in_low_y, y_boost * float(low_y_boost), y_boost)
        if float(neg_y_boost) != 1.0:
            in_neg_y = pure_y & (cmd[:, 1] <= -0.025) & (cmd[:, 1] >= -0.14)
            y_boost = torch.where(in_neg_y, y_boost * float(neg_y_boost), y_boost)
        lin_score = lin_score * y_boost

    # Angular component
    ang_abs = torch.abs(cmd[:, 2])
    ang_active = (ang_abs >= min_cmd).float() * (1.0 - smoothstep(ang_abs, a_start, a_end))
    safe_ang = torch.clamp(ang_abs, min=1e-4)
    w_proj = wz * torch.sign(cmd[:, 2])
    ang_ratio = w_proj / safe_ang
    ang_score = torch.clamp(ang_ratio, min=-0.5, max=1.0) - float(overspeed_slope) * torch.clamp(
        ang_ratio - float(overspeed_margin), min=0.0, max=2.0
    )

    denom = torch.clamp(lin_active + ang_active, min=1.0)
    return (lin_active * lin_score + ang_active * ang_score) / denom


def low_speed_yaw_diff_wheel_exp(
    env: "ManagerBasedRLEnv",
    command_name: str,
    wheel_asset_cfg: "SceneEntityCfg",
    height_sensor_cfg: "SceneEntityCfg | None" = None,
    w_min: float = 0.015,
    w_fade_start: float = 0.16,
    w_fade_end: float = 0.28,
    lin_cmd_max: float = 0.015,
    diff_gain: float = 14.0,
    diff_std: float = 0.65,
    sum_std: float = 0.25,
    flat_span_max: float = 0.08,
) -> torch.Tensor:
    """Zero-baseline differential-wheel steering reward for sustained flat pure low-speed yaw.

    Verified S10 kinematics (wheel joint axis = (0,-1,0), r = 0.081m, W ~ 0.45m):
      - Forward +vx corresponds to dq_wheel < 0.
      - CCW +wz requires left wheels (fl, hl) > 0 and right wheels (fr, hr) < 0, i.e.
        ``dq_left - dq_right ~ +diff_gain * cmd_wz`` with ``dq_left + dq_right ~ 0`` (zero vx!).
    Subtracts the standstill (dq_diff = 0) baseline so sitting still earns strictly 0.0,
    unlocking a smooth, sustained, low-heat differential-wheel yaw limit cycle at +-0.05 rad/s.
    Requires ``preserve_order=True`` on ``wheel_asset_cfg`` ordered [fl, fr, hl, hr].
    """
    asset = env.scene[wheel_asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    lin_norm = torch.linalg.norm(cmd[:, :2], dim=1)
    ang_abs = torch.abs(cmd[:, 2])
    gate = (ang_abs >= float(w_min)) & (lin_norm < float(lin_cmd_max))
    if height_sensor_cfg is not None:
        hs = env.scene[height_sensor_cfg.name]
        rays = hs.data.ray_hits_w[..., 2]
        valid = torch.isfinite(rays) & (torch.abs(rays) <= 1e6)
        safe = torch.where(valid, rays, torch.zeros_like(rays))
        h_span = torch.amax(safe, dim=1) - torch.amin(safe, dim=1)
        gate = gate & (h_span < float(flat_span_max))

    fade = 1.0 - smoothstep(ang_abs, w_fade_start, w_fade_end)
    dq_w = asset.data.joint_vel[:, wheel_asset_cfg.joint_ids]
    dq_left = 0.5 * (dq_w[:, 0] + dq_w[:, 2])
    dq_right = 0.5 * (dq_w[:, 1] + dq_w[:, 3])
    dq_diff = dq_left - dq_right
    dq_mean = 0.5 * (dq_left + dq_right)

    diff_target = float(diff_gain) * cmd[:, 2]
    inv_d = 1.0 / (max(float(diff_std), 1e-4) ** 2)
    raw_d = torch.exp(-torch.square(dq_diff - diff_target) * inv_d)
    base_d = torch.exp(-torch.square(diff_target) * inv_d)
    norm_denom = torch.clamp(1.0 - base_d, min=1e-4)
    diff_score = torch.clamp(raw_d - base_d, min=0.0) / norm_denom

    mean_score = torch.exp(-torch.square(dq_mean) / (max(float(sum_std), 1e-4) ** 2))
    return diff_score * mean_score * gate.float() * fade


# ---------------------------------------------------------------------------
# 4. Pure-axis yaw decoupling & orthogonal drift suppression (crushes PR #47)
# ---------------------------------------------------------------------------

def pure_axis_yaw_decoupling_exp(
    env: "ManagerBasedRLEnv",
    command_name: str,
    std: float = 0.015,
    lin_cmd_min: float = 0.015,
    lin_cmd_fade_start: float = 0.16,
    lin_cmd_fade_end: float = 0.28,
    ang_cmd_max: float = 0.01,
    lateral_boost: float = 1.5,
    min_upright_gz: float = 0.97,
    flat_span_max: float = 0.04,
    ema_tau: float = 0.8,
    height_sensor_cfg: "SceneEntityCfg | None" = None,
    asset_cfg: "SceneEntityCfg | None" = None,
) -> torch.Tensor:
    """Sharp exp bonus for near-zero net EMA yaw rate (< 0.005 rad/s) on flat low-speed pure X/Y."""
    asset = env.scene[asset_cfg.name if asset_cfg is not None else "robot"]
    cmd = env.command_manager.get_command(command_name)
    lin_norm = torch.linalg.norm(cmd[:, :2], dim=1)
    gate = (lin_norm >= lin_cmd_min) & (torch.abs(cmd[:, 2]) < ang_cmd_max)
    if hasattr(asset.data, "projected_gravity_b"):
        gate = gate & ((-asset.data.projected_gravity_b[:, 2]) >= float(min_upright_gz))
    if height_sensor_cfg is not None:
        hs = env.scene[height_sensor_cfg.name]
        rays = hs.data.ray_hits_w[..., 2]
        valid = torch.isfinite(rays) & (torch.abs(rays) <= 1e6)
        safe = torch.where(valid, rays, torch.zeros_like(rays))
        h_span = torch.amax(safe, dim=1) - torch.amin(safe, dim=1)
        gate = gate & (h_span < float(flat_span_max))
    fade = 1.0 - smoothstep(lin_norm, lin_cmd_fade_start, lin_cmd_fade_end)

    is_pure_y = (torch.abs(cmd[:, 1]) >= lin_cmd_min) & (torch.abs(cmd[:, 0]) < ang_cmd_max)
    boost = torch.where(is_pure_y, torch.full_like(lin_norm, float(lateral_boost)), torch.ones_like(lin_norm))

    # Evaluate on causal 0.8 s EMA velocity so zero-mean AC stepping wobble is not punished
    # while true net DC yaw coupling (> 3 deg/10s) is sharply suppressed!
    v_xy, wz = _get_ema_base_velocities(env, command_name, asset_cfg=asset_cfg, ema_tau=ema_tau)
    safe_lin = torch.clamp(lin_norm, min=1e-4)
    v_proj = torch.sum(v_xy * cmd[:, :2], dim=1) / safe_lin
    ratio = v_proj / safe_lin
    progress_gate = torch.clamp(ratio / 0.5, min=0.0, max=1.0) * (1.0 - smoothstep(ratio, 1.35, 2.2))

    return torch.exp(-torch.square(wz) / max(std, 1e-4) ** 2) * gate.float() * fade * boost * progress_gate


def pure_axis_yaw_huber_penalty(
    env: "ManagerBasedRLEnv",
    command_name: str,
    huber_eps: float = 0.002,
    deadband: float = 0.003,
    lin_cmd_min: float = 0.015,
    lin_cmd_fade_start: float = 0.16,
    lin_cmd_fade_end: float = 0.28,
    ang_cmd_max: float = 0.01,
    lateral_boost: float = 1.5,
    min_upright_gz: float = 0.97,
    flat_span_max: float = 0.04,
    ema_tau: float = 0.8,
    prog_floor: float = 0.20,
    height_sensor_cfg: "SceneEntityCfg | None" = None,
    asset_cfg: "SceneEntityCfg | None" = None,
) -> torch.Tensor:
    """Deadbanded C1 Huber penalty on net EMA yaw coupling during flat low-speed pure X/Y commands."""
    asset = env.scene[asset_cfg.name if asset_cfg is not None else "robot"]
    cmd = env.command_manager.get_command(command_name)
    lin_norm = torch.linalg.norm(cmd[:, :2], dim=1)
    gate = (lin_norm >= lin_cmd_min) & (torch.abs(cmd[:, 2]) < ang_cmd_max)
    if hasattr(asset.data, "projected_gravity_b"):
        gate = gate & ((-asset.data.projected_gravity_b[:, 2]) >= float(min_upright_gz))
    if height_sensor_cfg is not None:
        hs = env.scene[height_sensor_cfg.name]
        rays = hs.data.ray_hits_w[..., 2]
        valid = torch.isfinite(rays) & (torch.abs(rays) <= 1e6)
        safe = torch.where(valid, rays, torch.zeros_like(rays))
        h_span = torch.amax(safe, dim=1) - torch.amin(safe, dim=1)
        gate = gate & (h_span < float(flat_span_max))
    fade = 1.0 - smoothstep(lin_norm, lin_cmd_fade_start, lin_cmd_fade_end)

    is_pure_y = (torch.abs(cmd[:, 1]) >= lin_cmd_min) & (torch.abs(cmd[:, 0]) < ang_cmd_max)
    boost = torch.where(is_pure_y, torch.full_like(lin_norm, float(lateral_boost)), torch.ones_like(lin_norm))

    v_xy, wz = _get_ema_base_velocities(env, command_name, asset_cfg=asset_cfg, ema_tau=ema_tau)
    safe_lin = torch.clamp(lin_norm, min=1e-4)
    v_proj = torch.sum(v_xy * cmd[:, :2], dim=1) / safe_lin
    progress_gate = torch.clamp(v_proj / (0.5 * safe_lin), min=0.0, max=1.0)
    prog_scale = float(prog_floor) + (1.0 - float(prog_floor)) * progress_gate

    wz_excess = torch.clamp(torch.abs(wz) - float(deadband), min=0.0)
    huber = torch.sqrt(torch.square(wz_excess) + huber_eps**2) - huber_eps
    return huber * gate.float() * fade * boost * prog_scale


def pure_axis_orthogonal_vel_exp(
    env: "ManagerBasedRLEnv",
    command_name: str,
    std_lin: float = 0.020,
    std_yaw_xy: float = 0.022,
    active_min: float = 0.015,
    fade_start: float = 0.16,
    fade_end: float = 0.28,
    zero_max: float = 0.01,
    flat_span_max: float = 0.04,
    ema_tau: float = 0.8,
    height_sensor_cfg: "SceneEntityCfg | None" = None,
    asset_cfg: "SceneEntityCfg | None" = None,
) -> torch.Tensor:
    """Progress-gated EMA orthogonal drift suppression during flat low-speed pure X/Y/Yaw."""
    cmd = env.command_manager.get_command(command_name)
    v_xy, wz = _get_ema_base_velocities(env, command_name, asset_cfg=asset_cfg, ema_tau=ema_tau)
    cmd_mag = torch.maximum(torch.linalg.norm(cmd[:, :2], dim=1), torch.abs(cmd[:, 2]))
    fade = 1.0 - smoothstep(cmd_mag, fade_start, fade_end)

    flat_ok = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    if height_sensor_cfg is not None:
        hs = env.scene[height_sensor_cfg.name]
        rays = hs.data.ray_hits_w[..., 2]
        valid = torch.isfinite(rays) & (torch.abs(rays) <= 1e6)
        safe = torch.where(valid, rays, torch.zeros_like(rays))
        h_span = torch.amax(safe, dim=1) - torch.amin(safe, dim=1)
        flat_ok = h_span < float(flat_span_max)

    pure_x = flat_ok & (torch.abs(cmd[:, 0]) >= active_min) & (torch.abs(cmd[:, 1]) < zero_max) & (torch.abs(cmd[:, 2]) < zero_max)
    pure_y = flat_ok & (torch.abs(cmd[:, 1]) >= active_min) & (torch.abs(cmd[:, 0]) < zero_max) & (torch.abs(cmd[:, 2]) < zero_max)
    pure_w = flat_ok & (torch.abs(cmd[:, 2]) >= active_min) & (torch.linalg.norm(cmd[:, :2], dim=1) < zero_max)

    ratio_x = (v_xy[:, 0] * torch.sign(cmd[:, 0])) / torch.clamp(torch.abs(cmd[:, 0]), min=1e-4)
    ratio_y = (v_xy[:, 1] * torch.sign(cmd[:, 1])) / torch.clamp(torch.abs(cmd[:, 1]), min=1e-4)
    ratio_w = (wz * torch.sign(cmd[:, 2])) / torch.clamp(torch.abs(cmd[:, 2]), min=1e-4)
    prog_x = torch.clamp(ratio_x / 0.5, 0.0, 1.0) * (1.0 - smoothstep(ratio_x, 1.35, 2.2))
    prog_y = torch.clamp(ratio_y / 0.5, 0.0, 1.0) * (1.0 - smoothstep(ratio_y, 1.35, 2.2))
    prog_w = torch.clamp(ratio_w / 0.5, 0.0, 1.0) * (1.0 - smoothstep(ratio_w, 1.35, 2.2))

    r_x = torch.exp(-torch.square(v_xy[:, 1]) / max(std_lin, 1e-4) ** 2) * pure_x.float() * prog_x
    r_y = torch.exp(-torch.square(v_xy[:, 0]) / max(std_lin, 1e-4) ** 2) * pure_y.float() * prog_y
    r_w = torch.exp(-torch.sum(torch.square(v_xy), dim=1) / max(std_yaw_xy, 1e-4) ** 2) * pure_w.float() * prog_w
    return (r_x + r_y + r_w) * fade


# ---------------------------------------------------------------------------
# 5. Factory-referenced 16-DOF per-joint thermal ceiling (no load migration!)
# ---------------------------------------------------------------------------

# Official factory 39-scenario overall_non_stress RMS torque (Nm) in exact policy_order
# (requires preserve_order=True on leg_asset_cfg and wheel_asset_cfg):
# [fl_hipx, fl_hipy, fl_knee, fr_hipx, fr_hipy, fr_knee,
#  hl_hipx, hl_hipy, hl_knee, hr_hipx, hr_hipy, hr_knee,
#  fl_wheel, fr_wheel, hl_wheel, hr_wheel]
_FACTORY_LEG_TORQUE_REF = (7.10, 6.39, 4.74, 4.87, 4.26, 4.00, 7.25, 5.76, 4.45, 4.37, 5.29, 3.60)
_FACTORY_WHEEL_TORQUE_REF = (1.42, 1.09, 1.27, 1.43)


def joint_torque_per_joint_balance(
    env: "ManagerBasedRLEnv",
    leg_asset_cfg: "SceneEntityCfg",
    wheel_asset_cfg: "SceneEntityCfg",
    leg_torque_ref: tuple[float, ...] = _FACTORY_LEG_TORQUE_REF,
    wheel_torque_ref: tuple[float, ...] = _FACTORY_WHEEL_TORQUE_REF,
    headroom_ratio: float = 0.92,
    max_excess_clip: float = 2.0,
    height_sensor_cfg: "SceneEntityCfg | None" = None,
    rough_span_threshold: float = 0.04,
    rough_attenuation: float = 0.2,
    command_name: str | None = None,
    low_y_attenuation: float = 1.0,
) -> torch.Tensor:
    """Factory-referenced 16-joint thermal ceiling hinge preventing single-joint load migration.

    Normalizes each of the 16 joints by its own factory RMS torque budget (respecting S10's
    natural +5.73 cm left COM offset on fl/hl_hipx so load is NEVER pushed onto hl_hipy!),
    penalizes only excess above ``headroom_ratio * tau_ref_j``, attenuates on obstacles
    (``h_span > rough_span_threshold``), and optionally attenuates on pure low-Y stepping
    (``|cmd_y| in [0.02, 0.20]``) so cooling thermal never starves 0.05 lateral stepping.
    """
    asset = env.scene[leg_asset_cfg.name]
    tau_leg = torch.abs(asset.data.applied_torque[:, leg_asset_cfg.joint_ids])
    tau_wheel = torch.abs(asset.data.applied_torque[:, wheel_asset_cfg.joint_ids])

    ref_leg = torch.tensor(leg_torque_ref, device=env.device, dtype=tau_leg.dtype).unsqueeze(0)
    ref_wheel = torch.tensor(wheel_torque_ref, device=env.device, dtype=tau_wheel.dtype).unsqueeze(0)
    if ref_leg.shape[1] != tau_leg.shape[1]:
        ref_leg = torch.full_like(tau_leg[:1], 6.0)
    if ref_wheel.shape[1] != tau_wheel.shape[1]:
        ref_wheel = torch.full_like(tau_wheel[:1], 1.2)

    ratio = torch.cat((tau_leg / ref_leg, tau_wheel / ref_wheel), dim=1)
    excess = torch.clamp(ratio - float(headroom_ratio), min=0.0, max=float(max_excess_clip))
    excess_sq = torch.square(excess)
    penalty = torch.amax(excess_sq, dim=1) + torch.mean(excess_sq, dim=1)

    if height_sensor_cfg is not None:
        hs = env.scene[height_sensor_cfg.name]
        rays = hs.data.ray_hits_w[..., 2]
        valid = torch.isfinite(rays) & (torch.abs(rays) <= 1e6)
        safe = torch.where(valid, rays, torch.zeros_like(rays))
        h_span = torch.amax(safe, dim=1) - torch.amin(safe, dim=1)
        scale = torch.where(
            h_span > float(rough_span_threshold),
            torch.full_like(penalty, float(rough_attenuation)),
            torch.ones_like(penalty),
        )
        penalty = penalty * scale

    if command_name is not None and float(low_y_attenuation) < 1.0:
        cmd = env.command_manager.get_command(command_name)
        abs_y = torch.abs(cmd[:, 1])
        is_low_y = (abs_y >= 0.02) & (abs_y <= 0.20) & (torch.abs(cmd[:, 0]) < 0.02) & (torch.abs(cmd[:, 2]) < 0.02)
        y_scale = torch.where(is_low_y, torch.full_like(penalty, float(low_y_attenuation)), torch.ones_like(penalty))
        penalty = penalty * y_scale

    return penalty * get_gait_level_tensor(env)


def feet_air_time_low_y_yaw(
    env: "ManagerBasedRLEnv",
    command_name: str,
    sensor_cfg: "SceneEntityCfg",
    min_air_time: float = 0.04,
    max_reward_air_time: float = 0.22,
    max_valid_air_time: float = 0.45,
    y_min: float = 0.015,
    y_max: float = 0.32,
    w_min: float = 0.015,
    w_max: float = 0.42,
    x_max: float = 0.02,
) -> torch.Tensor:
    """Touchdown stepping catalyst strictly for low-speed pure Y and pure Yaw commands.

    Fixed X-aligned wheels cannot generate lateral vy without breaking static contact via gentle
    alternating micro-steps. Rewards clean touchdowns with air time in [0.04, 0.22] s while
    staying strictly 0 for zero-cmd, pure X, nominal/high speeds, and obstacles.
    """
    cmd = env.command_manager.get_command(command_name)
    abs_x = torch.abs(cmd[:, 0])
    abs_y = torch.abs(cmd[:, 1])
    abs_w = torch.abs(cmd[:, 2])
    gate_y = (abs_y >= y_min) & (abs_y <= y_max) & (abs_x < x_max) & (abs_w < 0.02)
    gate_w = (abs_w >= w_min) & (abs_w <= w_max) & (torch.linalg.norm(cmd[:, :2], dim=1) < x_max)
    gate = (gate_y | gate_w).float()

    contact_sensor = env.scene.sensors[sensor_cfg.name]
    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids].float()
    last_air = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    valid = (last_air >= float(min_air_time)) & (last_air <= float(max_valid_air_time))
    step_bonus = torch.clamp(last_air - float(min_air_time), min=0.0, max=float(max_reward_air_time - min_air_time))
    return torch.sum(first_contact * valid.float() * step_bonus, dim=1) * gate


def low_speed_y_yaw_stepping_catalyst(
    env: "ManagerBasedRLEnv",
    command_name: str,
    sensor_cfg: "SceneEntityCfg",
    asset_cfg: "SceneEntityCfg",
    group_a_body_names: list[str],
    group_b_body_names: list[str],
    y_min: float = 0.015,
    y_max: float = 0.42,
    w_min: float = 0.015,
    w_max: float = 0.60,
    ortho_max: float = 0.03,
    low_target_height: float = 0.018,
    high_target_height: float = 0.045,
    min_grounded_force: float = 20.0,
    min_deficit_scale: float = 0.25,
) -> torch.Tensor:
    """Dense, continuous diagonal unloading + smooth clearance catalyst for low-speed Y & Yaw.

    Eliminates the zero-gradient plateau of static 4-wheel contact by rewarding:
      1. Diagonal ground-reaction-force asymmetry ``|F_a - F_b| / (F_a + F_b)`` (nonzero from
         the first Newton of trot-phase weight shift, strictly invariant to left/right rolling!).
      2. Smooth diagonal foot clearance ramp ``clamp(dz / target_h, 0, 1)`` (nonzero from 1 mm).
    Attenuated by tracking deficit so once velocity reaches target, it maintains a gentle
    stepping rhythm without wasteful stomping or motor heating.
    """
    cache_key = "_low_speed_y_yaw_stepping_catalyst_cache"
    if not hasattr(env, cache_key):
        _sensor = env.scene.sensors[sensor_cfg.name]
        _asset = env.scene[asset_cfg.name]
        setattr(
            env,
            cache_key,
            {
                "group_a_sensor_ids": [_sensor.find_bodies(n)[0][0] for n in group_a_body_names],
                "group_b_sensor_ids": [_sensor.find_bodies(n)[0][0] for n in group_b_body_names],
                "group_a_body_ids": [_asset.find_bodies(n)[0][0] for n in group_a_body_names],
                "group_b_body_ids": [_asset.find_bodies(n)[0][0] for n in group_b_body_names],
            },
        )
    cache = getattr(env, cache_key)
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    asset = env.scene[asset_cfg.name]

    cmd = env.command_manager.get_command(command_name)
    abs_x = torch.abs(cmd[:, 0])
    abs_y = torch.abs(cmd[:, 1])
    abs_w = torch.abs(cmd[:, 2])
    lin_xy_norm = torch.linalg.norm(cmd[:, :2], dim=1)

    gate_y = (abs_y >= y_min) & (abs_y <= y_max) & (abs_x < ortho_max) & (abs_w < ortho_max)
    gate_w = (abs_w >= w_min) & (abs_w <= w_max) & (lin_xy_norm < ortho_max)
    gate = gate_y | gate_w

    # Velocity deficit modulation on EMA velocity: full 1.0 when stuck at 0, tapering to min_deficit_scale at >= 85%
    v_xy_ema, wz_ema = _get_ema_base_velocities(env, command_name, asset_cfg=asset_cfg, ema_tau=0.8)
    vy = v_xy_ema[:, 1]
    wz = wz_ema
    y_ratio = (vy * torch.sign(cmd[:, 1])) / torch.clamp(abs_y, min=1e-4)
    w_ratio = (wz * torch.sign(cmd[:, 2])) / torch.clamp(abs_w, min=1e-4)
    ratio = torch.where(gate_y, y_ratio, w_ratio)
    deficit = torch.clamp(1.0 - ratio / 0.85, min=float(min_deficit_scale), max=1.0)

    # Smooth diagonal foot clearance ramp ONLY (static 4-wheel leaning earns strictly 0.0!)
    cmd_mag = torch.where(gate_y, abs_y, abs_w)
    blend = smoothstep(cmd_mag, 0.05, 0.35)
    target_h = float(low_target_height) + (float(high_target_height) - float(low_target_height)) * blend

    contact_time = contact_sensor.data.current_contact_time
    group_a_contact = contact_time[:, cache["group_a_sensor_ids"]] > 0
    group_b_contact = contact_time[:, cache["group_b_sensor_ids"]] > 0
    group_a_all = group_a_contact.all(dim=1).float()
    group_b_all = group_b_contact.all(dim=1).float()
    group_b_lifted = (~group_b_contact).any(dim=1).float()
    group_a_lifted = (~group_a_contact).any(dim=1).float()

    mean_z_a = asset.data.body_pos_w[:, cache["group_a_body_ids"], 2].mean(dim=1)
    mean_z_b = asset.data.body_pos_w[:, cache["group_b_body_ids"], 2].mean(dim=1)
    clear_a = torch.clamp((mean_z_b - mean_z_a) / target_h, min=0.0, max=1.0) * group_a_all * group_b_lifted
    clear_b = torch.clamp((mean_z_a - mean_z_b) / target_h, min=0.0, max=1.0) * group_b_all * group_a_lifted
    clearance = torch.maximum(clear_a, clear_b)

    return clearance * deficit * gate.float() * get_gait_level_tensor(env)


# ---------------------------------------------------------------------------
# 6. Fixed adaptive rotation gait (Bug #4 fix) + anti-lift pure-X wheel rolling
# ---------------------------------------------------------------------------

def rotation_gait_status_s10(
    env: "ManagerBasedRLEnv",
    command_name: str,
    sensor_cfg: "SceneEntityCfg",
    asset_cfg: "SceneEntityCfg",
    group_a_body_names: list[str],
    group_b_body_names: list[str],
    low_target_height: float = 0.022,
    high_target_height: float = 0.05,
    lin_vel_threshold: float = 0.5,
    ang_vel_threshold: float = 0.025,
    low_yaw_scale: float = 0.35,
) -> torch.Tensor:
    """Adaptive diagonal alternation reward active from ``|wz| >= 0.025`` (fixing strict ``> 0.05``)."""
    cache_key = "_rotation_gait_status_s10_cache"
    if not hasattr(env, cache_key):
        _sensor = env.scene.sensors[sensor_cfg.name]
        _asset = env.scene[asset_cfg.name]
        setattr(
            env,
            cache_key,
            {
                "group_a_sensor_ids": [_sensor.find_bodies(n)[0][0] for n in group_a_body_names],
                "group_b_sensor_ids": [_sensor.find_bodies(n)[0][0] for n in group_b_body_names],
                "group_a_body_ids": [_asset.find_bodies(n)[0][0] for n in group_a_body_names],
                "group_b_body_ids": [_asset.find_bodies(n)[0][0] for n in group_b_body_names],
            },
        )
    cache = getattr(env, cache_key)
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    asset = env.scene[asset_cfg.name]

    command = env.command_manager.get_command(command_name)
    lin_vel_cmd = torch.linalg.norm(command[:, :2], dim=1)
    ang_vel_cmd = torch.abs(command[:, 2])
    gate = (lin_vel_cmd < lin_vel_threshold) & (ang_vel_cmd >= ang_vel_threshold)

    blend = smoothstep(ang_vel_cmd, 0.05, 0.25)
    target_h = float(low_target_height) + (float(high_target_height) - float(low_target_height)) * blend
    scale = float(low_yaw_scale) + (1.0 - float(low_yaw_scale)) * blend

    contact_time = contact_sensor.data.current_contact_time
    group_a_contact = contact_time[:, cache["group_a_sensor_ids"]] > 0
    group_b_contact = contact_time[:, cache["group_b_sensor_ids"]] > 0

    mean_z_a = asset.data.body_pos_w[:, cache["group_a_body_ids"], 2].mean(dim=1)
    mean_z_b = asset.data.body_pos_w[:, cache["group_b_body_ids"], 2].mean(dim=1)

    pattern_1 = group_a_contact.all(dim=1).float() * torch.clamp((mean_z_b - mean_z_a) / target_h, min=0.0, max=1.0)
    pattern_2 = group_b_contact.all(dim=1).float() * torch.clamp((mean_z_a - mean_z_b) / target_h, min=0.0, max=1.0)

    reward = torch.maximum(pattern_1, pattern_2) * gate.float() * scale
    return reward * get_gait_level_tensor(env)


class RotationGaitSymmetryS10(ManagerTermBase):
    """Symmetric contact duty-cycle reward for S10 active on low/nominal Yaw and optional low Y."""

    def __init__(self, cfg: "RewTerm", env: "ManagerBasedRLEnv"):
        super().__init__(cfg, env)
        self.command_name: str = cfg.params["command_name"]
        self.lin_vel_threshold: float = cfg.params["lin_vel_threshold"]
        self.ang_vel_threshold: float = cfg.params["ang_vel_threshold"]
        self.target_duty: float = cfg.params["target_duty"]
        self.std: float = cfg.params["std"]
        self.low_yaw_scale: float = float(cfg.params.get("low_yaw_scale", 0.35))
        self.include_low_y: bool = bool(cfg.params.get("include_low_y", False))
        self.low_y_min: float = float(cfg.params.get("low_y_min", 0.015))
        self.low_y_max: float = float(cfg.params.get("low_y_max", 0.36))
        self.low_y_ortho_max: float = float(cfg.params.get("low_y_ortho_max", 0.03))
        self.window_s: float = float(cfg.params.get("window_s", 5.0))

        self.contact_sensor = env.scene.sensors[cfg.params["sensor_cfg"].name]
        self.group_a_ids = [self.contact_sensor.find_bodies(n)[0][0] for n in cfg.params["group_a_body_names"]]
        self.group_b_ids = [self.contact_sensor.find_bodies(n)[0][0] for n in cfg.params["group_b_body_names"]]

        self.buffer_size = max(int(self.window_s / env.step_dt), 1)
        self.all_ids = self.group_a_ids + self.group_b_ids
        self.contact_buffer = torch.zeros(env.num_envs, len(self.all_ids), self.buffer_size, device=env.device)
        self.buffer_idx = 0
        self.buffer_filled = False

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is not None and len(env_ids) > 0:
            self.contact_buffer[env_ids] = 0.0

    def __call__(
        self,
        env: "ManagerBasedRLEnv",
        command_name: str,
        sensor_cfg: "SceneEntityCfg",
        group_a_body_names: list[str],
        group_b_body_names: list[str],
        target_duty: float,
        std: float,
        lin_vel_threshold: float,
        ang_vel_threshold: float,
        low_yaw_scale: float = 0.35,
        include_low_y: bool = False,
        low_y_min: float = 0.015,
        low_y_max: float = 0.36,
        low_y_ortho_max: float = 0.03,
        window_s: float = 5.0,
    ) -> torch.Tensor:
        contact_time = self.contact_sensor.data.current_contact_time
        in_contact = (contact_time[:, self.all_ids] > 0).float()
        self.contact_buffer[:, :, self.buffer_idx] = in_contact
        self.buffer_idx = (self.buffer_idx + 1) % self.buffer_size
        if not self.buffer_filled and self.buffer_idx == 0:
            self.buffer_filled = True

        command = env.command_manager.get_command(self.command_name)
        lin_vel_cmd = torch.linalg.norm(command[:, :2], dim=1)
        ang_vel_cmd = torch.abs(command[:, 2])
        gate_yaw = (lin_vel_cmd < self.lin_vel_threshold) & (ang_vel_cmd >= self.ang_vel_threshold)

        blend = smoothstep(ang_vel_cmd, 0.05, 0.25)
        scale = float(low_yaw_scale) + (1.0 - float(low_yaw_scale)) * blend

        if include_low_y or self.include_low_y:
            abs_x = torch.abs(command[:, 0])
            abs_y = torch.abs(command[:, 1])
            gate_y = (
                (abs_y >= float(low_y_min))
                & (abs_y <= float(low_y_max))
                & (abs_x < float(low_y_ortho_max))
                & (ang_vel_cmd < float(low_y_ortho_max))
            )
            y_blend = smoothstep(abs_y, 0.05, 0.25)
            y_scale = float(low_yaw_scale) + (1.0 - float(low_yaw_scale)) * y_blend
            gate = gate_yaw | gate_y
            scale = torch.where(gate_yaw, scale, y_scale)
        else:
            gate = gate_yaw

        num_a = len(self.group_a_ids)
        duty_a = self.contact_buffer[:, :num_a, :].mean(dim=(1, 2))
        duty_b = self.contact_buffer[:, num_a:, :].mean(dim=(1, 2))

        reward_a = torch.exp(-torch.square(duty_a - self.target_duty) / max(self.std, 1e-4) ** 2)
        reward_b = torch.exp(-torch.square(duty_b - self.target_duty) / max(self.std, 1e-4) ** 2)
        reward = reward_a * reward_b

        if not self.buffer_filled:
            reward = reward * (self.buffer_idx / self.buffer_size)

        return reward * gate.float() * scale * get_gait_level_tensor(env)


def anti_lift_low_speed_x_penalty(
    env: "ManagerBasedRLEnv",
    command_name: str,
    sensor_cfg: "SceneEntityCfg",
    height_sensor_cfg: "SceneEntityCfg | None" = None,
    x_min: float = 0.015,
    x_max: float = 0.20,
    ortho_max: float = 0.01,
    flat_span_max: float = 0.04,
) -> torch.Tensor:
    """Discourage unnecessary foot lifting during pure low-speed X wheel rolling on flat terrain."""
    cmd = env.command_manager.get_command(command_name)
    pure_low_x = (
        (torch.abs(cmd[:, 0]) >= x_min)
        & (torch.abs(cmd[:, 0]) <= x_max)
        & (torch.abs(cmd[:, 1]) < ortho_max)
        & (torch.abs(cmd[:, 2]) < ortho_max)
    )

    if height_sensor_cfg is not None:
        hs = env.scene[height_sensor_cfg.name]
        rays = hs.data.ray_hits_w[..., 2]
        valid = torch.isfinite(rays) & (torch.abs(rays) <= 1e6)
        safe = torch.where(valid, rays, torch.zeros_like(rays))
        h_span = torch.amax(safe, dim=1) - torch.amin(safe, dim=1)
        pure_low_x = pure_low_x & (h_span < flat_span_max)

    contact_sensor = env.scene.sensors[sensor_cfg.name]
    in_air = (contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids] <= 0.0).float()
    return torch.mean(in_air, dim=1) * pure_low_x.float()


# ---------------------------------------------------------------------------
# 7. Reward-level Frozen Factory Teacher Anchor (complements S10AnchoredPPO)
# ---------------------------------------------------------------------------

class FactoryTeacherActionAnchor(ManagerTermBase):
    """Reward-level smooth action-matching bonus toward the frozen official factory policy."""

    def __init__(self, cfg: "RewTerm", env: "ManagerBasedRLEnv"):
        super().__init__(cfg, env)
        onnx_path = cfg.params.get("teacher_onnx_path")
        self.teacher: FrozenFactoryTeacher | None = None
        if onnx_path:
            import os

            if os.path.isfile(onnx_path):
                self.teacher = FrozenFactoryTeacher(
                    onnx_path=onnx_path,
                    device=env.device,
                    cmd_x_low=float(cfg.params.get("cmd_x_low", 0.35)),
                    cmd_x_high=float(cfg.params.get("cmd_x_high", 0.50)),
                    cmd_y_low=float(cfg.params.get("cmd_y_low", 0.42)),
                    cmd_y_high=float(cfg.params.get("cmd_y_high", 0.52)),
                    cmd_w_low=float(cfg.params.get("cmd_w_low", 0.64)),
                    cmd_w_high=float(cfg.params.get("cmd_w_high", 0.80)),
                    terrain_low=float(cfg.params.get("terrain_low", 0.09)),
                    terrain_high=float(cfg.params.get("terrain_high", 0.17)),
                    zero_cmd_anchor=float(cfg.params.get("zero_cmd_anchor", 0.0)),
                    low_speed_terrain_scale=float(cfg.params.get("low_speed_terrain_scale", 0.0)),
                )

    def __call__(
        self,
        env: "ManagerBasedRLEnv",
        command_name: str,
        teacher_onnx_path: str | None = None,
        std: float = 0.35,
        cmd_x_low: float = 0.35,
        cmd_x_high: float = 0.50,
        cmd_y_low: float = 0.42,
        cmd_y_high: float = 0.52,
        cmd_w_low: float = 0.64,
        cmd_w_high: float = 0.80,
        terrain_low: float = 0.09,
        terrain_high: float = 0.17,
        zero_cmd_anchor: float = 0.0,
        low_speed_terrain_scale: float = 0.0,
        height_sensor_cfg: "SceneEntityCfg | None" = None,
    ) -> torch.Tensor:
        if self.teacher is None:
            return torch.zeros(env.num_envs, device=env.device)

        obs_buf = getattr(env, "obs_buf", None)
        if not isinstance(obs_buf, dict) or "policy" not in obs_buf:
            return torch.zeros(env.num_envs, device=env.device)
        obs_policy = obs_buf["policy"]
        if obs_policy is None or obs_policy.shape[-1] != 57:
            return torch.zeros(env.num_envs, device=env.device)

        terrain_roughness = None
        if height_sensor_cfg is not None:
            hs = env.scene[height_sensor_cfg.name]
            rays = hs.data.ray_hits_w[..., 2]
            valid = torch.isfinite(rays) & (torch.abs(rays) <= 1e6)
            safe = torch.where(valid, rays, torch.zeros_like(rays))
            terrain_roughness = torch.amax(safe, dim=1) - torch.amin(safe, dim=1)

        with torch.no_grad():
            teacher_actions = self.teacher.predict(obs_policy)
            # Use cmd slice directly from obs_policy (o_t) so alpha stays step-aligned with a_t
            cmd = obs_policy[:, 6:9]
            alpha = self.teacher.compute_anchor_weight(cmd, terrain_roughness=terrain_roughness)

        mse = torch.mean(torch.square(env.action_manager.action - teacher_actions), dim=1)
        valid_step = (env.episode_length_buf > 1).float()
        return alpha * torch.exp(-mse / max(std, 1e-3) ** 2) * valid_step


# ---------------------------------------------------------------------------
# 8. Dry Coulomb stiction DR event & low-speed-safe terrain curriculum
# ---------------------------------------------------------------------------

def randomize_joint_stiction(
    env: "ManagerBasedRLEnv",
    env_ids: torch.Tensor | None,
    asset_cfg: "SceneEntityCfg",
    stiction_range: tuple[float, float] = (0.0, 0.5),
    dynamic_ratio: float = 0.7,
    viscous_range: tuple[float, float] = (0.0, 0.0),
) -> None:
    """Randomize PhysX dry Coulomb joint stiction without adding artificial high-speed viscous drag.

    In Isaac Sim 5.x, IsaacLab's built-in ``randomize_joint_parameters`` sets ``viscous_friction_coeff``
    using the same ``friction_distribution_params`` range as static friction, which would add up to
    0.5 Nm/(rad/s) artificial drag to high-speed wheels. This S10-specific event sets static/dynamic
    Coulomb stiction cleanly while keeping viscous friction near zero.
    """
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)
    else:
        env_ids = env_ids.to(device=asset.device)

    if asset_cfg.joint_ids == slice(None):
        joint_ids = slice(None)
        num_joints = asset.num_joints
    else:
        joint_ids = torch.tensor(asset_cfg.joint_ids, dtype=torch.long, device=asset.device)
        num_joints = len(asset_cfg.joint_ids)

    n = len(env_ids)
    low, high = float(stiction_range[0]), float(stiction_range[1])
    static_f = torch.empty((n, num_joints), device=asset.device).uniform_(low, high).clamp(min=0.0)
    dynamic_f = (static_f * float(dynamic_ratio)).clamp(min=0.0)

    v_low, v_high = float(viscous_range[0]), float(viscous_range[1])
    if v_high > v_low:
        viscous_f = torch.empty((n, num_joints), device=asset.device).uniform_(v_low, v_high).clamp(min=0.0)
    else:
        viscous_f = torch.full((n, num_joints), max(v_low, 0.0), device=asset.device)

    sig = inspect.signature(asset.write_joint_friction_coefficient_to_sim)
    if "joint_dynamic_friction_coeff" in sig.parameters and "joint_viscous_friction_coeff" in sig.parameters:
        asset.write_joint_friction_coefficient_to_sim(
            joint_friction_coeff=static_f,
            joint_dynamic_friction_coeff=dynamic_f,
            joint_viscous_friction_coeff=viscous_f,
            joint_ids=joint_ids,
            env_ids=env_ids,
        )
    else:
        asset.write_joint_friction_coefficient_to_sim(
            joint_friction_coeff=static_f,
            joint_ids=joint_ids,
            env_ids=env_ids,
        )


def terrain_levels_vel_s10(
    env: "ManagerBasedRLEnv",
    env_ids: Sequence[int],
    asset_cfg: "SceneEntityCfg",
    min_eval_cmd: float = 0.30,
    min_gait_level_terrain: float = 3.0,
) -> torch.Tensor:
    """Low-speed-safe terrain curriculum: skips level demotion on low-speed/standing/pure-yaw envs."""
    asset = env.scene[asset_cfg.name]
    terrain = env.scene.terrain
    command = env.command_manager.get_command("base_velocity")

    cmd_xy_norm = torch.norm(command[env_ids, :2], dim=1)
    eligible = cmd_xy_norm >= float(min_eval_cmd)

    distance = torch.norm(asset.data.root_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1)
    move_up = eligible & (distance > terrain.cfg.terrain_generator.size[0] / 2)
    move_down = eligible & (distance < cmd_xy_norm * env.max_episode_length_s * 0.5) & (~move_up)

    terrain.update_env_origins(env_ids, move_up, move_down)

    mean_level = torch.mean(terrain.terrain_levels.float())
    # Preserve gait_level = 1.0 during warm-start fine-tuning so torque/smoothness penalties never collapse
    update_gait_level_from_terrain_mean(max(float(mean_level.item()), float(min_gait_level_terrain)))
    return mean_level
