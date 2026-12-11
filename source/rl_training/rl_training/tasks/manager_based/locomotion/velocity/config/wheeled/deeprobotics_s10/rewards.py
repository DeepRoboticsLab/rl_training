# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

from __future__ import annotations

import logging
from pathlib import Path

import torch
import torch.nn as nn

from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import ManagerTermBase, RewardTermCfg as RewTerm, SceneEntityCfg
from isaaclab.sensors import ContactSensor, RayCaster

from rl_training.tasks.manager_based.locomotion.velocity.mdp.rewards import (
    RotationGaitSymmetry,
    get_gait_level_tensor,
    joint_pos_penalty,
)

from .reward_math import (
    ThermalEmaTracker,
    compute_joint_pos_penalty_base,
    compute_low_speed_ang_vel_progress,
    compute_low_speed_ang_vel_z_exp,
    compute_low_speed_ang_vel_z_net,
    compute_low_speed_cross_axis_penalty,
    compute_low_speed_flat_orientation_l2,
    compute_low_speed_lin_vel_progress,
    compute_low_speed_lin_vel_xy_exp,
    compute_low_speed_lin_vel_xy_net,
    compute_low_speed_lin_vel_y_net,
    compute_non_stepping_feet_air_penalty,
    compute_pure_vy_wheel_vel_l2,
    compute_pure_wz_lin_vel_lock_exp,
    compute_smooth_diagonal_step_score,
    compute_stand_still_all_axes_penalty,
    compute_turn_side_relaxation_mask,
    compute_zero_cmd_vel_lock_exp,
    compute_zero_cmd_wheel_vel_l2,
)
from .symmetry import mirror_s10_actions, mirror_s10_policy_obs
from .warmstart_utils import extract_onnx_gemm_layers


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


def stand_still_all_axes(
    env: ManagerBasedRLEnv,
    command_name: str,
    command_threshold: float = 0.02,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize L1 leg pose deviation only when all 3 command components are below threshold."""
    asset: Articulation = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    return compute_stand_still_all_axes_penalty(
        joint_pos=asset.data.joint_pos[:, asset_cfg.joint_ids],
        default_joint_pos=asset.data.default_joint_pos[:, asset_cfg.joint_ids],
        cmd=cmd,
        command_threshold=command_threshold,
    )


def joint_pos_penalty_s10_lowspeed(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    stand_still_scale: float = 5.0,
    velocity_threshold: float = 0.5,
    command_threshold: float = 0.02,
    ang_cmd_threshold: float = 0.025,
    y_cmd_threshold: float = 0.025,
    xy_norm_max: float = 0.1,
    xz_norm_max: float = 0.1,
    turn_side_scale: float = 0.2,
    sensor_cfg: SceneEntityCfg | None = None,
    terrain_height_threshold: float = 0.06,
    high_terrain_penalty_scale: float = 0.1,
) -> torch.Tensor:
    """Posture penalty with low-speed deadzone removed (0.02 / 0.025 thresholds)."""
    asset: Articulation = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    reward = compute_joint_pos_penalty_base(
        joint_pos=asset.data.joint_pos[:, asset_cfg.joint_ids],
        default_joint_pos=asset.data.default_joint_pos[:, asset_cfg.joint_ids],
        cmd=cmd,
        body_lin_vel_xy=asset.data.root_lin_vel_b[:, :2],
        stand_still_scale=stand_still_scale,
        velocity_threshold=velocity_threshold,
        command_threshold=command_threshold,
    )

    reduced_gate = compute_turn_side_relaxation_mask(
        cmd=cmd,
        ang_cmd_threshold=ang_cmd_threshold,
        y_cmd_threshold=y_cmd_threshold,
        xy_norm_max=xy_norm_max,
        xz_norm_max=xz_norm_max,
    )
    reward = torch.where(reduced_gate, reward * turn_side_scale, reward)

    if sensor_cfg is not None:
        height_sensor: RayCaster = env.scene[sensor_cfg.name]
        ray_hits = height_sensor.data.ray_hits_w[..., 2]
        valid_hits = torch.isfinite(ray_hits) & (torch.abs(ray_hits) <= 1e6)
        valid_count = torch.sum(valid_hits, dim=1)
        safe_hits = torch.where(valid_hits, ray_hits, torch.zeros_like(ray_hits))
        terrain_height = torch.sum(safe_hits, dim=1) / torch.clamp(valid_count, min=1)
        terrain_height = terrain_height - env.scene.env_origins[:, 2]
        high_terrain = (terrain_height > terrain_height_threshold) & (valid_count > 0)
        reward = torch.where(high_terrain, reward * high_terrain_penalty_scale, reward)

    return reward


def track_lin_vel_xy_low_speed_exp(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    min_cmd: float = 0.02,
    max_cmd: float = 0.30,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Exponential linear XY tracking reward active in low-speed band."""
    asset: RigidObject = env.scene[asset_cfg.name]
    cmd_xy = env.command_manager.get_command(command_name)[:, :2]
    return compute_low_speed_lin_vel_xy_exp(
        cmd_xy=cmd_xy,
        lin_vel_xy=asset.data.root_lin_vel_b[:, :2],
        std=std,
        min_cmd=min_cmd,
        max_cmd=max_cmd,
    )


def track_ang_vel_z_low_speed_exp(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    min_cmd: float = 0.02,
    max_cmd: float = 0.30,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Exponential yaw rate tracking reward active in low-speed band."""
    asset: RigidObject = env.scene[asset_cfg.name]
    cmd_z = env.command_manager.get_command(command_name)[:, 2]
    return compute_low_speed_ang_vel_z_exp(
        cmd_z=cmd_z,
        ang_vel_z=asset.data.root_ang_vel_b[:, 2],
        std=std,
        min_cmd=min_cmd,
        max_cmd=max_cmd,
    )


def track_lin_vel_xy_low_speed_net(
    env: ManagerBasedRLEnv,
    command_name: str,
    min_cmd: float = 0.02,
    full_max_cmd: float = 0.25,
    fade_max_cmd: float = 0.45,
    sigma_floor: float = 0.06,
    sigma_rel: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Zero-baseline low-speed XY tracking reward with smooth fade-out."""
    asset: RigidObject = env.scene[asset_cfg.name]
    cmd_xy = env.command_manager.get_command(command_name)[:, :2]
    return compute_low_speed_lin_vel_xy_net(
        cmd_xy=cmd_xy,
        lin_vel_xy=asset.data.root_lin_vel_b[:, :2],
        min_cmd=min_cmd,
        full_max_cmd=full_max_cmd,
        fade_max_cmd=fade_max_cmd,
        sigma_floor=sigma_floor,
        sigma_rel=sigma_rel,
    )


def track_lin_vel_y_low_speed_net(
    env: ManagerBasedRLEnv,
    command_name: str,
    min_cmd: float = 0.02,
    full_max_cmd: float = 0.20,
    fade_max_cmd: float = 0.35,
    zero_tol: float = 0.05,
    sigma_floor: float = 0.05,
    sigma_rel: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Zero-baseline pure-lateral Y tracking reward active in low-speed band."""
    asset: RigidObject = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    return compute_low_speed_lin_vel_y_net(
        cmd=cmd,
        lin_vel_y=asset.data.root_lin_vel_b[:, 1],
        min_cmd=min_cmd,
        full_max_cmd=full_max_cmd,
        fade_max_cmd=fade_max_cmd,
        zero_tol=zero_tol,
        sigma_floor=sigma_floor,
        sigma_rel=sigma_rel,
    )


def track_ang_vel_z_low_speed_net(
    env: ManagerBasedRLEnv,
    command_name: str,
    min_cmd: float = 0.02,
    full_max_cmd: float = 0.25,
    fade_max_cmd: float = 0.45,
    sigma_floor: float = 0.06,
    pure_yaw_only: bool = False,
    zero_tol: float = 0.05,
    sigma_rel: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Zero-baseline low-speed yaw tracking reward with smooth fade-out."""
    asset: RigidObject = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    return compute_low_speed_ang_vel_z_net(
        cmd_z=cmd[:, 2],
        ang_vel_z=asset.data.root_ang_vel_b[:, 2],
        min_cmd=min_cmd,
        full_max_cmd=full_max_cmd,
        fade_max_cmd=fade_max_cmd,
        sigma_floor=sigma_floor,
        cmd_xy=cmd[:, :2] if pure_yaw_only else None,
        zero_tol=zero_tol,
        sigma_rel=sigma_rel,
    )


def track_lin_vel_xy_low_speed_progress(
    env: ManagerBasedRLEnv,
    command_name: str,
    min_cmd: float = 0.02,
    max_cmd: float = 0.30,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Linear progress reward along desired XY direction for non-vanishing gradient."""
    asset: RigidObject = env.scene[asset_cfg.name]
    cmd_xy = env.command_manager.get_command(command_name)[:, :2]
    return compute_low_speed_lin_vel_progress(
        cmd_xy=cmd_xy,
        lin_vel_xy=asset.data.root_lin_vel_b[:, :2],
        min_cmd=min_cmd,
        max_cmd=max_cmd,
    )


def track_ang_vel_z_low_speed_progress(
    env: ManagerBasedRLEnv,
    command_name: str,
    min_cmd: float = 0.02,
    max_cmd: float = 0.30,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Linear progress reward along desired yaw direction for non-vanishing gradient."""
    asset: RigidObject = env.scene[asset_cfg.name]
    cmd_z = env.command_manager.get_command(command_name)[:, 2]
    return compute_low_speed_ang_vel_progress(
        cmd_z=cmd_z,
        ang_vel_z=asset.data.root_ang_vel_b[:, 2],
        min_cmd=min_cmd,
        max_cmd=max_cmd,
    )


def low_speed_cross_axis_penalty(
    env: ManagerBasedRLEnv,
    command_name: str,
    active_min: float = 0.02,
    active_max: float = 0.30,
    zero_tol: float = 0.01,
    yaw_weight: float = 2.0,
    deadband: float = 0.015,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize unintended orthogonal velocity/yaw drift exceeding stepping deadband."""
    asset: RigidObject = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    return compute_low_speed_cross_axis_penalty(
        cmd=cmd,
        root_lin_vel_b=asset.data.root_lin_vel_b,
        root_ang_vel_b=asset.data.root_ang_vel_b,
        active_min=active_min,
        active_max=active_max,
        zero_tol=zero_tol,
        yaw_weight=yaw_weight,
        deadband=deadband,
    )


def zero_cmd_wheel_vel_l2(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    command_threshold: float = 0.02,
    max_tilt_sin: float | None = None,
) -> torch.Tensor:
    """Penalize wheel spinning under zero-velocity commands."""
    asset: Articulation = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    proj_g_xy = asset.data.projected_gravity_b[:, :2] if max_tilt_sin is not None else None
    return compute_zero_cmd_wheel_vel_l2(
        cmd=cmd,
        wheel_vel=asset.data.joint_vel[:, asset_cfg.joint_ids],
        command_threshold=command_threshold,
        projected_gravity_xy=proj_g_xy,
        max_tilt_sin=float(max_tilt_sin) if max_tilt_sin is not None else 0.05,
    )


def zero_cmd_vel_lock_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float = 0.025,
    command_threshold: float = 0.02,
    max_tilt_sin: float | None = 0.05,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward exact zero base velocity/yaw under zero-velocity commands on flat terrain."""
    asset: Articulation = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    proj_g_xy = asset.data.projected_gravity_b[:, :2] if max_tilt_sin is not None else None
    return compute_zero_cmd_vel_lock_exp(
        cmd=cmd,
        root_lin_vel_b=asset.data.root_lin_vel_b,
        root_ang_vel_b=asset.data.root_ang_vel_b,
        std=std,
        command_threshold=command_threshold,
        projected_gravity_xy=proj_g_xy,
        max_tilt_sin=float(max_tilt_sin) if max_tilt_sin is not None else 0.05,
    )


def pure_wz_lin_vel_lock_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float = 0.030,
    wz_min: float = 0.02,
    wz_max: float = 0.30,
    zero_tol: float = 0.02,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward zero linear XY drift under low-speed pure yaw rotation commands."""
    asset: Articulation = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    return compute_pure_wz_lin_vel_lock_exp(
        cmd=cmd,
        root_lin_vel_b=asset.data.root_lin_vel_b,
        std=std,
        wz_min=wz_min,
        wz_max=wz_max,
        zero_tol=zero_tol,
    )


def pure_vy_wheel_vel_l2(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    vy_min: float = 0.02,
    vy_max: float = 0.20,
    zero_tol: float = 0.02,
) -> torch.Tensor:
    """Penalize wheel spinning during low-speed pure lateral commands to block wheel-skid yawing."""
    asset: Articulation = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    return compute_pure_vy_wheel_vel_l2(
        cmd=cmd,
        wheel_vel=asset.data.joint_vel[:, asset_cfg.joint_ids],
        vy_min=vy_min,
        vy_max=vy_max,
        zero_tol=zero_tol,
    )


def _mean_relative_terrain_height(
    env: ManagerBasedRLEnv,
    terrain_sensor_cfg: SceneEntityCfg | None,
) -> torch.Tensor | None:
    """Compute mean finite raycaster terrain height relative to env origin."""
    if terrain_sensor_cfg is None:
        return None
    height_sensor: RayCaster = env.scene[terrain_sensor_cfg.name]
    ray_hits = height_sensor.data.ray_hits_w[..., 2]
    valid_hits = torch.isfinite(ray_hits) & (torch.abs(ray_hits) <= 1e6)
    valid_count = torch.sum(valid_hits, dim=1)
    safe_hits = torch.where(valid_hits, ray_hits, torch.zeros_like(ray_hits))
    mean_height = torch.sum(safe_hits, dim=1) / torch.clamp(valid_count, min=1)
    return torch.where(
        valid_count > 0,
        mean_height - env.scene.env_origins[:, 2],
        torch.zeros(env.num_envs, device=env.device, dtype=mean_height.dtype),
    )


def non_stepping_feet_air_penalty(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    terrain_sensor_cfg: SceneEntityCfg | None = None,
    y_vel_threshold: float = 0.02,
    ang_vel_threshold: float = 0.25,
    air_force_threshold: float = 1.0,
    terrain_height_threshold: float = 0.06,
    x_vel_max: float | None = None,
) -> torch.Tensor:
    """Penalize foot unloading/airborne stepping in rolling regimes on flat terrain."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    contact_forces = torch.linalg.norm(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :], dim=-1)
    terrain_height = _mean_relative_terrain_height(env, terrain_sensor_cfg)

    return compute_non_stepping_feet_air_penalty(
        contact_forces=contact_forces,
        cmd=cmd,
        y_vel_threshold=y_vel_threshold,
        ang_vel_threshold=ang_vel_threshold,
        air_force_threshold=air_force_threshold,
        terrain_height=terrain_height,
        terrain_height_threshold=terrain_height_threshold,
        x_vel_max=x_vel_max,
    )


def low_speed_flat_orientation_l2(
    env: ManagerBasedRLEnv,
    command_name: str,
    terrain_sensor_cfg: SceneEntityCfg | None = None,
    x_vel_max: float = 0.25,
    roll_weight: float = 4.0,
    pitch_weight: float = 1.0,
    terrain_height_threshold: float = 0.06,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize roll/pitch tilt during low-speed commands on flat terrain without affecting slopes."""
    asset: Articulation = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    terrain_height = _mean_relative_terrain_height(env, terrain_sensor_cfg)
    return compute_low_speed_flat_orientation_l2(
        projected_gravity_b=asset.data.projected_gravity_b,
        cmd=cmd,
        x_vel_max=x_vel_max,
        roll_weight=roll_weight,
        pitch_weight=pitch_weight,
        terrain_height=terrain_height,
        terrain_height_threshold=terrain_height_threshold,
    )


def vy_feet_air_time(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    y_vel_threshold: float = 0.025,
    ang_vel_threshold: float | None = None,
    ang_vel_max: float | None = None,
    x_vel_max: float = 0.25,
    max_air_time: float = 0.25,
) -> torch.Tensor:
    """Touchdown air-time reward for lateral (`vy`) and optionally yaw (`wz`) commands."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: Articulation = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)

    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    raw = torch.sum(torch.clamp(last_air_time, min=0.0, max=max_air_time) * first_contact, dim=1)

    need_step = torch.abs(cmd[:, 1]) > y_vel_threshold
    if ang_vel_threshold is not None:
        wz_need = torch.abs(cmd[:, 2]) > ang_vel_threshold
        if ang_vel_max is not None:
            wz_need = wz_need & (torch.abs(cmd[:, 2]) <= ang_vel_max)
        need_step = need_step | wz_need
    gate = (need_step & (torch.abs(cmd[:, 0]) < x_vel_max)).float()

    y_prog = torch.clamp(
        (asset.data.root_lin_vel_b[:, 1] * torch.sign(cmd[:, 1])) / torch.clamp(torch.abs(cmd[:, 1]), min=1e-3),
        min=0.0,
        max=1.0,
    )
    if ang_vel_threshold is not None:
        z_prog = torch.clamp(
            (asset.data.root_ang_vel_b[:, 2] * torch.sign(cmd[:, 2])) / torch.clamp(torch.abs(cmd[:, 2]), min=1e-3),
            min=0.0,
            max=1.0,
        )
        use_y = (torch.abs(cmd[:, 1]) >= torch.abs(cmd[:, 2])).float()
        dir_prog = use_y * y_prog + (1.0 - use_y) * z_prog
    else:
        dir_prog = y_prog

    return raw * (0.35 + 0.65 * dir_prog) * gate * get_gait_level_tensor(env)


def lateral_or_rotation_gait_status(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    group_a_body_names: list[str],
    group_b_body_names: list[str],
    target_height: float = 0.030,
    x_vel_max: float = 0.25,
    y_vel_threshold: float = 0.025,
    ang_vel_threshold: float = 0.25,
    air_force_threshold: float = 1.0,
    stance_force_threshold: float = 5.0,
) -> torch.Tensor:
    """Airborne-gated diagonal stepping reward for lateral (`vy`) and high-yaw (`wz`) commands.

    Multiplies by an anti-cheat progress gate `0.30 + 0.70 * clamp(dir_progress, 0, 1)`
    so true diagonal unloading is required and moving in the commanded direction
    is rewarded 3.3x higher than marching in place.
    """
    cache_key = "_lateral_or_rotation_gait_status_cache"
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
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: Articulation = env.scene[asset_cfg.name]

    cmd = env.command_manager.get_command(command_name)
    need_step = (torch.abs(cmd[:, 1]) > y_vel_threshold) | (torch.abs(cmd[:, 2]) > ang_vel_threshold)
    gate = (torch.abs(cmd[:, 0]) < x_vel_max) & need_step

    force_a = torch.linalg.norm(contact_sensor.data.net_forces_w[:, cache["group_a_sensor_ids"], :], dim=-1)
    force_b = torch.linalg.norm(contact_sensor.data.net_forces_w[:, cache["group_b_sensor_ids"], :], dim=-1)
    mean_z_a = asset.data.body_pos_w[:, cache["group_a_body_ids"], 2].mean(dim=1)
    mean_z_b = asset.data.body_pos_w[:, cache["group_b_body_ids"], 2].mean(dim=1)

    step_reward = compute_smooth_diagonal_step_score(
        force_a=force_a,
        force_b=force_b,
        mean_z_a=mean_z_a,
        mean_z_b=mean_z_b,
        target_height=target_height,
        air_force_threshold=air_force_threshold,
        stance_force_threshold=stance_force_threshold,
    )

    # Anti-cheat progress factor: require motion in the commanded vy/wz direction
    y_prog = torch.clamp(
        (asset.data.root_lin_vel_b[:, 1] * torch.sign(cmd[:, 1])) / torch.clamp(torch.abs(cmd[:, 1]), min=1e-3),
        min=0.0,
        max=1.0,
    )
    z_prog = torch.clamp(
        (asset.data.root_ang_vel_b[:, 2] * torch.sign(cmd[:, 2])) / torch.clamp(torch.abs(cmd[:, 2]), min=1e-3),
        min=0.0,
        max=1.0,
    )
    use_y = (torch.abs(cmd[:, 1]) >= torch.abs(cmd[:, 2])).float()
    dir_prog = use_y * y_prog + (1.0 - use_y) * z_prog
    progress_gate = 0.30 + 0.70 * dir_prog

    return step_reward * progress_gate * gate.float() * get_gait_level_tensor(env)


class LateralOrRotationGaitSymmetry(ManagerTermBase):
    """Symmetric 50/50 diagonal contact duty cycle for lateral (`vy`) and yaw (`wz`) commands."""

    def __init__(self, cfg: RewTerm, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.command_name: str = cfg.params["command_name"]
        self.x_vel_max: float = float(cfg.params.get("x_vel_max", 0.25))
        self.y_vel_threshold: float = float(cfg.params.get("y_vel_threshold", 0.025))
        self.ang_vel_threshold: float = float(cfg.params.get("ang_vel_threshold", 0.025))
        self.target_duty: float = float(cfg.params.get("target_duty", 0.5))
        self.std: float = float(cfg.params.get("std", 0.2))

        self.contact_sensor: ContactSensor = env.scene.sensors[cfg.params["sensor_cfg"].name]
        self.group_a_ids = [self.contact_sensor.find_bodies(n)[0][0] for n in cfg.params["group_a_body_names"]]
        self.group_b_ids = [self.contact_sensor.find_bodies(n)[0][0] for n in cfg.params["group_b_body_names"]]
        self.all_ids = self.group_a_ids + self.group_b_ids

        self.buffer_size = int(2.0 / env.step_dt)
        self.contact_buffer = torch.ones(env.num_envs, len(self.all_ids), self.buffer_size, device=env.device)
        self.buffer_idx = 0

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is not None and len(env_ids) > 0:
            self.contact_buffer[env_ids] = 1.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str,
        sensor_cfg: SceneEntityCfg,
        group_a_body_names: list[str],
        group_b_body_names: list[str],
        target_duty: float = 0.5,
        std: float = 0.2,
        x_vel_max: float = 0.25,
        y_vel_threshold: float = 0.025,
        ang_vel_threshold: float = 0.025,
    ) -> torch.Tensor:
        contact_time = self.contact_sensor.data.current_contact_time
        in_contact = (contact_time[:, self.all_ids] > 0).float()
        self.contact_buffer[:, :, self.buffer_idx] = in_contact
        self.buffer_idx = (self.buffer_idx + 1) % self.buffer_size

        cmd = env.command_manager.get_command(self.command_name)
        need_step = (torch.abs(cmd[:, 1]) > self.y_vel_threshold) | (torch.abs(cmd[:, 2]) > self.ang_vel_threshold)
        gate = (torch.abs(cmd[:, 0]) < self.x_vel_max) & need_step

        num_a = len(self.group_a_ids)
        duty_a = self.contact_buffer[:, :num_a, :].mean(dim=(1, 2))
        duty_b = self.contact_buffer[:, num_a:, :].mean(dim=(1, 2))

        reward_a = torch.exp(-torch.square(duty_a - self.target_duty) / (self.std**2))
        reward_b = torch.exp(-torch.square(duty_b - self.target_duty) / (self.std**2))
        reward = reward_a * reward_b

        return reward * gate.float() * get_gait_level_tensor(env)


class RotationGaitSymmetryS10(RotationGaitSymmetry):
    """Official diagonal rotation symmetry with S10 low-speed threshold support."""


class ThermalSteadyStateLsePenalty(ManagerTermBase):
    """Thermal-aware LogSumExp steady-state heat proxy penalty (no obs changes)."""

    def __init__(self, cfg: RewTerm, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        self.asset: Articulation = env.scene[asset_cfg.name]
        self.joint_ids = asset_cfg.joint_ids

        effort_limits = None
        if hasattr(self.asset.data, "joint_effort_limits"):
            effort_limits = self.asset.data.joint_effort_limits[0, self.joint_ids]
        if effort_limits is None or torch.any(effort_limits <= 0):
            n_j = len(self.joint_ids) if not isinstance(self.joint_ids, slice) else self.asset.num_joints
            effort_limits = torch.full((n_j,), 50.0, device=env.device)

        rated_effort_scale = float(cfg.params.get("rated_effort_scale", 1.0))
        effort_limits = effort_limits * rated_effort_scale

        self.tracker = ThermalEmaTracker(
            num_envs=env.num_envs,
            effort_limits=effort_limits,
            alpha=float(cfg.params.get("alpha", 0.05)),
            mech_coef=float(cfg.params.get("mech_coef", 0.15)),
            mean_coef=float(cfg.params.get("mean_coef", 0.5)),
            peak_coef=float(cfg.params.get("peak_coef", 1.0)),
            beta=float(cfg.params.get("beta", 10.0)),
            device=env.device,
        )

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self.tracker.reset(env_ids)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg,
        alpha: float = 0.05,
        mech_coef: float = 0.15,
        mean_coef: float = 0.5,
        peak_coef: float = 1.0,
        beta: float = 10.0,
        rated_effort_scale: float = 1.0,
        command_name: str | None = None,
        stepping_y_threshold: float = 0.025,
        stepping_ang_threshold: float | None = None,
        stepping_ang_max: float | None = None,
        stepping_x_max: float = 0.25,
        stepping_scale: float = 1.0,
        nominal_x_threshold: float | None = None,
        nominal_scale: float = 1.0,
    ) -> torch.Tensor:
        torques = self.asset.data.applied_torque[:, self.joint_ids]
        joint_vel = self.asset.data.joint_vel[:, self.joint_ids]
        pen = self.tracker.update_and_compute(torques, joint_vel) * get_gait_level_tensor(env)
        if command_name is not None and (stepping_scale != 1.0 or (nominal_x_threshold is not None and nominal_scale != 1.0)):
            cmd = env.command_manager.get_command(command_name)
            if stepping_scale != 1.0:
                need_step = torch.abs(cmd[:, 1]) > stepping_y_threshold
                if stepping_ang_threshold is not None:
                    wz_step = torch.abs(cmd[:, 2]) > stepping_ang_threshold
                    if stepping_ang_max is not None:
                        wz_step = wz_step & (torch.abs(cmd[:, 2]) <= stepping_ang_max)
                    need_step = need_step | wz_step
                is_step = need_step & (torch.abs(cmd[:, 0]) < stepping_x_max)
                scale = torch.where(is_step, torch.full_like(pen, stepping_scale), torch.ones_like(pen))
                pen = pen * scale
            if nominal_x_threshold is not None and nominal_scale != 1.0:
                is_nom = torch.abs(cmd[:, 0]) > nominal_x_threshold
                nom_scale = torch.where(is_nom, torch.full_like(pen, nominal_scale), torch.ones_like(pen))
                pen = pen * nom_scale
        return pen


class NominalPolicyAnchor(ManagerTermBase):
    """Frozen ONNX action anchor for nominal forward locomotion to prevent forgetting."""

    def __init__(self, cfg: RewTerm, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        onnx_path = cfg.params.get("onnx_path", "")
        if not onnx_path or not Path(onnx_path).is_file():
            logging.getLogger(__name__).warning(
                "NominalPolicyAnchor disabled: ONNX not found (%r). Set S10_ANCHOR_ONNX_PATH to enable.",
                onnx_path,
            )
            self.in_dim = 0
            self.ref_mlp = None
            return

        onnx_layers = extract_onnx_gemm_layers(onnx_path)
        self.in_dim = int(onnx_layers[0][0].shape[1])

        modules: list[nn.Module] = []
        for idx, (w_np, b_np) in enumerate(onnx_layers):
            lin = nn.Linear(int(w_np.shape[1]), int(w_np.shape[0]))
            with torch.no_grad():
                lin.weight.copy_(torch.from_numpy(w_np))
                lin.bias.copy_(torch.from_numpy(b_np))
            modules.append(lin)
            if idx < len(onnx_layers) - 1:
                modules.append(nn.ELU())

        self.ref_mlp = nn.Sequential(*modules).to(device=env.device, dtype=torch.float32)
        self.ref_mlp.eval()
        for param in self.ref_mlp.parameters():
            param.requires_grad_(False)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str,
        onnx_path: str,
        min_lin_x: float = 0.35,
        max_lin_y: float = 0.10,
        min_ang_z: float | None = None,
        symmetrize_ref: bool = False,
        low_speed_scale: float = 0.0,
        cruise_scale: float = 1.0,
    ) -> torch.Tensor:
        if self.ref_mlp is None:
            return torch.zeros(env.num_envs, device=env.device)
        obs_buf = getattr(env, "obs_buf", None)
        if obs_buf is None or "policy" not in obs_buf:
            return torch.zeros(env.num_envs, device=env.device)
        obs_policy = obs_buf["policy"]
        if obs_policy.shape[1] != self.in_dim:
            return torch.zeros(env.num_envs, device=env.device)
        with torch.no_grad():
            obs_f32 = obs_policy.detach().to(dtype=torch.float32)
            ref_action = self.ref_mlp(obs_f32)
            if symmetrize_ref:
                ref_mirr = mirror_s10_actions(self.ref_mlp(mirror_s10_policy_obs(obs_f32)))
                ref_action = 0.5 * (ref_action + ref_mirr)
        cmd = env.command_manager.get_command(command_name)
        gate_x = (torch.abs(cmd[:, 0]) > min_lin_x) & (torch.abs(cmd[:, 1]) < max_lin_y)
        if min_ang_z is not None:
            gate_z = (torch.abs(cmd[:, 2]) > min_ang_z) & (torch.abs(cmd[:, 1]) < max_lin_y)
            gate = (gate_x | gate_z).float()
        else:
            gate = gate_x.float()
        if low_speed_scale > 0.0 or cruise_scale != 1.0:
            gate = torch.where(
                gate > 0.5,
                torch.full_like(gate, float(cruise_scale)),
                torch.full_like(gate, float(low_speed_scale)),
            )
        return torch.mean(torch.square(env.action_manager.action - ref_action), dim=1) * gate
