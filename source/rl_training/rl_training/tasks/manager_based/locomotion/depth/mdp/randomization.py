# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Calibration and installation randomization for depth parkour."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import torch
import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.envs.mdp.events import _randomize_prop_by_op
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors.camera import Camera
from isaaclab.sensors.ray_caster.ray_cast_utils import obtain_world_pose_from_view

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def randomize_default_joint_pos(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    offset_distribution_params: tuple[float, float],
    operation: Literal["add", "scale", "abs"] = "add",
    distribution: Literal["uniform", "log_uniform", "gaussian"] = "uniform",
) -> None:
    """Randomize calibrated joint defaults and keep the action offset synchronized."""
    asset: Articulation = env.scene[asset_cfg.name]
    if not hasattr(asset.data, "default_joint_pos_nominal"):
        asset.data.default_joint_pos_nominal = asset.data.default_joint_pos[0].clone()
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=asset.device)
    env_idx = torch.as_tensor(env_ids, dtype=torch.long, device=asset.device)
    joint_ids = asset_cfg.joint_ids
    selected_defaults = asset.data.default_joint_pos[env_idx][:, joint_ids]
    randomized = _randomize_prop_by_op(
        selected_defaults,
        offset_distribution_params,
        None,
        slice(None),
        operation=operation,
        distribution=distribution,
    )
    action_offset = env.action_manager.get_term("joint_pos")._offset
    if isinstance(joint_ids, slice):
        asset.data.default_joint_pos[env_idx] = randomized
        action_offset[env_idx] = randomized
    else:
        joint_idx = torch.as_tensor(joint_ids, dtype=torch.long, device=asset.device)
        asset.data.default_joint_pos[env_idx[:, None], joint_idx] = randomized
        action_offset[env_idx[:, None], joint_idx] = randomized


def randomize_ray_offsets(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    offset_pose_ranges: dict[str, tuple[float, float]],
    distribution: Literal["uniform", "log_uniform", "gaussian"] = "uniform",
) -> None:
    """Randomize local ray origins and directions to model installation error."""
    sensor = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=sensor.device)
    env_idx = torch.as_tensor(env_ids, dtype=torch.long, device=sensor.device)
    ray_starts = sensor.ray_starts[env_idx]
    ray_directions = sensor.ray_directions[env_idx]
    samples = torch.empty(len(env_idx), sensor.num_rays, 6, device=sensor.device)
    for axis, key in enumerate(("x", "y", "z", "roll", "pitch", "yaw")):
        samples[..., axis] = _randomize_prop_by_op(
            torch.zeros(len(env_idx), sensor.num_rays, 1, device=sensor.device),
            offset_pose_ranges.get(key, (0.0, 0.0)),
            None,
            slice(None),
            operation="add",
            distribution=distribution,
        ).squeeze(-1)
    rotation = math_utils.quat_from_euler_xyz(samples[..., 3], samples[..., 4], samples[..., 5])
    sensor.ray_starts[env_idx] = ray_starts + samples[..., :3]
    sensor.ray_directions[env_idx] = math_utils.quat_apply(rotation, ray_directions)


def randomize_camera_fov(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    horizontal_fov_range: tuple[float, float],
    vertical_fov_range: tuple[float, float],
    distribution: Literal["uniform", "log_uniform", "gaussian"] = "uniform",
) -> None:
    """Randomize per-environment horizontal and vertical FOV offsets in radians."""
    sensor = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=sensor.device)
    env_idx = torch.as_tensor(env_ids, dtype=torch.long, device=sensor.device)
    if not hasattr(sensor, "_nominal_intrinsic_matrices"):
        sensor._nominal_intrinsic_matrices = sensor._data.intrinsic_matrices.clone()
    intrinsics = sensor._nominal_intrinsic_matrices[env_idx].clone()
    width = float(sensor.cfg.pattern_cfg.width)
    height = float(sensor.cfg.pattern_cfg.height)
    horizontal_delta = _randomize_prop_by_op(
        torch.zeros(len(env_idx), 1, device=sensor.device),
        horizontal_fov_range,
        None,
        slice(None),
        operation="add",
        distribution=distribution,
    ).squeeze(-1)
    vertical_delta = _randomize_prop_by_op(
        torch.zeros(len(env_idx), 1, device=sensor.device),
        vertical_fov_range,
        None,
        slice(None),
        operation="add",
        distribution=distribution,
    ).squeeze(-1)
    horizontal_fov = 2.0 * torch.atan(width / (2.0 * intrinsics[:, 0, 0])) + horizontal_delta
    vertical_fov = 2.0 * torch.atan(height / (2.0 * intrinsics[:, 1, 1])) + vertical_delta
    intrinsics[:, 0, 0] = width / (2.0 * torch.tan(horizontal_fov / 2.0))
    intrinsics[:, 1, 1] = height / (2.0 * torch.tan(vertical_fov / 2.0))
    sensor.set_intrinsic_matrices(
        intrinsics,
        focal_length=sensor.cfg.pattern_cfg.focal_length,
        env_ids=env_idx,
    )


def randomize_camera_offsets(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    offset_pose_ranges: dict[str, tuple[float, float]],
    distribution: Literal["uniform", "log_uniform", "gaussian"] = "uniform",
) -> None:
    """Randomize the camera offset while preserving its parent-link attachment."""
    sensor = env.scene[asset_cfg.name]
    device = sensor._device
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=device)
    env_idx = torch.as_tensor(env_ids, dtype=torch.long, device=device)
    offset_pos = torch.tensor(sensor.cfg.offset.pos, device=device).repeat(len(env_idx), 1)
    offset_quat = math_utils.convert_camera_frame_orientation_convention(
        torch.tensor([sensor.cfg.offset.rot], device=device),
        origin=sensor.cfg.offset.convention,
        target="world",
    ).repeat(len(env_idx), 1)
    nominal_offset_pos = offset_pos.clone()
    nominal_offset_quat = offset_quat.clone()
    for axis, key in enumerate(("x", "y", "z")):
        offset_pos[:, axis] = _randomize_prop_by_op(
            offset_pos[:, axis : axis + 1],
            offset_pose_ranges.get(key, (0.0, 0.0)),
            None,
            slice(None),
            operation="add",
            distribution=distribution,
        ).squeeze(-1)
    euler = math_utils.euler_xyz_from_quat(offset_quat)
    randomized_euler = []
    for angles, key in zip(euler, ("roll", "pitch", "yaw")):
        randomized_euler.append(
            _randomize_prop_by_op(
                angles.unsqueeze(-1),
                offset_pose_ranges.get(key, (0.0, 0.0)),
                None,
                slice(None),
                operation="add",
                distribution=distribution,
            ).squeeze(-1)
        )
    offset_quat = math_utils.quat_from_euler_xyz(*randomized_euler)
    parent_pos_w, parent_quat_w = obtain_world_pose_from_view(sensor._view, env_idx)
    if isinstance(sensor, Camera):
        # Camera views contain the already-offset USD camera pose, unlike ray-caster
        # views which contain the parent-link pose. Recover the parent pose first.
        parent_quat_w = math_utils.convert_camera_frame_orientation_convention(
            parent_quat_w, origin="opengl", target="world"
        )
        inverse_offset_pos = math_utils.quat_apply_inverse(nominal_offset_quat, -nominal_offset_pos)
        inverse_offset_quat = math_utils.quat_inv(nominal_offset_quat)
        parent_pos_w, parent_quat_w = math_utils.combine_frame_transforms(
            parent_pos_w, parent_quat_w, inverse_offset_pos, inverse_offset_quat
        )
    camera_pos_w, camera_quat_w = math_utils.combine_frame_transforms(
        parent_pos_w, parent_quat_w, offset_pos, offset_quat
    )
    sensor.set_world_poses(camera_pos_w, camera_quat_w, env_ids=env_idx, convention="world")
