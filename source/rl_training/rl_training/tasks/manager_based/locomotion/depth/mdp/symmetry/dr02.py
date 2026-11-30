# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Left-right symmetry for DR02 depth-parkour observations and actions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

__all__ = ["compute_symmetric_states", "symmetrize_actions", "symmetrize_dof"]

# DR02 order: six left-leg joints, six right-leg joints, waist, four left-arm
# joints and four right-arm joints. These are the validated DR02 joint rules.
_MIRROR_INDICES = (6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 12, 17, 18, 19, 20, 13, 14, 15, 16)
_MIRROR_SIGNS = (1, -1, -1, 1, 1, -1, 1, -1, -1, 1, 1, -1, -1, 1, -1, -1, 1, 1, -1, -1, 1)


def symmetrize_dof(data: torch.Tensor) -> torch.Tensor:
    """Swap and sign-flip 21-DOF joint data without changing its shape."""
    if data.shape[-1] != 21:
        raise ValueError(f"Expected 21 DR02 joints in the last dimension, received {tuple(data.shape)}")
    indices = torch.tensor(_MIRROR_INDICES, device=data.device)
    signs = torch.tensor(_MIRROR_SIGNS, device=data.device, dtype=data.dtype)
    return data[..., indices] * signs


def symmetrize_actions(actions: torch.Tensor) -> torch.Tensor:
    return symmetrize_dof(actions)


def _history_length(env: ManagerBasedRLEnv, group_name: str) -> int:
    cfg = getattr(env, "unwrapped", env).cfg
    return getattr(cfg.observations, group_name).base_ang_vel.history_length


def _apply_xyz_sign(data: torch.Tensor, signs: tuple[int, int, int]) -> torch.Tensor:
    shape = data.shape
    sign_tensor = torch.tensor(signs, device=data.device, dtype=data.dtype)
    return (data.reshape(*shape[:-1], -1, 3) * sign_tensor).reshape(shape)


def _mirror_joint_terms(data: torch.Tensor) -> torch.Tensor:
    shape = data.shape
    return symmetrize_dof(data.reshape(*shape[:-1], -1, 21)).reshape(shape)


def _transform_policy_obs_left_right(env: ManagerBasedRLEnv, obs: torch.Tensor) -> torch.Tensor:
    """Mirror 8 frames of [ang_vel, gravity, command, joint_pos, joint_vel, action]."""
    history = _history_length(env, "policy")
    out = obs.clone()
    offset = 0
    for signs in ((-1, 1, -1), (1, -1, 1), (1, -1, -1)):
        width = history * 3
        out[..., offset : offset + width] = _apply_xyz_sign(obs[..., offset : offset + width], signs)
        offset += width
    for _ in range(3):
        width = history * 21
        out[..., offset : offset + width] = _mirror_joint_terms(obs[..., offset : offset + width])
        offset += width
    if offset != obs.shape[-1]:
        raise ValueError(f"DR02 policy observation has {obs.shape[-1]} features; expected {offset}")
    return out


def _height_scan_dims(env: ManagerBasedRLEnv) -> tuple[int, int, int]:
    cfg = getattr(env, "unwrapped", env).cfg
    pattern = cfg.scene.height_scanner.pattern_cfg
    if pattern.ordering != "xy":
        raise NotImplementedError(f"Height-scan mirroring requires 'xy' ordering, got {pattern.ordering!r}")
    history = cfg.observations.critic.height_scan.history_length
    nx = int(torch.arange(-pattern.size[0] / 2, pattern.size[0] / 2 + 1.0e-9, pattern.resolution).numel())
    ny = int(torch.arange(-pattern.size[1] / 2, pattern.size[1] / 2 + 1.0e-9, pattern.resolution).numel())
    return history, ny, nx


def _transform_critic_obs_left_right(env: ManagerBasedRLEnv, obs: torch.Tensor) -> torch.Tensor:
    """Mirror critic vectors, including the lateral rows of every height-scan frame."""
    history = _history_length(env, "critic")
    out = obs.clone()
    offset = 0
    for signs in ((1, -1, 1), (-1, 1, -1), (1, -1, 1), (1, -1, -1)):
        width = history * 3
        out[..., offset : offset + width] = _apply_xyz_sign(obs[..., offset : offset + width], signs)
        offset += width
    for _ in range(3):
        width = history * 21
        out[..., offset : offset + width] = _mirror_joint_terms(obs[..., offset : offset + width])
        offset += width
    height_history, ny, nx = _height_scan_dims(env)
    expected = offset + height_history * ny * nx
    if expected != obs.shape[-1]:
        raise ValueError(f"DR02 critic observation has {obs.shape[-1]} features; expected {expected}")
    height = obs[..., offset:].reshape(*obs.shape[:-1], height_history, ny, nx)
    out[..., offset:] = height.flip(dims=(-2,)).reshape(obs[..., offset:].shape)
    return out


@torch.no_grad()
def compute_symmetric_states(env: ManagerBasedRLEnv, obs=None, actions: torch.Tensor | None = None):
    """Append left-right mirrored policy, critic, depth and action batches."""
    if obs is not None:
        batch_size = obs.batch_size[0]
        obs_aug = obs.repeat(2, *([1] * (obs.batch_dims - 1)))
        obs_aug["policy"][:batch_size] = obs["policy"][:]
        obs_aug["policy"][batch_size:] = _transform_policy_obs_left_right(env, obs["policy"][:])
        obs_aug["critic"][:batch_size] = obs["critic"][:]
        obs_aug["critic"][batch_size:] = _transform_critic_obs_left_right(env, obs["critic"][:])
        obs_aug["depth"][:batch_size] = obs["depth"][:]
        obs_aug["depth"][batch_size:] = obs["depth"].flip(dims=(-1,))
    else:
        obs_aug = None
    if actions is not None:
        actions_aug = torch.cat((actions, symmetrize_actions(actions)), dim=0)
    else:
        actions_aug = None
    return obs_aug, actions_aug
