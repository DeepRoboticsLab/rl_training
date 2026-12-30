# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""Exact sagittal (left-right, y -> -y) mirror symmetry for Lynx S10.

Verified directly against ``S10.xml`` joint axes and ``POLICY_ORDER``:
  - 0..2:   fl_hipx (-X), fl_hipy (-Y), fl_knee (-Y)
  - 3..5:   fr_hipx (-X), fr_hipy (-Y), fr_knee (-Y)
  - 6..8:   hl_hipx (-X), hl_hipy (-Y), hl_knee (-Y)
  - 9..11:  hr_hipx (-X), hr_hipy (-Y), hr_knee (-Y)
  - 12..15: fl_wheel (-Y), fr_wheel (-Y), hl_wheel (-Y), hr_wheel (-Y)

Under left-right mirror (y -> -y):
  - Swap fl <-> fr and hl <-> hr.
  - Negate hipx joints (0, 3, 6, 9); keep hipy, knee, and wheel signs (+1).
  - Negate base_ang_vel [wx, wz], proj_grav [gy], cmd [vy, wz], and critic base_lin_vel [vy].
"""

from __future__ import annotations

import numpy as np
import torch

__all__ = [
    "ACT_LR_PERM",
    "ACT_LR_SIGN",
    "OBS_LR_PERM",
    "OBS_LR_SIGN",
    "compute_symmetric_states",
    "symmetrize_dof",
    "symmetrize_policy_obs",
    "symmetrize_critic_obs",
    "symmetrize_actions",
    "mirror_obs_np",
    "mirror_act_np",
]

ACT_LR_PERM = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8, 13, 12, 15, 14]
ACT_LR_SIGN = [
    -1.0, 1.0, 1.0,
    -1.0, 1.0, 1.0,
    -1.0, 1.0, 1.0,
    -1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0,
]

OBS_LR_PERM = (
    [0, 1, 2, 3, 4, 5, 6, 7, 8]
    + [9 + i for i in ACT_LR_PERM]
    + [25 + i for i in ACT_LR_PERM]
    + [41 + i for i in ACT_LR_PERM]
)
OBS_LR_SIGN = (
    [-1.0, 1.0, -1.0]      # base_ang_vel [wx, wy, wz]
    + [1.0, -1.0, 1.0]     # projected_gravity [gx, gy, gz]
    + [1.0, -1.0, -1.0]    # velocity_commands [vx, vy, wz]
    + ACT_LR_SIGN          # joint_pos_rel (16)
    + ACT_LR_SIGN          # joint_vel_rel (16)
    + ACT_LR_SIGN          # last_action (16)
)

_ACT_PERM_NP = np.asarray(ACT_LR_PERM, dtype=np.int64)
_ACT_SIGN_NP = np.asarray(ACT_LR_SIGN, dtype=np.float32)
_OBS_PERM_NP = np.asarray(OBS_LR_PERM, dtype=np.int64)
_OBS_SIGN_NP = np.asarray(OBS_LR_SIGN, dtype=np.float32)


def mirror_obs_np(obs: np.ndarray) -> np.ndarray:
    """Exact L/R mirror for NumPy 57-D S10 policy observation (shape [..., 57])."""
    return np.asarray(obs, dtype=np.float32)[..., _OBS_PERM_NP] * _OBS_SIGN_NP


def mirror_act_np(act: np.ndarray) -> np.ndarray:
    """Exact L/R mirror for NumPy 16-D S10 policy action (shape [..., 16])."""
    return np.asarray(act, dtype=np.float32)[..., _ACT_PERM_NP] * _ACT_SIGN_NP


def symmetrize_dof(dof_data: torch.Tensor) -> torch.Tensor:
    """Apply exact L/R mirror to 16-D S10 DOF tensor in POLICY_ORDER."""
    perm = torch.as_tensor(ACT_LR_PERM, dtype=torch.long, device=dof_data.device)
    sign = torch.as_tensor(ACT_LR_SIGN, dtype=dof_data.dtype, device=dof_data.device)
    return dof_data[..., perm] * sign


def symmetrize_policy_obs(obs: torch.Tensor) -> torch.Tensor:
    """Apply exact L/R mirror to 57-D S10 policy observation."""
    perm = torch.as_tensor(OBS_LR_PERM, dtype=torch.long, device=obs.device)
    sign = torch.as_tensor(OBS_LR_SIGN, dtype=obs.dtype, device=obs.device)
    return obs[..., perm] * sign


def symmetrize_critic_obs(obs: torch.Tensor) -> torch.Tensor:
    """Apply exact L/R mirror to 60-D S10 critic observation ``[base_lin_vel(3), policy(57)]``."""
    out = obs.clone()
    out[..., 1] *= -1.0  # base_lin_vel y
    if obs.shape[-1] == 60:
        out[..., 3:60] = symmetrize_policy_obs(obs[..., 3:60])
    elif obs.shape[-1] == 57:
        return symmetrize_policy_obs(obs)
    else:
        # Fallback: first 60 dims match [lin_vel(3), policy(57)]
        out[..., 3:60] = symmetrize_policy_obs(obs[..., 3:60])
    return out


def symmetrize_actions(actions: torch.Tensor) -> torch.Tensor:
    """Apply exact L/R mirror to 16-D S10 actions."""
    return symmetrize_dof(actions)


def compute_symmetric_states(env, obs=None, actions: torch.Tensor | None = None):
    """RSL-RL 5 ``data_augmentation_func`` doubling batch with exact L/R mirror states."""
    del env
    if obs is not None:
        batch_size = obs.batch_size[0]
        obs_aug = obs.repeat(2)
        if "policy" in obs_aug:
            obs_aug["policy"][batch_size:] = symmetrize_policy_obs(obs["policy"][:])
        if "critic" in obs_aug:
            obs_aug["critic"][batch_size:] = symmetrize_critic_obs(obs["critic"][:])
    else:
        obs_aug = None

    if actions is not None:
        batch_size = actions.shape[0]
        actions_aug = torch.zeros((batch_size * 2, actions.shape[1]), dtype=actions.dtype, device=actions.device)
        actions_aug[:batch_size] = actions[:]
        actions_aug[batch_size:] = symmetrize_actions(actions[:])
    else:
        actions_aug = None

    return obs_aug, actions_aug
