# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""Exact left-right (Y-plane) mirror symmetry helpers for DeepRobotics S10.

Kept free of IsaacLab / Omniverse imports so it can be unit-tested on CPU and
referenced safely by ``RslRlSymmetryCfg.data_augmentation_func``.

Joint order matches ``POLICY_ORDER`` in ``S10PolicyRunner``:
    [0..2]   fl_{hipx, hipy, knee}
    [3..5]   fr_{hipx, hipy, knee}
    [6..8]   hl_{hipx, hipy, knee}
    [9..11]  hr_{hipx, hipy, knee}
    [12..15] {fl, fr, hl, hr}_wheel

Per ``S10.urdf``:
    - ``hipx_joint`` axes are (-1, 0, 0) -> roll-like abduction/adduction, sign FLIPS under Y-mirror (-1).
    - ``hipy_joint``, ``knee_joint``, ``wheel_joint`` axes are (0, -1, 0) -> pitch-like, sign PRESERVED (+1).
"""

from __future__ import annotations

from typing import Any

import torch

S10_JOINT_MIRROR_PERM: tuple[int, ...] = (3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8, 13, 12, 15, 14)
S10_JOINT_MIRROR_SIGN: tuple[float, ...] = (
    -1.0, 1.0, 1.0,
    -1.0, 1.0, 1.0,
    -1.0, 1.0, 1.0,
    -1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0,
)

_PERM_CACHE: dict[torch.device, torch.Tensor] = {}
_SIGN_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _get_perm_and_sign(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    perm = _PERM_CACHE.get(tensor.device)
    if perm is None or perm.is_inference():
        with torch.inference_mode(False):
            perm = torch.tensor(S10_JOINT_MIRROR_PERM, dtype=torch.long, device=tensor.device)
        _PERM_CACHE[tensor.device] = perm
    key = (tensor.device, tensor.dtype)
    sign = _SIGN_CACHE.get(key)
    if sign is None or sign.is_inference():
        with torch.inference_mode(False):
            sign = torch.tensor(S10_JOINT_MIRROR_SIGN, dtype=tensor.dtype, device=tensor.device)
        _SIGN_CACHE[key] = sign
    return perm, sign


def mirror_s10_actions(actions: torch.Tensor) -> torch.Tensor:
    """Mirror 16-dim S10 actions in ``POLICY_ORDER`` across the sagittal (Y=0) plane."""
    if actions.shape[-1] != 16:
        raise ValueError(f"Expected 16-dim S10 actions on last dim, got {tuple(actions.shape)}")
    perm, sign = _get_perm_and_sign(actions)
    return actions.index_select(-1, perm) * sign


def mirror_s10_policy_obs(obs_policy: torch.Tensor) -> torch.Tensor:
    """Mirror 57-dim S10 ``policy`` observations across the sagittal (Y=0) plane."""
    if obs_policy.shape[-1] != 57:
        raise ValueError(f"Expected 57-dim S10 policy obs on last dim, got {tuple(obs_policy.shape)}")

    mirrored = obs_policy.clone()
    # base_ang_vel [0:3]: (-wx, +wy, -wz)
    mirrored[..., 0] = -obs_policy[..., 0]
    mirrored[..., 2] = -obs_policy[..., 2]
    # projected_gravity [3:6]: (+gx, -gy, +gz)
    mirrored[..., 4] = -obs_policy[..., 4]
    # velocity_commands [6:9]: (+cmd_vx, -cmd_vy, -cmd_wz)
    mirrored[..., 7] = -obs_policy[..., 7]
    mirrored[..., 8] = -obs_policy[..., 8]
    # joint_pos_rel [9:25], joint_vel [25:41], last_action [41:57]
    perm, sign = _get_perm_and_sign(obs_policy)
    for start in (9, 25, 41):
        sl = slice(start, start + 16)
        mirrored[..., sl] = obs_policy[..., sl].index_select(-1, perm) * sign
    return mirrored


def data_augmentation_s10_lr(
    env: Any,
    obs: Any = None,
    actions: torch.Tensor | None = None,
) -> tuple[Any, torch.Tensor | None]:
    """RSL-RL 5.x left-right symmetry augmentation callback for S10 mirror loss.

    Note: Intended for ``use_mirror_loss=True, use_data_augmentation=False``, where
    ``PPO.update()`` feeds ``batch.observations`` into the actor (which reads only
    ``"policy"``). Non-``policy`` TensorDict keys (such as ``"critic"``) are
    cloned unchanged so TensorDict batch concatenation ``[2B]`` remains valid.
    """
    del env

    obs_aug: Any = None
    if obs is not None:
        if isinstance(obs, torch.Tensor):
            obs_aug = torch.cat([obs, mirror_s10_policy_obs(obs)], dim=0)
        elif hasattr(obs, "clone") and "policy" in obs:
            obs_mirrored = obs.clone()
            obs_mirrored["policy"] = mirror_s10_policy_obs(obs["policy"])
            obs_aug = torch.cat([obs, obs_mirrored], dim=0)
        else:
            raise TypeError(f"Unsupported obs type for data_augmentation_s10_lr: {type(obs)}")

    actions_aug: torch.Tensor | None = None
    if actions is not None:
        actions_aug = torch.cat([actions, mirror_s10_actions(actions)], dim=0)

    return obs_aug, actions_aug
