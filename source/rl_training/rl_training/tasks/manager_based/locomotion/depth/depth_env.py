# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Pure-PPO depth parkour environment with curriculum-aware reward groups."""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv, VecEnvStepReturn

from .managers import DummyRewardCfg, MultiRewardCfg, MultiRewardManager


def _reward_dict_to_vector(rew: dict[str, torch.Tensor]) -> torch.Tensor:
    tensors = tuple(rew.values())
    if not tensors:
        raise ValueError("MultiRewardManager produced an empty reward dict.")
    out = torch.stack(tensors, dim=-1)
    return out.squeeze(-1) if out.shape[-1] == 1 else out


class DepthEnv(ManagerBasedRLEnv):
    """Manager-based environment using :class:`MultiRewardManager` without AMP."""

    def load_managers(self):
        reward_group_cfg = None
        if isinstance(self.cfg.rewards, MultiRewardCfg):
            reward_group_cfg = self.cfg.rewards
            self.cfg.rewards = DummyRewardCfg()
        super().load_managers()
        if reward_group_cfg is not None:
            self.cfg.rewards = reward_group_cfg
            self.reward_manager = MultiRewardManager(reward_group_cfg, self)
            print("[INFO] Multi Reward Manager: ", self.reward_manager)

    def step(self, action: torch.Tensor) -> VecEnvStepReturn:
        obs, rew, terminated, truncated, extras = super().step(action)
        if isinstance(rew, dict):
            rew = _reward_dict_to_vector(rew)
            self.reward_buf = rew
        return obs, rew, terminated, truncated, extras
