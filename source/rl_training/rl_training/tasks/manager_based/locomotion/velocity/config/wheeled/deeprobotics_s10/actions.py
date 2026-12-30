# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""S10-isolated delayed actuator actions modeling 0..24 ms real-robot CAN/SDK latency.

Kept strictly inside ``deeprobotics_s10`` so shared locomotion tasks remain untouched.
Restores ``_raw_actions`` to the un-delayed policy output so ``mdp.last_action`` in the
57-D observation matches ``sdk_deploy`` exactly, while actuators receive the delayed target.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING

import torch
from isaaclab.envs import ManagerBasedEnv
from isaaclab.utils import configclass

import rl_training.tasks.manager_based.locomotion.velocity.mdp as mdp


class _DelayedActionMixin:
    """Per-episode randomized continuous action delay (0..2 control steps = 0..40 ms at 50 Hz)."""

    def _init_delay_buffers(self) -> None:
        self._act_hist_1 = torch.zeros((self.num_envs, self.action_dim), dtype=torch.float32, device=self.device)
        self._act_hist_2 = torch.zeros((self.num_envs, self.action_dim), dtype=torch.float32, device=self.device)
        self._delay_steps = torch.zeros((self.num_envs, 1), dtype=torch.float32, device=self.device)
        self._sample_delays(None)

    def _sample_delays(self, env_ids: Sequence[int] | torch.Tensor | None) -> None:
        max_d = float(getattr(self.cfg, "max_delay_steps", 1.15))
        min_d = float(getattr(self.cfg, "min_delay_steps", 0.0))
        zero_p = float(getattr(self.cfg, "zero_delay_prob", 0.20))
        if env_ids is None:
            n = self.num_envs
            d = torch.empty((n, 1), dtype=torch.float32, device=self.device).uniform_(min_d, max_d)
            if zero_p > 0.0:
                d = torch.where(torch.rand((n, 1), device=self.device) < zero_p, torch.zeros_like(d), d)
            self._delay_steps.copy_(d)
            self._act_hist_1.zero_()
            self._act_hist_2.zero_()
        else:
            idx = env_ids
            n = len(idx)
            if n == 0:
                return
            d = torch.empty((n, 1), dtype=torch.float32, device=self.device).uniform_(min_d, max_d)
            if zero_p > 0.0:
                d = torch.where(torch.rand((n, 1), device=self.device) < zero_p, torch.zeros_like(d), d)
            self._delay_steps[idx] = d
            self._act_hist_1[idx] = 0.0
            self._act_hist_2[idx] = 0.0

    def _compute_delayed(self, actions: torch.Tensor) -> torch.Tensor:
        d = self._delay_steps
        w1 = torch.clamp(d, 0.0, 1.0)
        w2 = torch.clamp(d - 1.0, 0.0, 1.0)
        a_01 = (1.0 - w1) * actions + w1 * self._act_hist_1
        a_12 = (1.0 - w2) * self._act_hist_1 + w2 * self._act_hist_2
        delayed = torch.where(d <= 1.0, a_01, a_12)
        self._act_hist_2.copy_(self._act_hist_1)
        self._act_hist_1.copy_(actions)
        return delayed


class S10DelayedJointPositionAction(_DelayedActionMixin, mdp.JointPositionAction):
    """JointPositionAction with randomized per-episode continuous communication delay."""

    cfg: S10DelayedJointPositionActionCfg

    def __init__(self, cfg: S10DelayedJointPositionActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._init_delay_buffers()

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        self._sample_delays(env_ids)

    def process_actions(self, actions: torch.Tensor) -> None:
        delayed = self._compute_delayed(actions)
        super().process_actions(delayed)
        # Keep _raw_actions as the un-delayed policy output so obs[41:57] matches sdk_deploy.
        self._raw_actions[:] = actions


class S10DelayedJointVelocityAction(_DelayedActionMixin, mdp.JointVelocityAction):
    """JointVelocityAction with randomized per-episode continuous communication delay."""

    cfg: S10DelayedJointVelocityActionCfg

    def __init__(self, cfg: S10DelayedJointVelocityActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._init_delay_buffers()

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        self._sample_delays(env_ids)

    def process_actions(self, actions: torch.Tensor) -> None:
        delayed = self._compute_delayed(actions)
        super().process_actions(delayed)
        self._raw_actions[:] = actions


@configclass
class S10DelayedJointPositionActionCfg(mdp.JointPositionActionCfg):
    """Config for S10DelayedJointPositionAction."""

    class_type: type = S10DelayedJointPositionAction
    min_delay_steps: float = 0.0
    max_delay_steps: float = 1.15
    zero_delay_prob: float = 0.20


@configclass
class S10DelayedJointVelocityActionCfg(mdp.JointVelocityActionCfg):
    """Config for S10DelayedJointVelocityAction."""

    class_type: type = S10DelayedJointVelocityAction
    min_delay_steps: float = 0.0
    max_delay_steps: float = 1.15
    zero_delay_prob: float = 0.20
