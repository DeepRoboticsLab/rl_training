# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Grouped rewards with independent per-environment curriculum weights."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from prettytable import PrettyTable

from isaaclab.managers import ManagerTermBase, RewardManager, RewardTermCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from .manager_term_cfg import MultiRewardCfg


class MultiRewardManager(RewardManager):
    def __init__(self, cfg: MultiRewardCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._episode_sums = {
            term: torch.zeros(self.num_envs, device=self.device)
            for terms in self.__group_term_names.values() for term in terms
        }
        self._reward_buf = {
            group: torch.zeros(self.num_envs, device=self.device) for group in self.__group_term_cfgs
        }
        self._termwise_reward_buf = {
            group: {term: torch.zeros(self.num_envs, device=self.device) for term in self.__group_term_names[group]}
            for group in self.__group_term_cfgs
        }
        self._per_env_term_weights = {
            group: {
                term: torch.full((self.num_envs,), float(cfg.weight), device=self.device)
                for term, cfg in zip(self.__group_term_names[group], cfgs)
            }
            for group, cfgs in self.__group_term_cfgs.items()
        }

    def __str__(self) -> str:
        msg = f"<MultiRewardManager> contains {len(self.__group_term_names)} active groups.\n"
        msg += f"and {sum(map(len, self.__group_term_names.values()))} active reward terms.\n"
        table = PrettyTable(["Index", "Group", "Name", "Weight"])
        table.title = "Active Reward Group Terms"
        index = 0
        for group, terms in self.__group_term_names.items():
            for term, cfg in zip(terms, self.__group_term_cfgs[group]):
                table.add_row([index, group, term, cfg.weight])
                index += 1
        return msg + table.get_string() + "\n"

    @property
    def active_terms(self):
        return self.__group_term_names

    @property
    def num_rewards(self) -> int:
        return len(self.__group_term_names)

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, torch.Tensor]:
        env_ids = range(self.num_envs) if env_ids is None else env_ids
        extras = {}
        for key, sums in self._episode_sums.items():
            extras["Episode_Reward/" + key] = sums[env_ids].mean() / self._env.max_episode_length_s
            sums[env_ids] = 0.0
        for terms in self.__group_class_term_cfgs.values():
            for term_cfg in terms:
                term_cfg.func.reset(env_ids=env_ids)
        return extras

    def compute(self, dt: float) -> dict[str, torch.Tensor]:
        for group in self.__group_term_cfgs:
            method = self.__group_term_combine_methods.get(group, "sum")
            if method == "sum":
                self._reward_buf[group].zero_()
            elif method == "prod":
                self._reward_buf[group].fill_(dt)
            else:
                raise ValueError(f"Invalid term combine method: {method}")
            for term, cfg in zip(self.__group_term_names[group], self.__group_term_cfgs[group]):
                weights = self._per_env_term_weights[group][term]
                if not torch.any(weights):
                    self._termwise_reward_buf[group][term].zero_()
                    continue
                value = cfg.func(self._env, **cfg.params) * weights
                if method == "sum":
                    self._reward_buf[group] += value * dt
                else:
                    self._reward_buf[group] *= value
                self._termwise_reward_buf[group][term] = value
                self._episode_sums[term] += value * dt
        return self._reward_buf

    def _group_and_index(self, term_name: str, group_name: str | None):
        group = next(iter(self.__group_term_names)) if group_name is None else group_name
        if group not in self.__group_term_names or term_name not in self.__group_term_names[group]:
            raise ValueError(f"Reward term '{term_name}' not found in group '{group}'.")
        return group, self.__group_term_names[group].index(term_name)

    def get_term_cfg(self, term_name: str, group_name: str | None = None) -> RewardTermCfg:
        group, index = self._group_and_index(term_name, group_name)
        return self.__group_term_cfgs[group][index]

    def get_per_env_term_weights(self, term_name: str, group_name: str | None = None) -> torch.Tensor:
        group, _ = self._group_and_index(term_name, group_name)
        return self._per_env_term_weights[group][term_name]

    def set_term_weight_for_envs(self, term_name: str, env_ids, weights, group_name: str | None = None) -> None:
        group, _ = self._group_and_index(term_name, group_name)
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        env_idx = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        if isinstance(weights, (float, int)):
            weights = torch.full((env_idx.numel(),), float(weights), device=self.device)
        weights = torch.as_tensor(weights, dtype=torch.float, device=self.device)
        if weights.numel() != env_idx.numel():
            raise ValueError("weights length must match env_ids length")
        self._per_env_term_weights[group][term_name][env_idx] = weights

    def get_active_iterable_terms(self, env_idx: int):
        return [
            (f"{group}-{term}", [self._termwise_reward_buf[group][term][env_idx].cpu().item()])
            for group, terms in self.__group_term_names.items() for term in terms
        ]

    def _prepare_terms(self):
        self.__group_term_names: dict[str, list[str]] = {}
        self.__group_term_cfgs: dict[str, list[RewardTermCfg]] = {}
        self.__group_class_term_cfgs: dict[str, list[RewardTermCfg]] = {}
        self.__group_term_combine_methods: dict[str, str] = {}
        groups = self.cfg.items() if isinstance(self.cfg, dict) else self.cfg.__dict__.items()
        for group, group_cfg in groups:
            if group_cfg is None:
                continue
            terms = group_cfg.items() if isinstance(group_cfg, dict) else group_cfg.__dict__.items()
            for term, cfg in terms:
                if cfg is None:
                    continue
                if term == "combine_method" and isinstance(cfg, str):
                    self.__group_term_combine_methods[group] = cfg
                    continue
                if not isinstance(cfg, RewardTermCfg):
                    raise TypeError(f"Configuration for '{group}.{term}' is not RewardTermCfg: {type(cfg)}")
                self._resolve_common_term_cfg(term, cfg, min_argc=1)
                self.__group_term_names.setdefault(group, []).append(term)
                self.__group_term_cfgs.setdefault(group, []).append(cfg)
                self.__group_class_term_cfgs.setdefault(group, [])
                if isinstance(cfg.func, ManagerTermBase):
                    self.__group_class_term_cfgs[group].append(cfg)
