# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""S10-scoped RSL-RL 5.0.1 PPO extension with critic warmup and frozen-factory teacher anchoring.

Design goals:
  1. Critic warmup (`critic_warmup_iters`): freezes actor weights & exploration std while
     warming up the randomly initialized asymmetric critic after ONNX actor warm-start,
     preventing random advantages from corrupting the factory gait at iteration 0.
  2. Frozen factory teacher action-anchoring (`teacher_onnx_path`, `teacher_anchor_coef`):
     adds an exact, zero-variance MSE loss pulling the deterministic actor mean toward the
     frozen official factory policy for nominal/high commands (||cmd|| >= 0.28) and obstacle
     terrain (height_scan span > 0.05 m), smoothly decaying to 0 for low-speed commands
     (||cmd|| <= 0.16). Locks in nominal speed calibration, obstacle climbing, gait
     aesthetics, and thermal balance while leaving [0.03, 0.15] completely free for RL.
  3. Conservative action std bounds (`min_action_std`, `max_action_std`) to prevent std
     explosion or premature collapse during fine-tuning.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from .warmstart_utils import FrozenFactoryTeacher

try:
    from rsl_rl.algorithms import PPO as _BasePPO
except ImportError:  # Allow local unit testing without rsl-rl-lib installed
    class _BasePPO:  # type: ignore[no-redef]
        def __init__(self, actor, critic, storage, **kwargs):
            self.actor = actor
            self.critic = critic
            self.storage = storage
            self.device = kwargs.get("device", "cpu")
            self.learning_rate = kwargs.get("learning_rate", 1e-3)
            self.clip_param = kwargs.get("clip_param", 0.2)
            self.value_loss_coef = kwargs.get("value_loss_coef", 1.0)
            self.entropy_coef = kwargs.get("entropy_coef", 0.003)
            self.num_learning_epochs = kwargs.get("num_learning_epochs", 5)
            self.num_mini_batches = kwargs.get("num_mini_batches", 4)
            self.use_clipped_value_loss = kwargs.get("use_clipped_value_loss", True)
            self.desired_kl = kwargs.get("desired_kl", 0.01)
            self.schedule = kwargs.get("schedule", "adaptive")
            self.max_grad_norm = kwargs.get("max_grad_norm", 1.0)
            self.normalize_advantage_per_mini_batch = kwargs.get("normalize_advantage_per_mini_batch", False)
            self.is_multi_gpu = False
            self.gpu_global_rank = 0
            self.gpu_world_size = 1
            self.rnd = None
            self.rnd_optimizer = None
            self.symmetry = None
            self.optimizer = torch.optim.Adam(
                list(self.actor.parameters()) + list(self.critic.parameters()),
                lr=self.learning_rate,
            )


class S10AnchoredPPO(_BasePPO):
    """RSL-RL 5.0.1 PPO with critic-only warmup and deterministic frozen-factory teacher anchor."""

    def __init__(
        self,
        actor: nn.Module,
        critic: nn.Module,
        storage: Any,
        *args: Any,
        critic_warmup_iters: int = 0,
        teacher_onnx_path: str | None = None,
        teacher_anchor_coef: float = 0.0,
        teacher_obstacle_anchor_coef: float = 0.90,
        teacher_anchor_mse_hinge: float = 0.025,
        teacher_obstacle_anchor_mse_hinge: float = 0.015,
        teacher_anchor_x_low: float = 0.35,
        teacher_anchor_x_high: float = 0.50,
        teacher_anchor_y_low: float = 0.42,
        teacher_anchor_y_high: float = 0.52,
        teacher_anchor_w_low: float = 0.64,
        teacher_anchor_w_high: float = 0.80,
        teacher_anchor_terrain_low: float = 0.09,
        teacher_anchor_terrain_high: float = 0.17,
        teacher_anchor_zero_cmd: float = 0.0,
        teacher_anchor_low_speed_terrain_scale: float = 0.0,
        teacher_anchor_leg_weight: float = 1.0,
        teacher_anchor_wheel_weight: float = 1.25,
        min_action_std: float = 0.04,
        min_leg_action_std: float | None = None,
        min_wheel_action_std: float | None = None,
        max_action_std: float = 0.65,
        max_action_std_end: float | None = None,
        std_anneal_start_iter: int = 30,
        std_anneal_end_iter: int = 300,
        stepping_seed_coef: float = 0.0,
        stepping_seed_anneal_start_iter: int = 140,
        stepping_seed_anneal_end_iter: int = 200,
        stepping_seed_y_min: float = 0.032,
        stepping_seed_w_min: float = 0.032,
        stepping_seed_y_pos: float = 0.36,
        stepping_seed_y_neg: float = 0.45,
        stepping_seed_w_pos: float = 0.55,
        stepping_seed_w_neg: float = 0.46,
        stepping_seed_stuck_vel_high_w: float = 0.030,
        **kwargs: Any,
    ) -> None:
        super().__init__(actor, critic, storage, *args, **kwargs)

        self.critic_warmup_iters = int(max(critic_warmup_iters, 0))
        self.teacher_anchor_coef = float(max(teacher_anchor_coef, 0.0))
        self.teacher_obstacle_anchor_coef = float(max(teacher_obstacle_anchor_coef, 0.0))
        self.teacher_anchor_mse_hinge = float(max(teacher_anchor_mse_hinge, 0.0))
        self.teacher_obstacle_anchor_mse_hinge = float(max(teacher_obstacle_anchor_mse_hinge, 0.0))
        self.teacher_anchor_leg_weight = float(teacher_anchor_leg_weight)
        self.teacher_anchor_wheel_weight = float(teacher_anchor_wheel_weight)
        self.min_action_std = float(min_action_std)
        self.min_leg_action_std = float(min_leg_action_std) if min_leg_action_std is not None else None
        self.min_wheel_action_std = float(min_wheel_action_std) if min_wheel_action_std is not None else None
        self.max_action_std = float(max_action_std)
        self.max_action_std_end = float(max_action_std_end) if max_action_std_end is not None else None
        self.std_anneal_start_iter = int(std_anneal_start_iter)
        self.std_anneal_end_iter = int(std_anneal_end_iter)
        self.stepping_seed_coef = float(max(stepping_seed_coef, 0.0))
        self.stepping_seed_anneal_start_iter = int(stepping_seed_anneal_start_iter)
        self.stepping_seed_anneal_end_iter = int(stepping_seed_anneal_end_iter)
        self.stepping_seed_y_min = float(stepping_seed_y_min)
        self.stepping_seed_w_min = float(stepping_seed_w_min)
        self.stepping_seed_y_pos = float(stepping_seed_y_pos)
        self.stepping_seed_y_neg = float(stepping_seed_y_neg)
        self.stepping_seed_w_pos = float(stepping_seed_w_pos)
        self.stepping_seed_w_neg = float(stepping_seed_w_neg)
        self.stepping_seed_stuck_vel_high_w = float(stepping_seed_stuck_vel_high_w)
        self._update_step_count: int = 0

        self.teacher: FrozenFactoryTeacher | None = None
        if teacher_onnx_path:
            self.teacher = FrozenFactoryTeacher(
                onnx_path=teacher_onnx_path,
                device=self.device,
                cmd_x_low=teacher_anchor_x_low,
                cmd_x_high=teacher_anchor_x_high,
                cmd_y_low=teacher_anchor_y_low,
                cmd_y_high=teacher_anchor_y_high,
                cmd_w_low=teacher_anchor_w_low,
                cmd_w_high=teacher_anchor_w_high,
                terrain_low=teacher_anchor_terrain_low,
                terrain_high=teacher_anchor_terrain_high,
                zero_cmd_anchor=teacher_anchor_zero_cmd,
                low_speed_terrain_scale=teacher_anchor_low_speed_terrain_scale,
            )
            print(
                f"[S10AnchoredPPO] Loaded frozen factory teacher from {teacher_onnx_path} "
                f"(flat_coef={self.teacher_anchor_coef:.3f} hinge={self.teacher_anchor_mse_hinge:.4f}, "
                f"obs_coef={self.teacher_obstacle_anchor_coef:.2f} hinge={self.teacher_obstacle_anchor_mse_hinge:.4f} h=[{teacher_anchor_terrain_low},{teacher_anchor_terrain_high}], "
                f"x=[{teacher_anchor_x_low},{teacher_anchor_x_high}], "
                f"y=[{teacher_anchor_y_low},{teacher_anchor_y_high}], "
                f"w=[{teacher_anchor_w_low},{teacher_anchor_w_high}], "
                f"std_anneal={self.max_action_std}->{self.max_action_std_end}@{self.std_anneal_start_iter}..{self.std_anneal_end_iter}, "
                f"seed={self.stepping_seed_coef:.2f}(min={self.stepping_seed_y_min}/{self.stepping_seed_w_min},y=+{self.stepping_seed_y_pos}/-{self.stepping_seed_y_neg},w=+{self.stepping_seed_w_pos}/-{self.stepping_seed_w_neg},w_hi={self.stepping_seed_stuck_vel_high_w})@{self.stepping_seed_anneal_start_iter}..{self.stepping_seed_anneal_end_iter}, "
                f"warmup_iters={self.critic_warmup_iters})"
            )

    def get_current_max_action_std(self, step_idx: int | None = None) -> float:
        """Cosine-annealed upper action std cap that removes the training noise crutch."""
        if self.max_action_std_end is None:
            return self.max_action_std
        step = self._update_step_count if step_idx is None else int(step_idx)
        if step <= self.std_anneal_start_iter:
            return self.max_action_std
        if step >= self.std_anneal_end_iter:
            return self.max_action_std_end
        span = max(self.std_anneal_end_iter - self.std_anneal_start_iter, 1)
        frac = float(step - self.std_anneal_start_iter) / float(span)
        cos_w = 0.5 * (1.0 + math.cos(math.pi * frac))
        return self.max_action_std_end + (self.max_action_std - self.max_action_std_end) * cos_w

    def get_current_stepping_seed_coef(self, step_idx: int | None = None) -> float:
        """Linearly annealed stuck-only stepping seed coefficient (strictly 0.0 after anneal_end)."""
        if self.stepping_seed_coef <= 0.0:
            return 0.0
        step = self._update_step_count if step_idx is None else int(step_idx)
        if step < self.critic_warmup_iters or step >= self.stepping_seed_anneal_end_iter:
            return 0.0
        if step <= self.stepping_seed_anneal_start_iter:
            return self.stepping_seed_coef
        span = max(self.stepping_seed_anneal_end_iter - self.stepping_seed_anneal_start_iter, 1)
        frac = float(step - self.stepping_seed_anneal_start_iter) / float(span)
        return self.stepping_seed_coef * max(0.0, 1.0 - frac)

    def _clamp_actor_std(self, step_idx: int | None = None) -> None:
        dist = getattr(self.actor, "distribution", None)
        if dist is None:
            return
        cur_max_std = self.get_current_max_action_std(step_idx=step_idx)
        with torch.no_grad():
            param = None
            is_log = False
            if hasattr(dist, "log_std_param") and dist.log_std_param is not None:
                param = dist.log_std_param
                is_log = True
            elif hasattr(dist, "std_param") and dist.std_param is not None:
                param = dist.std_param
                is_log = False
            if param is None:
                return

            has_split = (
                (self.min_leg_action_std is not None or self.min_wheel_action_std is not None)
                and param.numel() == 16
            )
            if has_split:
                leg_lo = max(self.min_leg_action_std if self.min_leg_action_std is not None else self.min_action_std, 1e-4)
                whl_lo = max(self.min_wheel_action_std if self.min_wheel_action_std is not None else self.min_action_std, 1e-4)
                hi = max(cur_max_std, 1e-4)
                leg_lo = min(leg_lo, hi)
                whl_lo = min(whl_lo, hi)
                lo_vec = torch.empty_like(param)
                lo_vec[:12] = math.log(leg_lo) if is_log else leg_lo
                lo_vec[12:] = math.log(whl_lo) if is_log else whl_lo
                hi_vec = torch.full_like(param, math.log(hi) if is_log else hi)
                param.copy_(torch.clamp(param, min=lo_vec, max=hi_vec))
            else:
                lo = max(self.min_action_std, 1e-4)
                hi = max(cur_max_std, lo)
                if is_log:
                    param.clamp_(min=math.log(lo), max=math.log(hi))
                else:
                    param.clamp_(min=lo, max=hi)

    def _critic_only_update(self) -> dict[str, float]:
        """Update only critic parameters while keeping the warm-started actor frozen."""
        mean_value_loss = 0.0
        if getattr(self.actor, "is_recurrent", False) or getattr(self.critic, "is_recurrent", False):
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        for batch in generator:
            values = self.critic(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1])
            if self.use_clipped_value_loss:
                value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                value_losses = (values - batch.returns).pow(2)
                value_losses_clipped = (value_clipped - batch.returns).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (batch.returns - values).pow(2).mean()

            loss = self.value_loss_coef * value_loss

            self.optimizer.zero_grad()
            loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            # Ensure zero gradient on actor parameters during critic warmup
            for p in self.actor.parameters():
                p.grad = None
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()

            mean_value_loss += float(value_loss.item())

        num_updates = max(self.num_learning_epochs * self.num_mini_batches, 1)
        mean_value_loss /= num_updates
        self.storage.clear()
        return {
            "value": mean_value_loss,
            "surrogate": 0.0,
            "entropy": 0.0,
            "teacher_anchor": 0.0,
            "stepping_seed": 0.0,
        }

    def update(self) -> dict[str, float]:
        """Run critic-only warmup or full PPO + frozen-factory teacher anchor update."""
        step_idx = self._update_step_count
        self._update_step_count += 1

        if step_idx < self.critic_warmup_iters:
            return self._critic_only_update()

        cur_seed_coef = self.get_current_stepping_seed_coef(step_idx=step_idx)
        has_anchor = (self.teacher_anchor_coef > 0.0) or (self.teacher_obstacle_anchor_coef > 0.0)
        if self.teacher is None or (not has_anchor and cur_seed_coef <= 0.0):
            loss_dict = super().update()
            self._clamp_actor_std(step_idx=step_idx)
            return loss_dict

        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy = 0.0
        mean_anchor_loss = 0.0
        mean_seed_loss = 0.0
        mean_rnd_loss = 0.0 if self.rnd else None
        mean_symmetry_loss = 0.0 if self.symmetry else None

        if getattr(self.actor, "is_recurrent", False) or getattr(self.critic, "is_recurrent", False):
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        for batch in generator:
            original_batch_size = batch.observations.batch_size[0]

            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    batch.advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)

            if self.symmetry and self.symmetry["use_data_augmentation"]:
                data_augmentation_func = self.symmetry["data_augmentation_func"]
                batch.observations, batch.actions = data_augmentation_func(
                    env=self.symmetry["_env"],
                    obs=batch.observations,
                    actions=batch.actions,
                )
                num_aug = int(batch.observations.batch_size[0] / original_batch_size)
                batch.old_actions_log_prob = batch.old_actions_log_prob.repeat(num_aug, 1)
                batch.values = batch.values.repeat(num_aug, 1)
                batch.advantages = batch.advantages.repeat(num_aug, 1)
                batch.returns = batch.returns.repeat(num_aug, 1)

            self.actor(
                batch.observations,
                masks=batch.masks,
                hidden_state=batch.hidden_states[0],
                stochastic_output=True,
            )
            actions_log_prob = self.actor.get_output_log_prob(batch.actions)
            values = self.critic(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1])
            distribution_params = tuple(p[:original_batch_size] for p in self.actor.output_distribution_params)
            entropy = self.actor.output_entropy[:original_batch_size]

            # Adaptive KL learning rate schedule
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params)
                    kl_mean = torch.mean(kl)
                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size
                    if self.gpu_global_rank == 0:
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

            # Surrogate PPO objective
            ratio = torch.exp(actions_log_prob - torch.squeeze(batch.old_actions_log_prob))
            surrogate = -torch.squeeze(batch.advantages) * ratio
            surrogate_clipped = -torch.squeeze(batch.advantages) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            # Value loss
            if self.use_clipped_value_loss:
                value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                value_losses = (values - batch.returns).pow(2)
                value_losses_clipped = (value_clipped - batch.returns).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (batch.returns - values).pow(2).mean()

            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()

            # Exact deterministic frozen-factory teacher anchor loss (nominal speeds & obstacles)
            obs_policy = batch.observations["policy"][:original_batch_size]
            obs_critic = (
                batch.observations["critic"][:original_batch_size]
                if "critic" in batch.observations.keys()
                else None
            )
            pred_mean_actions = self.actor.output_mean[:original_batch_size]
            if self.teacher_anchor_coef > 0.0 or self.teacher_obstacle_anchor_coef > 0.0:
                if self.teacher_anchor_coef > 0.0:
                    obs_boost = self.teacher_obstacle_anchor_coef / self.teacher_anchor_coef
                    anchor_loss, _ = self.teacher.compute_anchor_loss(
                        obs_policy=obs_policy,
                        pred_actions=pred_mean_actions,
                        critic_obs=obs_critic,
                        leg_weight=self.teacher_anchor_leg_weight,
                        wheel_weight=self.teacher_anchor_wheel_weight,
                        anchor_mse_hinge=self.teacher_anchor_mse_hinge,
                        obstacle_anchor_boost=obs_boost,
                        obstacle_anchor_hinge=self.teacher_obstacle_anchor_mse_hinge,
                    )
                    loss = loss + self.teacher_anchor_coef * anchor_loss
                else:
                    # Pure obstacle anchor mode (flat_coef == 0, obs_coef > 0)
                    anchor_loss, _ = self.teacher.compute_anchor_loss(
                        obs_policy=obs_policy,
                        pred_actions=pred_mean_actions,
                        critic_obs=obs_critic,
                        leg_weight=self.teacher_anchor_leg_weight,
                        wheel_weight=self.teacher_anchor_wheel_weight,
                        anchor_mse_hinge=1e9,
                        obstacle_anchor_boost=1.0,
                        obstacle_anchor_hinge=self.teacher_obstacle_anchor_mse_hinge,
                    )
                    loss = loss + self.teacher_obstacle_anchor_coef * anchor_loss
            else:
                anchor_loss = pred_mean_actions.sum() * 0.0

            # Optional annealed asymmetric stuck-only Factory stepping seed (leg-only, strictly 0 after anneal_end)
            if cur_seed_coef > 0.0:
                seed_loss, _ = self.teacher.compute_stuck_stepping_seed_loss(
                    obs_policy=obs_policy,
                    pred_actions=pred_mean_actions,
                    critic_obs=obs_critic,
                    y_min=self.stepping_seed_y_min,
                    w_min=self.stepping_seed_w_min,
                    y_seed_pos=self.stepping_seed_y_pos,
                    y_seed_neg=self.stepping_seed_y_neg,
                    w_seed_pos=self.stepping_seed_w_pos,
                    w_seed_neg=self.stepping_seed_w_neg,
                    stuck_vel_high_w=self.stepping_seed_stuck_vel_high_w,
                )
                loss = loss + cur_seed_coef * seed_loss
            else:
                seed_loss = pred_mean_actions.sum() * 0.0

            # Optional symmetry loss (preserved from RSL-RL 5.0.1)
            if self.symmetry:
                if not self.symmetry["use_data_augmentation"]:
                    data_augmentation_func = self.symmetry["data_augmentation_func"]
                    batch.observations, _ = data_augmentation_func(
                        obs=batch.observations, actions=None, env=self.symmetry["_env"]
                    )
                mean_actions = self.actor(batch.observations.detach().clone())
                action_mean_orig = mean_actions[:original_batch_size]
                _, actions_mean_symm = data_augmentation_func(
                    obs=None, actions=action_mean_orig, env=self.symmetry["_env"]
                )
                symmetry_loss = nn.functional.mse_loss(
                    mean_actions[original_batch_size:], actions_mean_symm.detach()[original_batch_size:]
                )
                if self.symmetry["use_mirror_loss"]:
                    loss = loss + self.symmetry["mirror_loss_coeff"] * symmetry_loss
                else:
                    symmetry_loss = symmetry_loss.detach()

            # Optional RND loss
            if self.rnd:
                with torch.no_grad():
                    rnd_state = self.rnd.get_rnd_state(batch.observations[:original_batch_size])
                    rnd_state = self.rnd.state_normalizer(rnd_state)
                rnd_loss = nn.functional.mse_loss(self.rnd.predictor(rnd_state), self.rnd.target(rnd_state).detach())

            self.optimizer.zero_grad()
            loss.backward()
            if self.rnd:
                self.rnd_optimizer.zero_grad()
                rnd_loss.backward()

            if self.is_multi_gpu:
                self.reduce_parameters()

            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()
            self._clamp_actor_std(step_idx=step_idx)
            if self.rnd_optimizer:
                self.rnd_optimizer.step()

            mean_value_loss += float(value_loss.item())
            mean_surrogate_loss += float(surrogate_loss.item())
            mean_entropy += float(entropy.mean().item())
            mean_anchor_loss += float(anchor_loss.item())
            mean_seed_loss += float(seed_loss.item())
            if mean_rnd_loss is not None:
                mean_rnd_loss += float(rnd_loss.item())
            if mean_symmetry_loss is not None:
                mean_symmetry_loss += float(symmetry_loss.item())

        num_updates = max(self.num_learning_epochs * self.num_mini_batches, 1)
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates
        mean_anchor_loss /= num_updates
        mean_seed_loss /= num_updates
        if mean_rnd_loss is not None:
            mean_rnd_loss /= num_updates
        if mean_symmetry_loss is not None:
            mean_symmetry_loss /= num_updates

        self.storage.clear()

        loss_dict: dict[str, float] = {
            "value": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
            "teacher_anchor": mean_anchor_loss,
            "stepping_seed": mean_seed_loss,
        }
        if self.rnd:
            loss_dict["rnd"] = mean_rnd_loss  # type: ignore[assignment]
        if self.symmetry:
            loss_dict["symmetry"] = mean_symmetry_loss  # type: ignore[assignment]
        return loss_dict
