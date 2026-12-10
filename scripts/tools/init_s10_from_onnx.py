# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""Lossless warm-start helper: load a 57->16 S10 ONNX policy into an RSL-RL actor."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import onnx
from onnx import numpy_helper
import torch
import torch.nn as nn


def extract_mlp_weights_from_onnx(onnx_path: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """Extract (weight, bias) pairs in forward topological order from an ONNX MLP."""
    model = onnx.load(onnx_path)
    inits = {init.name: numpy_helper.to_array(init) for init in model.graph.initializer}

    layers: list[tuple[np.ndarray, np.ndarray]] = []
    for node in model.graph.node:
        if node.op_type == "Gemm":
            w_name = node.input[1]
            b_name = node.input[2] if len(node.input) > 2 else None
            w = inits[w_name].astype(np.float32)
            # Check transB attribute (default 0 in ONNX, PyTorch Gemm uses transB=1)
            trans_b = 0
            for attr in node.attribute:
                if attr.name == "transB":
                    trans_b = int(attr.i)
            if trans_b == 0:
                w = w.T
            b = inits[b_name].astype(np.float32) if b_name is not None else np.zeros(w.shape[0], dtype=np.float32)
            layers.append((w, b))
    if not layers:
        raise ValueError(f"No Gemm layers found in ONNX model: {onnx_path}")
    return layers


def _find_actor_linears(runner: Any) -> tuple[nn.Module, list[nn.Linear]]:
    """Locate the actor module and its nn.Linear layers across RSL-RL 3.x / 5.x."""
    alg = runner.alg
    # RSL-RL 5.x: alg.actor (MLPModel with .mlp nn.Sequential)
    # RSL-RL <=3.x: alg.policy.actor (nn.Sequential)
    actor_mod = None
    if hasattr(alg, "actor") and alg.actor is not None:
        actor_mod = alg.actor
    elif hasattr(alg, "policy") and alg.policy is not None:
        if hasattr(alg.policy, "actor"):
            actor_mod = alg.policy.actor
        else:
            actor_mod = alg.policy
    if actor_mod is None:
        raise RuntimeError("Could not locate actor module on RSL-RL runner.alg")

    mlp_container = actor_mod.mlp if hasattr(actor_mod, "mlp") else actor_mod
    linears = [m for m in mlp_container.modules() if isinstance(m, nn.Linear)]
    if not linears:
        raise RuntimeError(f"No nn.Linear layers found inside actor module: {type(actor_mod)}")
    return actor_mod, linears


def load_onnx_into_rsl_rl_runner(
    runner: Any,
    onnx_path: str,
    init_std: float | None = None,
    verify_rtol_atol: bool = True,
) -> float:
    """Load ONNX MLP weights into an RSL-RL OnPolicyRunner actor losslessly.

    Args:
        runner: Initialized RSL-RL OnPolicyRunner instance.
        onnx_path: Path to the source ONNX policy (e.g. official S10 policy.onnx).
        init_std: Optional action noise std to set after loading weights.
        verify_rtol_atol: If True, run ONNXRuntime parity check and return max_abs_diff.

    Returns:
        Maximum absolute output difference between ONNXRuntime and loaded PyTorch actor.
    """
    onnx_layers = extract_mlp_weights_from_onnx(onnx_path)
    actor_mod, torch_linears = _find_actor_linears(runner)

    if len(onnx_layers) != len(torch_linears):
        raise ValueError(
            f"Layer count mismatch: ONNX has {len(onnx_layers)} Gemm layers, "
            f"RSL-RL actor has {len(torch_linears)} Linear layers."
        )

    device = next(torch_linears[0].parameters()).device
    dtype = next(torch_linears[0].parameters()).dtype

    with torch.no_grad():
        for idx, ((w, b), lin) in enumerate(zip(onnx_layers, torch_linears)):
            if tuple(lin.weight.shape) != tuple(w.shape) or tuple(lin.bias.shape) != tuple(b.shape):
                raise ValueError(
                    f"Shape mismatch at layer {idx}: ONNX ({w.shape}, {b.shape}) vs "
                    f"PyTorch ({tuple(lin.weight.shape)}, {tuple(lin.bias.shape)})"
                )
            lin.weight.copy_(torch.from_numpy(w).to(device=device, dtype=dtype))
            lin.bias.copy_(torch.from_numpy(b).to(device=device, dtype=dtype))

        # Optionally set initial action std for gentle warm-start fine-tuning
        if init_std is not None:
            if init_std <= 0.0:
                raise ValueError(f"init_std must be positive, got {init_std}")
            if hasattr(actor_mod, "distribution") and actor_mod.distribution is not None:
                dist = actor_mod.distribution
                if hasattr(dist, "log_std_param"):
                    dist.log_std_param.fill_(math.log(init_std))
                elif hasattr(dist, "std_param"):
                    dist.std_param.fill_(init_std)
            elif hasattr(runner.alg, "policy") and hasattr(runner.alg.policy, "std"):
                runner.alg.policy.std.fill_(init_std)
            elif hasattr(runner.alg, "policy") and hasattr(runner.alg.policy, "log_std"):
                runner.alg.policy.log_std.fill_(math.log(init_std))

    max_diff = 0.0
    if verify_rtol_atol:
        import onnxruntime as ort

        obs_dim = torch_linears[0].in_features
        rng = np.random.default_rng(42)
        test_obs = rng.standard_normal((16, obs_dim)).astype(np.float32)

        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        out_name = sess.get_outputs()[0].name
        # Handle fixed batch_size=1 ONNX inputs
        ort_outs = np.vstack([
            sess.run([out_name], {in_name: test_obs[i : i + 1]})[0]
            for i in range(test_obs.shape[0])
        ])

        mlp_container = actor_mod.mlp if hasattr(actor_mod, "mlp") else actor_mod
        was_training = mlp_container.training
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        mlp_container.eval()
        with torch.no_grad():
            t_in = torch.from_numpy(test_obs).to(device=device, dtype=torch.float32)
            t_out = mlp_container(t_in).detach().cpu().numpy()
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        if was_training:
            mlp_container.train()

        max_diff = float(np.max(np.abs(ort_outs - t_out)))
        print(
            f"[INFO] Warm-started actor from {onnx_path} "
            f"(layers={len(torch_linears)}, init_std={init_std}, round-trip max_abs_diff={max_diff:.3e})"
        )
        if max_diff >= 1e-4:
            raise RuntimeError(f"ONNX warm-start verification failed: max_abs_diff={max_diff:.3e}")

    return max_diff


def build_frozen_ref_mlp_from_onnx(onnx_path: str, device: torch.device | str) -> nn.Sequential:
    """Build a frozen PyTorch nn.Sequential (Linear + ELU) matching the reference ONNX policy."""
    onnx_layers = extract_mlp_weights_from_onnx(onnx_path)
    modules: list[nn.Module] = []
    for idx, (w, b) in enumerate(onnx_layers):
        lin = nn.Linear(w.shape[1], w.shape[0])
        with torch.no_grad():
            lin.weight.copy_(torch.from_numpy(w))
            lin.bias.copy_(torch.from_numpy(b))
        modules.append(lin)
        if idx < len(onnx_layers) - 1:
            modules.append(nn.ELU())
    ref = nn.Sequential(*modules).to(device).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    return ref


def _pwl_interp(x: torch.Tensor, xs: torch.Tensor, ys: torch.Tensor) -> torch.Tensor:
    """Vectorized 1D piecewise-linear monotone interpolation on GPU."""
    idx = torch.searchsorted(xs, x, right=True) - 1
    idx = torch.clamp(idx, 0, xs.numel() - 2)
    x0 = xs[idx]
    x1 = xs[idx + 1]
    y0 = ys[idx]
    y1 = ys[idx + 1]
    t = torch.clamp((x - x0) / torch.clamp(x1 - x0, min=1e-6), 0.0, 1.0)
    return y0 + t * (y1 - y0)


def calibrate_cmd_for_teacher(cmd: torch.Tensor) -> torch.Tensor:
    """Smooth monotone command-calibration prior mapping deadzone commands to the teacher's
    verified straight, low-torque threshold gaits while preserving identity at normal/high
    speeds and combined rough-terrain locomotion.
    """
    dev, dt = cmd.device, cmd.dtype
    vx, vy, wz = cmd[:, 0], cmd[:, 1], cmd[:, 2]

    xs_x = torch.tensor([-1.8, -0.50, -0.15, -0.05, -0.02, 0.0, 0.02, 0.03, 0.05, 0.10, 0.15, 0.30, 0.50, 1.8], device=dev, dtype=dt)
    ys_x = torch.tensor([-1.8, -0.50, -0.15, -0.055, -0.015, 0.018, 0.078, 0.098, 0.112, 0.152, 0.198, 0.335, 0.515, 1.8], device=dev, dtype=dt)

    xs_y = torch.tensor([-0.80, -0.50, -0.40, -0.30, -0.20, -0.15, -0.10, -0.05, -0.02, 0.0, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.80], device=dev, dtype=dt)
    ys_y = torch.tensor([-0.80, -0.50, -0.390, -0.362, -0.358, -0.355, -0.353, -0.350, -0.338, 0.0, 0.278, 0.286, 0.294, 0.295, 0.296, 0.297, 0.298, 0.300, 0.390, 0.500, 0.80], device=dev, dtype=dt)

    xs_z = torch.tensor([-1.0, -0.50, -0.30, -0.15, -0.05, -0.02, 0.0, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 0.50, 0.80, 1.0], device=dev, dtype=dt)
    ys_z = torch.tensor([-1.0, -0.50, -0.35, -0.255, -0.218, -0.195, 0.0, 0.39, 0.43, 0.468, 0.484, 0.495, 0.508, 0.516, 0.532, 0.580, 0.80, 1.0], device=dev, dtype=dt)

    vx_cal = _pwl_interp(vx, xs_x, ys_x)
    vy_cal = _pwl_interp(vy, xs_y, ys_y)
    wz_cal = _pwl_interp(wz, xs_z, ys_z)

    # Gate X offset strictly off during pure Y/Yaw commands so y_0.05 has ~0 forward drift;
    # gently counter Factory's +0.03 m/s forward creep during pure low-speed +yaw so yaw_0.05 rotates in place.
    g_x = torch.exp(-(torch.square(vy / 0.025) + torch.square(wz / 0.025)))
    g_y = torch.exp(-(torch.square(vx / 0.15) + torch.square(wz / 0.20)))
    g_z = torch.exp(-(torch.square(vx / 0.15) + torch.square(vy / 0.15)))
    pure_pos_yaw_low = g_z * torch.clamp((wz - 0.015) / 0.03, 0.0, 1.0) * torch.exp(-torch.square(wz / 0.25))

    out_x = vx + g_x * (vx_cal - vx) - 0.036 * pure_pos_yaw_low
    out_y = vy + g_y * (vy_cal - vy)
    out_z = wz + g_z * (wz_cal - wz)
    return torch.stack([out_x, out_y, out_z], dim=1)


def install_speed_gated_anchor(
    runner: Any,
    onnx_path: str,
    anchor_coef: float = 2.0,
    cmd_low: float = 0.25,
    cmd_high: float = 0.50,
    cmd_slice: tuple[int, int] = (6, 9),
    max_std: float | None = None,
    calibrated_anchor: bool = False,
) -> None:
    """Attach a speed-gated L2 action-mean anchor (or calibrated DAgger-in-PPO teacher guidance)
    to the factory ONNX policy inside PPO.update().
    """
    if anchor_coef <= 0.0:
        return
    if cmd_high <= cmd_low:
        raise ValueError(f"anchor cmd_high ({cmd_high}) must be > cmd_low ({cmd_low})")

    alg = runner.alg
    ref_mlp = build_frozen_ref_mlp_from_onnx(onnx_path, device=alg.device)
    alg._ref_anchor_mlp = ref_mlp
    alg._anchor_coef = float(anchor_coef)
    alg._anchor_cmd_low = float(cmd_low)
    alg._anchor_cmd_high = float(cmd_high)
    alg._anchor_cmd_slice = cmd_slice
    alg._max_std = float(max_std) if max_std is not None else None
    alg._calibrated_anchor = bool(calibrated_anchor)

    def _anchored_update(self: Any = alg) -> dict[str, float]:
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy = 0.0
        mean_anchor_loss = 0.0

        if self.actor.is_recurrent or self.critic.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        c0, c1 = self._anchor_cmd_slice
        denom = self._anchor_cmd_high - self._anchor_cmd_low

        for batch in generator:
            original_batch_size = batch.observations.batch_size[0]

            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    batch.advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)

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

            # Adaptive KL LR schedule (skipped when schedule == "fixed")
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
                        if not param_group.get("fixed_lr", False):
                            param_group["lr"] = self.learning_rate

            # Surrogate loss
            ratio = torch.exp(actions_log_prob - torch.squeeze(batch.old_actions_log_prob))
            surrogate = -torch.squeeze(batch.advantages) * ratio
            surrogate_clipped = -torch.squeeze(batch.advantages) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            # Value function loss
            if self.use_clipped_value_loss:
                value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                value_losses = (values - batch.returns).pow(2)
                value_losses_clipped = (value_clipped - batch.returns).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (batch.returns - values).pow(2).mean()

            # Axis-aware speed-gated anchor loss toward factory reference policy (real rollout states ONLY;
            # strictly zero anchor gradient on low-speed y/yaw states so self-exciting limit cycles stay undamped):
            # - Forward/combined vx (obstacles/rough terrain): locks cleanly above [cmd_low, cmd_high] (0.22..0.38)
            # - Pure lateral +Y: free <=0.26, locked >=0.38 (leaves y<=0.25 100% free while calming y_0.30)
            # - Pure lateral -Y: free <=0.36, locked >=0.52 (preserves responsive y_-0.30)
            # - Pure Yaw -Z: free <=0.20, locked >=0.34 (preserves factory yaw_-0.50 = -0.38 rad/s)
            # - Pure Yaw +Z: free <=0.38, locked >=0.60 (keeps yaw_+0.50 smooth while freeing +0.02..+0.38)
            obs_pol = batch.observations["policy"][:original_batch_size]
            cmd = obs_pol[:, c0:c1]
            cur_mean = distribution_params[0]
            if self._calibrated_anchor:
                obs_cal = obs_pol.clone()
                obs_cal[:, c0:c1] = calibrate_cmd_for_teacher(cmd)
                with torch.no_grad():
                    ref_mean = self._ref_anchor_mlp(obs_cal)
                cmd_norm = torch.linalg.norm(cmd, dim=-1)
                is_low_or_mid = (cmd_norm <= 0.42).float()
                is_mid_y = (
                    (cmd[:, 0].abs() < 0.03)
                    & (cmd[:, 2].abs() < 0.03)
                    & (cmd[:, 1].abs() >= 0.16)
                    & (cmd[:, 1].abs() <= 0.44)
                ).float()
                w_anchor = 1.0 + 2.5 * is_low_or_mid + 8.0 * is_mid_y
                anchor_loss = (w_anchor * torch.mean((cur_mean - ref_mean).pow(2), dim=-1)).mean()
            else:
                abs_x = cmd[:, 0].abs()
                cmd_y = cmd[:, 1]
                cmd_z = cmd[:, 2]
                w_x = torch.clamp((abs_x - self._anchor_cmd_low) / denom, 0.0, 1.0).pow(2)
                w_y_pos = torch.clamp((cmd_y - 0.25) / 0.10, 0.0, 1.0).pow(2)
                w_y_neg = torch.clamp((-cmd_y - 0.36) / 0.16, 0.0, 1.0).pow(2)
                w_y = torch.maximum(w_y_pos, w_y_neg)
                w_z_neg = 2.0 * torch.clamp((-cmd_z - 0.18) / 0.14, 0.0, 1.0).pow(2)
                w_z_pos = torch.clamp((cmd_z - 0.38) / 0.22, 0.0, 1.0).pow(2)
                w_z = torch.maximum(w_z_pos, w_z_neg)
                w_anchor = torch.maximum(torch.maximum(w_x, w_y), w_z)
                with torch.no_grad():
                    ref_mean = self._ref_anchor_mlp(obs_pol)
                anchor_loss = (w_anchor * torch.mean((cur_mean - ref_mean).pow(2), dim=-1)).mean()

            loss = (
                surrogate_loss
                + self.value_loss_coef * value_loss
                - self.entropy_coef * entropy.mean()
                + self._anchor_coef * anchor_loss
            )

            self.optimizer.zero_grad()
            loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()
            if self._max_std is not None and hasattr(self.actor, "distribution") and self.actor.distribution is not None:
                with torch.no_grad():
                    dist = self.actor.distribution
                    if hasattr(dist, "log_std_param"):
                        dist.log_std_param.clamp_(min=math.log(0.03), max=math.log(self._max_std))
                    elif hasattr(dist, "std_param"):
                        dist.std_param.clamp_(min=0.03, max=self._max_std)

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy.mean().item()
            mean_anchor_loss += anchor_loss.item()

        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates
        mean_anchor_loss /= num_updates
        self.storage.clear()

        return {
            "value": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
            "anchor": mean_anchor_loss,
        }

    alg.update = _anchored_update
    print(
        f"[INFO] Installed speed-gated reference policy anchor "
        f"(coef={anchor_coef}, cmd_low={cmd_low}, cmd_high={cmd_high}, calibrated={calibrated_anchor}) from {onnx_path}"
    )
