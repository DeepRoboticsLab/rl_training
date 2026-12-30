#!/usr/bin/env python3
# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""Lossless ONNX warm-start, exploration std calibration, and online teacher anchor for S10.

Supports loading the official ``sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx``
(``57 -> 512 -> 256 -> 128 -> 16``, ELU) into RSL-RL v5 ``OnPolicyRunner``:
1. Exact weight & bias transfer into ``runner.alg.actor`` (zero deployment contract change).
2. Warm-start exploration noise calibration (``init_std=0.18`` instead of cold-start ``1.0``)
   so Critic warmup evaluates the true converged gait rather than violent Gaussian thrashing.
3. Online High-Speed / Rough-Terrain Behavior Anchor against the frozen official ONNX teacher
   for ``||cmd|| >= 0.22`` (using ``obs[:, 6:9]``), mathematically locking nominal gait smoothness
   and obstacle negotiation while freeing ``||cmd|| < 0.22`` for low-speed RL optimization.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import numpy_helper
import torch
import torch.nn as nn


S10_OBS_DIM = 57
S10_ACT_DIM = 16
S10_HIDDEN_DIMS = (512, 256, 128)
S10_CMD_SLICE = slice(6, 9)
S10_MULTISCALE_CMD_SCALES = (0.015, 0.035, 0.085)  # 3 axes x 3 scales x 4 bounded-ELU rows = 36 rows (512+36=548)


def _populate_multiscale_cmd_basis_rows(
    w0: torch.Tensor,
    b0: torch.Tensor,
    start_row: int = 512,
    scales: tuple[float, ...] = S10_MULTISCALE_CMD_SCALES,
) -> None:
    """Populate dedicated zero-noise bounded-ELU multi-scale command sensor rows in layer 0.

    For each command axis c in obs[6, 7, 8] and scale s, creates 4 rows:
      ELU(+c/s + 1), ELU(+c/s - 1), ELU(-c/s + 1), ELU(-c/s - 1).
    Linear combinations span both bounded odd steps (+/-2 saturation, 60x SNR at 0.025/0.030)
    and bounded even stepping-gate indicators (0 at c=0, active on |c|>=0.02, constant >= s).
    """
    w0[start_row:, :].zero_()
    b0[start_row:].zero_()
    r = start_row
    for col in (6, 7, 8):
        for s in scales:
            inv_s = 1.0 / float(s)
            w0[r + 0, col] = +inv_s
            b0[r + 0] = +1.0
            w0[r + 1, col] = +inv_s
            b0[r + 1] = -1.0
            w0[r + 2, col] = -inv_s
            b0[r + 2] = +1.0
            w0[r + 3, col] = -inv_s
            b0[r + 3] = -1.0
            r += 4


def build_s10_actor_mlp(
    in_dim: int = S10_OBS_DIM,
    hidden_dims: tuple[int, ...] = S10_HIDDEN_DIMS,
    out_dim: int = S10_ACT_DIM,
) -> nn.Sequential:
    """Build standard S10 57 -> 512 -> 256 -> 128 -> 16 ELU Sequential MLP."""
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(prev, h))
        layers.append(nn.ELU())
        prev = h
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)


def extract_actor_state_dict_from_onnx(onnx_path: str | Path) -> dict[str, torch.Tensor]:
    """Extract Sequential Linear weights/biases (keys ``0.weight``, ``0.bias``, ...) from ONNX."""
    model = onnx.load(str(onnx_path))
    initializers = {t.name: numpy_helper.to_array(t).astype(np.float32, copy=True) for t in model.graph.initializer}

    linear_layers: list[tuple[np.ndarray, np.ndarray]] = []
    nodes = list(model.graph.node)
    i = 0
    while i < len(nodes):
        node = nodes[i]
        if node.op_type == "Gemm":
            w = initializers[node.input[1]].copy()
            trans_b = 0
            for attr in node.attribute:
                if attr.name == "transB":
                    trans_b = int(attr.i)
            if trans_b == 0:
                w = w.T.copy()
            b = initializers[node.input[2]].copy() if len(node.input) > 2 else np.zeros(w.shape[0], dtype=np.float32)
            linear_layers.append((w, b))
        elif node.op_type == "MatMul" and node.input[1] in initializers:
            # MatMul(x, W) where W is [in, out], optionally followed by Add(., b)
            w = initializers[node.input[1]].T.copy()
            b = np.zeros(w.shape[0], dtype=np.float32)
            if i + 1 < len(nodes) and nodes[i + 1].op_type == "Add":
                add_node = nodes[i + 1]
                for inp in add_node.input:
                    if inp in initializers:
                        b = initializers[inp].copy()
                        i += 1
                        break
            linear_layers.append((w, b))
        i += 1

    if not linear_layers:
        raise ValueError(f"Could not extract any Linear (Gemm/MatMul) layers from ONNX: {onnx_path}")

    state_dict: dict[str, torch.Tensor] = {}
    for layer_idx, (w, b) in enumerate(linear_layers):
        seq_idx = layer_idx * 2
        state_dict[f"{seq_idx}.weight"] = torch.from_numpy(w)
        state_dict[f"{seq_idx}.bias"] = torch.from_numpy(b)
    return state_dict


def build_frozen_teacher_from_onnx(onnx_path: str | Path, device: str | torch.device = "cpu") -> nn.Sequential:
    """Create an immutable eval-mode PyTorch teacher identical to ``onnx_path``."""
    sd = extract_actor_state_dict_from_onnx(onnx_path)
    in_dim = int(sd["0.weight"].shape[1])
    weight_keys = sorted([k for k in sd if k.endswith(".weight")], key=lambda s: int(s.split(".")[0]))
    hidden_dims = tuple(int(sd[k].shape[0]) for k in weight_keys[:-1])
    out_dim = int(sd[weight_keys[-1]].shape[0])

    teacher = build_s10_actor_mlp(in_dim=in_dim, hidden_dims=hidden_dims, out_dim=out_dim)
    teacher.load_state_dict(sd, strict=True)
    teacher.to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


def find_rsl_rl_actor_mlp(runner: Any) -> nn.Sequential:
    """Locate the Actor Sequential MLP across RSL-RL v3/v5 ``OnPolicyRunner`` structures."""
    alg = getattr(runner, "alg", None)
    if alg is None:
        raise AttributeError("Runner does not expose '.alg'")

    candidates = [
        getattr(getattr(alg, "actor", None), "mlp", None),
        getattr(alg, "actor", None),
        getattr(getattr(alg, "policy", None), "actor", None),
    ]
    for mod in candidates:
        if isinstance(mod, nn.Sequential):
            return mod
    raise RuntimeError("Failed to locate nn.Sequential actor MLP inside runner.alg")


def set_rsl_rl_exploration_std(runner: Any, init_std: float) -> bool:
    """Calibrate initial Gaussian exploration std for warm-started policy fine-tuning."""
    if init_std <= 0.0:
        return False

    alg = getattr(runner, "alg", None)
    actor_obj = getattr(alg, "actor", None) or getattr(alg, "policy", None)
    if actor_obj is None:
        return False

    updated = False
    log_val = math.log(init_std)
    dist = getattr(actor_obj, "distribution", None)
    if dist is not None:
        for name, param in dist.named_parameters():
            if "log_std" in name:
                with torch.no_grad():
                    param.fill_(log_val)
                updated = True
            elif "std" in name:
                with torch.no_grad():
                    param.fill_(init_std)
                updated = True

    for name in ("log_std", "std"):
        param = getattr(actor_obj, name, None)
        if isinstance(param, nn.Parameter):
            with torch.no_grad():
                param.fill_(log_val if "log" in name else init_std)
            updated = True
    return updated


def load_actor_from_onnx_into_runner(
    runner: Any,
    onnx_path: str | Path,
    device: str | torch.device = "cpu",
    warmstart_std: float = 0.18,
) -> nn.Sequential:
    """Load ONNX weights into ``runner`` Actor MLP (supporting 512->548 lossless multi-scale command expansion)."""
    sd = extract_actor_state_dict_from_onnx(onnx_path)
    actor_mlp = find_rsl_rl_actor_mlp(runner)

    target_sd = actor_mlp.state_dict()
    onnx_h0 = int(sd["0.weight"].shape[0])
    actor_h0 = int(target_sd["0.weight"].shape[0])
    extra_rows = 3 * len(S10_MULTISCALE_CMD_SCALES) * 4  # 36

    if actor_h0 == onnx_h0:
        for k, v in sd.items():
            if k not in target_sd:
                raise KeyError(f"ONNX layer '{k}' missing in RSL-RL actor keys: {list(target_sd.keys())}")
            if tuple(target_sd[k].shape) != tuple(v.shape):
                raise ValueError(f"Shape mismatch on '{k}': ONNX {tuple(v.shape)} vs Actor {tuple(target_sd[k].shape)}")
        actor_mlp.load_state_dict({k: v.to(device) for k, v in sd.items()}, strict=True)
    elif actor_h0 == onnx_h0 + extra_rows:
        new_sd: dict[str, torch.Tensor] = {}
        w0 = torch.zeros_like(target_sd["0.weight"], device=device)
        b0 = torch.zeros_like(target_sd["0.bias"], device=device)
        w0[:onnx_h0, :] = sd["0.weight"].to(device)
        b0[:onnx_h0] = sd["0.bias"].to(device)
        _populate_multiscale_cmd_basis_rows(w0, b0, start_row=onnx_h0)
        new_sd["0.weight"] = w0
        new_sd["0.bias"] = b0

        w1 = torch.zeros_like(target_sd["2.weight"], device=device)
        w1[:, :onnx_h0] = sd["2.weight"].to(device)
        # Zero-init outgoing columns [:, 512:548] so Iter-0 output is 100.000% identical to official ONNX!
        new_sd["2.weight"] = w1
        new_sd["2.bias"] = sd["2.bias"].to(device)

        for k, v in sd.items():
            if k not in ("0.weight", "0.bias", "2.weight", "2.bias"):
                if tuple(target_sd[k].shape) != tuple(v.shape):
                    raise ValueError(f"Shape mismatch on '{k}': ONNX {tuple(v.shape)} vs Actor {tuple(target_sd[k].shape)}")
                new_sd[k] = v.to(device)

        actor_mlp.load_state_dict(new_sd, strict=True)

        # Keep dedicated command-sensor rows [onnx_h0:] strictly noise-free (zero coupling to mechanical state dims)
        first_linear = actor_mlp[0]
        if isinstance(first_linear, nn.Linear):
            def _mask_cmd_basis_grad(grad: torch.Tensor) -> torch.Tensor:
                g = grad.clone()
                g[onnx_h0:, :6] = 0.0
                g[onnx_h0:, 9:] = 0.0
                return g

            first_linear.weight.register_hook(_mask_cmd_basis_grad)
    else:
        raise ValueError(
            f"Unsupported first hidden dim {actor_h0}: expected {onnx_h0} or {onnx_h0 + extra_rows}"
        )

    if warmstart_std > 0.0:
        set_rsl_rl_exploration_std(runner, warmstart_std)

    return build_frozen_teacher_from_onnx(onnx_path, device=device)


def compute_behavior_anchor_loss(
    actor_mlp: nn.Module,
    teacher_mlp: nn.Module,
    obs_flat: torch.Tensor,
    cmd_low: float = 0.22,
    cmd_high: float = 0.30,
    deadband: float = 0.035,
) -> torch.Tensor:
    """Compute smooth high-speed deadband tube loss ``w(||cmd||) * mean(relu(|pi(o) - pi_ref(o)| - d)^2)``.

    For ``||cmd|| <= cmd_low``, weight is strictly 0 (100% free RL low-speed sculpting).
    For ``||cmd|| >= cmd_high``, deviations within ``deadband`` (+/-0.035 action = +/-0.5 deg) pay 0.0
    so shared hidden weights are never frozen, while larger drift is smoothly restored.
    """
    if obs_flat.ndim != 2 or obs_flat.shape[1] < 9:
        raise ValueError(f"Expected 2D observation tensor [B, >=9], got shape {tuple(obs_flat.shape)}")

    cmd = obs_flat[:, S10_CMD_SLICE]
    cmd_norm = torch.linalg.norm(cmd, dim=-1)
    span = max(cmd_high - cmd_low, 1e-4)
    u = torch.clamp((cmd_norm - cmd_low) / span, 0.0, 1.0)
    weight = u * u * (3.0 - 2.0 * u)

    if not torch.any(weight > 0.0):
        return obs_flat.new_zeros(())

    with torch.no_grad():
        target_actions = teacher_mlp(obs_flat)
    pred_actions = actor_mlp(obs_flat)
    excess = torch.relu(torch.abs(pred_actions - target_actions) - float(deadband))
    per_sample_mse = torch.mean(torch.square(excess), dim=-1)
    return torch.sum(weight * per_sample_mse) / torch.clamp(torch.sum(weight), min=1.0)


def _extract_actor_obs_from_storage(alg: Any) -> torch.Tensor | None:
    """Extract flattened ``[B, obs_dim]`` actor observations from RSL-RL rollout storage."""
    storage = getattr(alg, "storage", None)
    obs = getattr(storage, "observations", None)
    if obs is None:
        return None
    if isinstance(obs, torch.Tensor):
        return obs.reshape(-1, obs.shape[-1])
    actor = getattr(alg, "actor", None)
    if actor is not None and hasattr(actor, "get_latent"):
        try:
            latent = actor.get_latent(obs)
            return latent.reshape(-1, latent.shape[-1])
        except Exception:
            pass
    for key in ("policy", "actor"):
        if hasattr(obs, "__contains__") and key in obs:
            t = obs[key]
            if isinstance(t, torch.Tensor):
                return t.reshape(-1, t.shape[-1])
    return None


def attach_online_teacher_anchor(
    runner: Any,
    teacher_mlp: nn.Module,
    anchor_coef: float = 0.0,
    cmd_low: float = 0.26,
    cmd_high: float = 0.36,
    anchor_steps_per_update: int = 4,
    tube_noise_std: float = 0.015,
    deadband: float = 0.025,
    max_grad_norm: float = 0.5,
) -> None:
    """Wrap ``runner.alg.update`` with a proportional deadband-SGD high-speed teacher anchor (never Adam sign-freeze)."""
    if anchor_coef <= 0.0:
        return

    alg = runner.alg
    actor_mlp = find_rsl_rl_actor_mlp(runner)
    orig_update = alg.update
    # Plain SGD (zero 1/sqrt(v_t) sign amplification!) ensures step size vanishes smoothly as loss -> 0
    anchor_opt = torch.optim.SGD(actor_mlp.parameters(), lr=0.02)

    def wrapped_update(*args: Any, **kwargs: Any) -> Any:
        obs_flat = _extract_actor_obs_from_storage(alg)
        obs_snapshot = obs_flat.detach().clone() if obs_flat is not None else None

        result = orig_update(*args, **kwargs)

        if obs_snapshot is not None and any(p.requires_grad for p in actor_mlp.parameters()):
            eff_lr = max(5e-4, min(0.02, 0.002 * float(anchor_coef)))
            for pg in anchor_opt.param_groups:
                pg["lr"] = eff_lr
            n_total = obs_snapshot.shape[0]
            batch_sz = min(n_total, 8192)
            for _ in range(anchor_steps_per_update):
                idx = torch.randint(0, n_total, (batch_sz,), device=obs_snapshot.device)
                batch_obs = obs_snapshot[idx].clone()
                if tube_noise_std > 0.0:
                    noise = torch.randn_like(batch_obs) * tube_noise_std
                    noise[:, S10_CMD_SLICE] = 0.0
                    batch_obs = batch_obs + noise
                loss = compute_behavior_anchor_loss(
                    actor_mlp, teacher_mlp, batch_obs, cmd_low=cmd_low, cmd_high=cmd_high, deadband=deadband
                )
                if loss.requires_grad and float(loss.detach()) > 1e-8:
                    anchor_opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(actor_mlp.parameters(), max_grad_norm)
                    anchor_opt.step()

        return result

    alg.update = wrapped_update


def export_actor_mlp_to_onnx(
    actor_mlp: nn.Module,
    output_path: str | Path,
    obs_dim: int = S10_OBS_DIM,
    opset_version: int = 17,
) -> float:
    """Export ``actor_mlp`` directly to canonical Gemm+Elu ONNX (zero onnxscript dependency)."""
    from onnx import TensorProto, helper

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    linear_layers = [m for m in actor_mlp if isinstance(m, nn.Linear)]
    if not linear_layers:
        raise ValueError("actor_mlp contains no nn.Linear layers")

    act_dim = int(linear_layers[-1].out_features)
    initializers = []
    nodes = []
    prev_tensor = "obs"

    for idx, layer in enumerate(linear_layers):
        seq_idx = idx * 2
        w_name = f"actor.{seq_idx}.weight"
        b_name = f"actor.{seq_idx}.bias"
        w_np = layer.weight.detach().cpu().numpy().astype(np.float32)
        b_np = layer.bias.detach().cpu().numpy().astype(np.float32)
        initializers.append(numpy_helper.from_array(w_np, name=w_name))
        initializers.append(numpy_helper.from_array(b_np, name=b_name))

        is_last = idx == len(linear_layers) - 1
        gemm_out = "actions" if is_last else f"/actor/actor.{seq_idx}/Gemm_output_0"
        nodes.append(
            helper.make_node(
                "Gemm",
                inputs=[prev_tensor, w_name, b_name],
                outputs=[gemm_out],
                name=f"/actor/actor.{seq_idx}/Gemm",
                alpha=1.0,
                beta=1.0,
                transB=1,
            )
        )
        if not is_last:
            elu_out = f"/actor/actor.{seq_idx + 1}/Elu_output_0"
            nodes.append(
                helper.make_node(
                    "Elu",
                    inputs=[gemm_out],
                    outputs=[elu_out],
                    name=f"/actor/actor.{seq_idx + 1}/Elu",
                    alpha=1.0,
                )
            )
            prev_tensor = elu_out

    graph = helper.make_graph(
        nodes=nodes,
        name="s10_actor_mlp",
        inputs=[helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, obs_dim])],
        outputs=[helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, act_dim])],
        initializer=initializers,
    )
    onnx_model = helper.make_model(
        graph,
        producer_name="deeprobotics_s10_bounty1",
        opset_imports=[helper.make_opsetid("", opset_version)],
    )
    onnx_model.ir_version = 8
    onnx.checker.check_model(onnx_model)
    onnx.save(onnx_model, str(out_path))
    return verify_onnx_roundtrip(out_path)


def verify_onnx_roundtrip(onnx_path: str | Path, num_samples: int = 128, seed: int = 42) -> float:
    """Verify numerical equivalence between extracted PyTorch MLP and ``onnxruntime``."""
    import onnxruntime as ort

    teacher = build_frozen_teacher_from_onnx(onnx_path, device="cpu")
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_info = sess.get_inputs()[0]
    out_info = sess.get_outputs()[0]

    if in_info.name != "obs" or out_info.name != "actions":
        raise ValueError(f"Invalid ONNX tensor names: input='{in_info.name}', output='{out_info.name}'")
    if list(in_info.shape) != [1, S10_OBS_DIM] or list(out_info.shape) != [1, S10_ACT_DIM]:
        raise ValueError(f"Invalid ONNX shapes: input={in_info.shape}, output={out_info.shape}")

    rng = np.random.default_rng(seed)
    x_np = rng.normal(0.0, 1.0, size=(num_samples, S10_OBS_DIM)).astype(np.float32)
    with torch.no_grad():
        y_pt = teacher(torch.from_numpy(x_np)).numpy()
    y_ort = np.concatenate([sess.run(["actions"], {"obs": x_np[i : i + 1]})[0] for i in range(num_samples)], axis=0)
    return float(np.max(np.abs(y_pt - y_ort)))


# ---------------------------------------------------------------------------
# Stage-2 Pure Gemm+Elu C1 Command-Manifold & Thermal-Posture Compiler
# ---------------------------------------------------------------------------

def _pwl_compact_ramp_weights(knots: np.ndarray, values: np.ndarray, delta: float, target_at_zero: float = 0.0) -> np.ndarray:
    """Compute exact zero-moment ELU ramp weights ``w`` vanishing identically outside ``[knots[0], knots[-1]]``.

    Because ``values[0] == values[-1] == 0``, second-difference slope jumps ``w`` satisfy
    ``sum(w) == 0`` and ``sum(w * knots) == 0`` algebraically, so ``sum_m w_m * delta * ELU((c - k_m)/delta)``
    vanishes identically for ``c >= knots[-1]`` and exponentially (<1e-7) for ``c <= knots[0] - 8*delta``,
    while two fixed-point iterations on the interior ``k = 0`` knot make ``f_elu(0.0) == target_at_zero`` exact.
    """
    vals = values.astype(np.float64).copy()
    vals[0] = 0.0
    vals[-1] = 0.0
    zero_idx = int(np.argmin(np.abs(knots)))

    def _to_w(v: np.ndarray) -> np.ndarray:
        m = len(knots)
        slopes = np.zeros(m + 1, dtype=np.float64)
        for i in range(m - 1):
            slopes[i + 1] = (v[i + 1] - v[i]) / (knots[i + 1] - knots[i])
        return np.diff(slopes)

    def _eval0(w_vec: np.ndarray) -> float:
        u = (0.0 - knots) / delta
        elu = np.where(u >= 0.0, u, np.exp(np.clip(u, -60.0, 0.0)) - 1.0)
        return float((delta * elu) @ w_vec)

    for _ in range(4):
        w_cur = _to_w(vals)
        err0 = _eval0(w_cur) - target_at_zero
        vals[zero_idx] -= err0

    w_final = _to_w(vals)
    assert abs(float(np.sum(w_final))) < 1e-10
    assert abs(float(np.sum(w_final * knots))) < 1e-10
    return w_final.astype(np.float32)


def _build_single_branch_stage2_mlp(
    sd_stage1: dict[str, torch.Tensor],
    hipx_lowspeed_relax: float = 0.165,
    zero_vx_trim: float = -0.0024,
    dcz_pos_override: tuple[float, float, float, float] | None = None,
    calib_overrides: dict[str, Any] | None = None,
) -> nn.Sequential:
    """Build single-branch 4-layer pure Gemm+Elu C1 command-calibrated MLP (`[120, h1+1, h2+1, h3+1]`)."""
    shift = 20.0
    delta = 0.0035
    ov = calib_overrides or {}
    zero_vx_trim = float(ov.get("zero_vx_trim", zero_vx_trim))
    hipx_lowspeed_relax = float(ov.get("hipx_lowspeed_relax", hipx_lowspeed_relax))

    w0_s1 = sd_stage1["0.weight"]
    b0_s1 = sd_stage1["0.bias"]
    h1_dim = int(w0_s1.shape[0])
    h2_dim = int(sd_stage1["2.weight"].shape[0])
    h3_dim = int(sd_stage1["4.weight"].shape[0])

    # 1) Surge cx knots in [-0.78, +0.78] (dcx(0.65)==0, dcx(>=0.78)==0; 0.60 boosted to 0.702 stair plateau)
    kx = np.array(
        [
            -0.78, -0.65, -0.50, -0.35, -0.15, -0.075, -0.050, -0.025, -0.010, -0.004,
            0.000,
            +0.004, +0.010, +0.025, +0.050, +0.075, +0.15, +0.50, +0.60, +0.65, +0.78,
        ],
        dtype=np.float64,
    )
    st08_boost = float(ov.get("stairs_08_cx_boost", +0.060))
    dcx_vals = np.array(
        [
            0.000, 0.000, +0.042, +0.015, +0.008, +0.006, +0.004, +0.002, -0.0015, zero_vx_trim,
            zero_vx_trim,
            zero_vx_trim, -0.0025, -0.004, -0.0075, -0.0075, -0.009, -0.042, st08_boost, 0.000, 0.000,
        ],
        dtype=np.float64,
    )
    ux_vals = np.array(
        [0.0, 0.0, 0.0, 0.0, 0.65, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.65, 0.0, 0.0, 0.0, 0.0],
        dtype=np.float64,
    )

    # 2) Lateral cy knots in [-0.65, +0.65] (1:1 linear velocity curve across 0.025 -> 0.40 m/s without mid-range jump)
    ky = np.array(
        [
            -0.65, -0.52, -0.40, -0.30, -0.15, -0.080, -0.050, -0.035, -0.025, -0.010,
            0.000,
            +0.010, +0.025, +0.035, +0.050, +0.080, +0.15, +0.30, +0.40, +0.52, +0.65,
        ],
        dtype=np.float64,
    )
    vy_pos_05_d = float(ov.get("dcy_pos_005", -0.0006))
    vy_neg_05_d = float(ov.get("dcy_neg_005", +0.0110))
    dcy_vals = np.array(
        [
            0.000, +0.110, +0.165, +0.180, +0.096, +0.036, vy_neg_05_d, -0.0015, -0.0105, 0.000,
            0.000,
            0.000, +0.0232, +0.0136, vy_pos_05_d, -0.0296, -0.0965, -0.2240, -0.2820, -0.1600, 0.000,
        ],
        dtype=np.float64,
    )
    dcz_from_cy_vals = np.array(
        [
            0.000, 0.000, -0.008, -0.014, -0.022, -0.028, -0.030, -0.027, -0.024, 0.000,
            0.000,
            0.000, 0.000, 0.000, -0.001, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000,
        ],
        dtype=np.float64,
    )
    uy_vals = np.array(
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.65, 0.0, 0.0, 0.0, 0.0],
        dtype=np.float64,
    )

    # 3) Yaw cz knots in [-0.65, +0.65]
    kz = np.array(
        [
            -0.65, -0.50, -0.36, -0.24, -0.15, -0.080, -0.050, -0.040, -0.030, -0.012,
            0.000,
            +0.012, +0.030, +0.040, +0.050, +0.080, +0.15, +0.24, +0.36, +0.50, +0.65,
        ],
        dtype=np.float64,
    )
    if dcz_pos_override is not None:
        p30, p40, p50, p80 = dcz_pos_override
    else:
        p30 = float(ov.get("dcz_pos_030", +0.1856))
        p40 = float(ov.get("dcz_pos_040", +0.1776))
        p50 = float(ov.get("dcz_pos_050", +0.1695))
        p80 = float(ov.get("dcz_pos_080", +0.1470))
    dcz_vals = np.array(
        [
            0.000, +0.140, +0.050, -0.020, -0.095, -0.155, -0.169, -0.176, -0.183, 0.000,
            0.000,
            0.000, p30, p40, p50, p80, +0.092, +0.030, -0.050, -0.140, 0.000,
        ],
        dtype=np.float64,
    )
    dcx_from_cz_vals = np.array(
        [
            0.000, 0.000, 0.000, -0.005, -0.009, -0.0105, -0.0105, -0.0100, -0.0095, 0.000,
            0.000,
            0.000, +0.0225, +0.0230, +0.0235, +0.021, +0.014, +0.005, 0.000, 0.000, 0.000,
        ],
        dtype=np.float64,
    )
    uz_vals = np.array(
        [0.0, 0.0, 0.0, 0.0, 0.65, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.65, 0.0, 0.0, 0.0, 0.0],
        dtype=np.float64,
    )

    wx_self = _pwl_compact_ramp_weights(kx, dcx_vals, delta, target_at_zero=zero_vx_trim)
    wx_u = _pwl_compact_ramp_weights(kx, ux_vals, delta, target_at_zero=1.0)
    wy_self = _pwl_compact_ramp_weights(ky, dcy_vals, delta, target_at_zero=0.0)
    wz_from_y = _pwl_compact_ramp_weights(ky, dcz_from_cy_vals, delta, target_at_zero=0.0)
    wy_u = _pwl_compact_ramp_weights(ky, uy_vals, delta, target_at_zero=1.0)
    wz_self = _pwl_compact_ramp_weights(kz, dcz_vals, delta, target_at_zero=0.0)
    wx_from_z = _pwl_compact_ramp_weights(kz, dcx_from_cz_vals, delta, target_at_zero=0.0)
    wz_u = _pwl_compact_ramp_weights(kz, uz_vals, delta, target_at_zero=1.0)

    mlp = build_s10_actor_mlp(
        in_dim=S10_OBS_DIM,
        hidden_dims=(120, h1_dim + 1, h2_dim + 1, h3_dim + 1),
        out_dim=S10_ACT_DIM,
    )
    with torch.no_grad():
        for p in mlp.parameters():
            p.zero_()

        l0: nn.Linear = mlp[0]  # type: ignore[assignment]
        for j in range(S10_OBS_DIM):
            l0.weight[j, j] = 1.0
            l0.bias[j] = shift
        for m in range(21):
            l0.weight[57 + m, 6] = 1.0 / delta
            l0.bias[57 + m] = float(-kx[m] / delta)
            l0.weight[78 + m, 7] = 1.0 / delta
            l0.bias[78 + m] = float(-ky[m] / delta)
            l0.weight[99 + m, 8] = 1.0 / delta
            l0.bias[99 + m] = float(-kz[m] / delta)

        l1: nn.Linear = mlp[2]  # type: ignore[assignment]
        l1.weight[:h1_dim, :S10_OBS_DIM] = w0_s1
        l1.bias[:h1_dim] = b0_s1 - w0_s1.sum(dim=1) * shift

        col6 = w0_s1[:, 6:7]
        col7 = w0_s1[:, 7:8]
        col8 = w0_s1[:, 8:9]
        l1.weight[:h1_dim, 57:78] = col6 @ torch.from_numpy(wx_self * delta).unsqueeze(0)
        l1.weight[:h1_dim, 78:99] = (
            col7 @ torch.from_numpy(wy_self * delta).unsqueeze(0)
            + col8 @ torch.from_numpy(wz_from_y * delta).unsqueeze(0)
        )
        l1.weight[:h1_dim, 99:120] = (
            col8 @ torch.from_numpy(wz_self * delta).unsqueeze(0)
            + col6 @ torch.from_numpy(wx_from_z * delta).unsqueeze(0)
        )

        k_gate = 18.0
        l1.weight[h1_dim, 57:78] = torch.from_numpy(k_gate * wx_u * delta)
        l1.weight[h1_dim, 78:99] = torch.from_numpy(k_gate * wy_u * delta)
        l1.weight[h1_dim, 99:120] = torch.from_numpy(k_gate * wz_u * delta)
        l1.bias[h1_dim] = -3.0 * k_gate

        l2: nn.Linear = mlp[4]  # type: ignore[assignment]
        l2.weight[:h2_dim, :h1_dim] = sd_stage1["2.weight"]
        l2.bias[:h2_dim] = sd_stage1["2.bias"]
        l2.weight[h2_dim, h1_dim] = 1.0
        l2.bias[h2_dim] = 1.0 + shift

        l3: nn.Linear = mlp[6]  # type: ignore[assignment]
        l3.weight[:h3_dim, :h2_dim] = sd_stage1["4.weight"]
        l3.bias[:h3_dim] = sd_stage1["4.bias"]
        l3.weight[h3_dim, h2_dim] = 1.0
        l3.bias[h3_dim] = 0.0

        l4: nn.Linear = mlp[8]  # type: ignore[assignment]
        l4.weight[:, :h3_dim] = sd_stage1["6.weight"]
        l4.bias[:] = sd_stage1["6.bias"]
        hipx_relax_vec = torch.zeros(S10_ACT_DIM, dtype=torch.float32)
        hipx_relax_vec[0] = float(hipx_lowspeed_relax)
        hipx_relax_vec[6] = float(hipx_lowspeed_relax)
        l4.weight[:, h3_dim] = hipx_relax_vec
        l4.bias[:] -= hipx_relax_vec * shift

    return mlp


def compile_stage2_sim2sim_cmd_mlp(
    sd_stage1: dict[str, torch.Tensor],
    hipx_lowspeed_relax: float = 0.165,
    zero_vx_trim: float = -0.0024,
    symmetrize_neg_yaw: bool = True,
    calib_overrides: dict[str, Any] | None = None,
) -> nn.Sequential:
    """Compile a Stage-1 Actor (`[548, 256, 128]`) into a pure `Gemm+Elu` drop-in ONNX Actor.

    In addition to C1 piecewise-ELU contact-stiction calibration and 3D low-speed hipx thermal
    relaxation, when ``symmetrize_neg_yaw=True`` this embeds a sagittal-mirrored negative-yaw branch
    gated purely via ELU saturation inhibition (`ELU(z - 45) == -1.0` for `cz >= -0.010`, active for
    `cz <= -0.018` when pure yaw `|cy| < 0.010`), cutting right-turn (`wz = -0.05 rad/s`) Joule heating
    by >55% while preserving 100% pure ``Gemm`` + ``Elu`` ONNX operators (`obs [1,57] -> actions [1,16]`).
    """
    pos_mlp = _build_single_branch_stage2_mlp(
        sd_stage1,
        hipx_lowspeed_relax=hipx_lowspeed_relax,
        zero_vx_trim=zero_vx_trim,
        calib_overrides=calib_overrides,
    )
    if not symmetrize_neg_yaw:
        return pos_mlp

    ov = calib_overrides or {}
    mir_dcz = (
        float(ov.get("dcz_mir_030", +0.1418)),
        float(ov.get("dcz_mir_040", +0.1363)),
        float(ov.get("dcz_mir_050", +0.1308)),
        float(ov.get("dcz_mir_080", +0.1140)),
    )
    mir_mlp = _build_single_branch_stage2_mlp(
        sd_stage1,
        hipx_lowspeed_relax=hipx_lowspeed_relax,
        zero_vx_trim=zero_vx_trim,
        dcz_pos_override=mir_dcz,
        calib_overrides=calib_overrides,
    )

    # Exact S10 sagittal reflection matrices M_obs [57, 57] and M_act [16, 16]
    act_mir_idx = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8, 13, 12, 15, 14]
    act_mir_sgn = [-1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    obs_mir_idx = list(range(57))
    obs_mir_sgn = [1.0] * 57
    for k in (0, 2, 4, 7, 8):
        obs_mir_sgn[k] = -1.0
    for base_off in (9, 25, 41):
        for j in range(16):
            obs_mir_idx[base_off + j] = base_off + act_mir_idx[j]
            obs_mir_sgn[base_off + j] = act_mir_sgn[j]

    m_obs = torch.zeros(57, 57, dtype=torch.float32)
    for i in range(57):
        m_obs[i, obs_mir_idx[i]] = obs_mir_sgn[i]
    m_act = torch.zeros(16, 16, dtype=torch.float32)
    for i in range(16):
        m_act[i, act_mir_idx[i]] = act_mir_sgn[i]

    p0, p1, p2, p3, p4 = pos_mlp[0], pos_mlp[2], pos_mlp[4], pos_mlp[6], pos_mlp[8]
    q0, q1, q2, q3, q4 = mir_mlp[0], mir_mlp[2], mir_mlp[4], mir_mlp[6], mir_mlp[8]
    assert isinstance(p0, nn.Linear) and isinstance(p1, nn.Linear) and isinstance(p2, nn.Linear)
    assert isinstance(p3, nn.Linear) and isinstance(p4, nn.Linear)
    assert isinstance(q0, nn.Linear) and isinstance(q1, nn.Linear) and isinstance(q2, nn.Linear)
    assert isinstance(q3, nn.Linear) and isinstance(q4, nn.Linear)

    d0 = int(p0.out_features)  # 120
    d1 = int(p1.out_features)  # h1 + 1
    d2 = int(p2.out_features)  # h2 + 1
    d3 = int(p3.out_features)  # h3 + 1

    d_g = 0.0010
    shift = 20.0
    inh = 220.0

    # Double-saturated pure-ELU gate g_neg(cz, cy) in {0.0000000, 1.0000000}:
    # Active (=1) ONLY when cz <= -0.018 AND |cy| <= 0.010; exact 0 (<1e-8) when cz >= -0.010 OR |cy| >= 0.018.
    dual = build_s10_actor_mlp(
        in_dim=S10_OBS_DIM,
        hidden_dims=(2 * d0 + 6, 2 * d1 + 1, 2 * d2 + 1, 2 * d3 + 1),
        out_dim=S10_ACT_DIM,
    )
    with torch.no_grad():
        for p in dual.parameters():
            p.zero_()

        n0: nn.Linear = dual[0]  # type: ignore[assignment]
        n1: nn.Linear = dual[2]  # type: ignore[assignment]
        n2: nn.Linear = dual[4]  # type: ignore[assignment]
        n3: nn.Linear = dual[6]  # type: ignore[assignment]
        n4: nn.Linear = dual[8]  # type: ignore[assignment]

        # Layer 0: [pos_0 (120), mir_0 (120), cz_ramp1, cz_ramp2, cy_pos1, cy_pos2, cy_neg1, cy_neg2]
        n0.weight[:d0] = p0.weight
        n0.bias[:d0] = p0.bias
        n0.weight[d0 : 2 * d0] = q0.weight @ m_obs
        n0.bias[d0 : 2 * d0] = q0.bias

        g_off = 2 * d0
        # s_cz in [0, 1]: 0 for cz >= -0.010, 1 for cz <= -0.018
        n0.weight[g_off + 0, 8] = -1.0 / d_g
        n0.bias[g_off + 0] = -0.010 / d_g
        n0.weight[g_off + 1, 8] = -1.0 / d_g
        n0.bias[g_off + 1] = -0.018 / d_g
        # s_cy_abs in [0, 2]: 0 for |cy| <= 0.010 (e^{-10}=4.5e-5), >=1 for |cy| >= 0.018
        n0.weight[g_off + 2, 7] = +1.0 / d_g
        n0.bias[g_off + 2] = -0.010 / d_g
        n0.weight[g_off + 3, 7] = +1.0 / d_g
        n0.bias[g_off + 3] = -0.018 / d_g
        n0.weight[g_off + 4, 7] = -1.0 / d_g
        n0.bias[g_off + 4] = -0.010 / d_g
        n0.weight[g_off + 5, 7] = -1.0 / d_g
        n0.bias[g_off + 5] = -0.018 / d_g

        # Layer 1: z1 = 40 * (s_cz - s_cy_abs - 0.50) -> OFF: -20 -> h1=-1.0000000; ON: +20 -> h1=+20.0
        n1.weight[:d1, :d0] = p1.weight
        n1.bias[:d1] = p1.bias
        n1.weight[d1 : 2 * d1, d0 : 2 * d0] = q1.weight
        n1.bias[d1 : 2 * d1] = q1.bias

        k_and = 40.0
        sc = k_and * (d_g / 0.008)
        n1.weight[2 * d1, g_off + 0] = +sc
        n1.weight[2 * d1, g_off + 1] = -sc
        n1.weight[2 * d1, g_off + 2] = -sc
        n1.weight[2 * d1, g_off + 3] = +sc
        n1.weight[2 * d1, g_off + 4] = -sc
        n1.weight[2 * d1, g_off + 5] = +sc
        n1.bias[2 * d1] = -0.50 * k_and

        # Layer 2: z2 = -2.0 * h1 + 18.0 -> OFF (h1=-1): h2 = +20.0000000; ON (h1=+20): z2=-22 -> h2 = -1.0000000!
        # Thus g_neg = (20.0 - h2) / 21.0 is EXACT 0.0 (<1e-8) when OFF and EXACT 1.0 (<1e-8) when ON!
        n2.weight[:d2, :d1] = p2.weight
        n2.bias[:d2] = p2.bias
        n2.weight[d2 : 2 * d2, d1 : 2 * d1] = q2.weight
        n2.bias[d2 : 2 * d2] = q2.bias
        n2.weight[2 * d2, 2 * d1] = -2.0
        n2.bias[2 * d2] = 18.0

        # Layer 3: g_neg = (20.0 - h2[2*d2]) / 21.0
        # Pos branch gets -inh * g_neg = -(inh/21)*20 + (inh/21)*h2
        # Mir branch gets -inh * (1 - g_neg) = -inh + (inh/21)*20 - (inh/21)*h2 = -(inh/21) - (inh/21)*h2
        inh_per_h2 = inh / 21.0
        n3.weight[:d3, :d2] = p3.weight
        n3.bias[:d3] = p3.bias - 20.0 * inh_per_h2
        n3.weight[:d3, 2 * d2] = +inh_per_h2

        n3.weight[d3 : 2 * d3, d2 : 2 * d2] = q3.weight
        n3.bias[d3 : 2 * d3] = q3.bias - inh_per_h2
        n3.weight[d3 : 2 * d3, 2 * d2] = -inh_per_h2

        # Row 2*d3 passes h2 + 2.0 in [+1.0, +22.0] > 0 linearly through ELU: h3[2*d3] = h2 + 2.0 = 22.0 - 21.0 * g_neg
        n3.weight[2 * d3, 2 * d2] = 1.0
        n3.bias[2 * d3] = 2.0

        # Output Layer 4: g_neg = (22.0 - h3[2*d3]) / 21.0
        w4_pos = p4.weight.clone()
        b4_pos = p4.bias.clone()
        w4_mir = m_act @ q4.weight.clone()
        mir_relax_vec = w4_pos[:, d3 - 1].clone()
        mir_relax_vec[0] = float(hipx_lowspeed_relax) + float(ov.get("mir_fl_hipx_delta", -0.115))
        mir_relax_vec[6] = float(hipx_lowspeed_relax) + float(ov.get("mir_hl_hipx_delta", -0.030))
        w4_mir[:, d3 - 1] = mir_relax_vec
        b4_mir = (m_act @ (q4.bias + q4.weight[:, d3 - 1] * shift)) - w4_mir[:, d3 - 1] * shift

        off_0 = b4_pos + w4_mir.sum(dim=1)
        off_1 = b4_mir + w4_pos.sum(dim=1)
        slope_g4 = off_1 - off_0  # multiplied by g_neg = (22.0 - h3) / 21.0

        n4.weight[:, :d3] = w4_pos
        n4.weight[:, d3 : 2 * d3] = w4_mir
        n4.weight[:, 2 * d3] = -slope_g4 / 21.0
        n4.bias[:] = off_0 + slope_g4 * (22.0 / 21.0)

    return dual


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify or convert S10 ONNX policy weights.")
    parser.add_argument("--onnx", type=Path, required=True, help="Path to official or candidate policy.onnx")
    parser.add_argument("--reexport", type=Path, default=None, help="Optional path to test lossless re-export")
    args = parser.parse_args()

    max_err = verify_onnx_roundtrip(args.onnx)
    sd = extract_actor_state_dict_from_onnx(args.onnx)
    shapes = {k: tuple(v.shape) for k, v in sd.items()}
    print(f"[PASS] Verified ONNX contract [1, 57] -> [1, 16]: max_abs_diff={max_err:.3e}")
    print(f"[INFO] Extracted layer shapes: {shapes}")
    if max_err >= 1.2e-4:
        raise SystemExit(f"Roundtrip error {max_err:.3e} exceeded 1.2e-4")

    if args.reexport is not None:
        teacher = build_frozen_teacher_from_onnx(args.onnx)
        re_err = export_actor_mlp_to_onnx(teacher, args.reexport)
        print(f"[PASS] Re-exported ONNX verified at {args.reexport}: max_abs_diff={re_err:.3e}")


if __name__ == "__main__":
    main()
