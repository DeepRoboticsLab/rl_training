# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""Utilities for warm-starting an RSL-RL MLP actor from an exported ONNX policy."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import numpy_helper
import torch
import torch.nn as nn


def extract_onnx_gemm_layers(onnx_path: str | Path) -> list[tuple[np.ndarray, np.ndarray]]:
    """Extract ordered (weight, bias) pairs from an MLP ONNX graph (Gemm or MatMul+Add).

    Returns weights in PyTorch `nn.Linear` shape `(out_features, in_features)`.
    """
    model = onnx.load(str(onnx_path))
    initializers = {init.name: numpy_helper.to_array(init).astype(np.float32) for init in model.graph.initializer}

    layers: list[tuple[np.ndarray, np.ndarray]] = []
    nodes = list(model.graph.node)
    idx = 0
    while idx < len(nodes):
        node = nodes[idx]
        if node.op_type == "Gemm":
            w_name = node.input[1]
            b_name = node.input[2] if len(node.input) > 2 else None
            w = initializers[w_name].copy()
            trans_b = 1
            for attr in node.attribute:
                if attr.name == "transB":
                    trans_b = int(attr.i)
            if trans_b == 0:
                w = w.T
            b = initializers[b_name].copy() if b_name is not None else np.zeros(w.shape[0], dtype=np.float32)
            layers.append((w, b))
            idx += 1
        elif node.op_type == "MatMul" and idx + 1 < len(nodes) and nodes[idx + 1].op_type == "Add":
            w_name = node.input[1]
            add_node = nodes[idx + 1]
            b_name = [inp for inp in add_node.input if inp in initializers][0]
            w = initializers[w_name].copy().T
            b = initializers[b_name].copy()
            layers.append((w, b))
            idx += 2
        else:
            idx += 1

    if not layers:
        raise ValueError(f"No linear layers found in ONNX graph: {onnx_path}")
    return layers


def resolve_actor_module(runner: Any) -> tuple[nn.Module, list[nn.Linear], Any | None]:
    """Locate the actor module, its ordered nn.Linear layers, and optional distribution object."""
    alg = getattr(runner, "alg", runner)
    actor_root: nn.Module | None = None
    dist_obj: Any | None = None

    if hasattr(alg, "actor") and isinstance(alg.actor, nn.Module):
        # rsl-rl-lib >= 5.0 (PPO stores alg.actor: MLPModel)
        actor_root = alg.actor
        dist_obj = getattr(actor_root, "distribution", None)
    elif hasattr(alg, "policy") and hasattr(alg.policy, "actor"):
        # rsl-rl-lib 2.3-4.x (ActorCritic)
        actor_root = alg.policy.actor
        dist_obj = alg.policy
    elif hasattr(alg, "actor_critic") and hasattr(alg.actor_critic, "actor"):
        actor_root = alg.actor_critic.actor
        dist_obj = alg.actor_critic

    if actor_root is None:
        raise RuntimeError("Unable to locate actor module on runner/algorithm.")

    mlp_container = getattr(actor_root, "mlp", actor_root)
    linears = [m for m in mlp_container.modules() if isinstance(m, nn.Linear)]
    if not linears:
        raise RuntimeError(f"No nn.Linear layers found inside actor module {type(actor_root)}.")
    return actor_root, linears, dist_obj


def set_actor_exploration_std(actor_root: nn.Module, dist_obj: Any | None, init_std: float) -> None:
    """Reset exploration std conservatively for fine-tuning."""
    target = dist_obj if dist_obj is not None else actor_root
    with torch.no_grad():
        if hasattr(target, "log_std") and isinstance(target.log_std, torch.Tensor):
            target.log_std.fill_(float(np.log(init_std)))
        elif hasattr(target, "std") and isinstance(target.std, torch.Tensor):
            target.std.fill_(float(init_std))


def load_onnx_actor_weights(
    runner: Any,
    onnx_path: str | Path,
    init_std: float = 0.25,
    verify_ort: bool = True,
    atol: float = 1e-5,
) -> float:
    """Copy ONNX MLP weights into an RSL-RL actor and verify numerical parity.

    Returns the maximum absolute output discrepancy vs onnxruntime (0.0 if skipped).
    """
    onnx_layers = extract_onnx_gemm_layers(onnx_path)
    actor_root, linears, dist_obj = resolve_actor_module(runner)

    if len(onnx_layers) != len(linears):
        raise ValueError(
            f"Layer count mismatch: ONNX has {len(onnx_layers)} linear layers, actor has {len(linears)}."
        )

    device = next(linears[0].parameters()).device
    dtype = next(linears[0].parameters()).dtype

    with torch.no_grad():
        for idx, ((w_np, b_np), linear) in enumerate(zip(onnx_layers, linears)):
            if tuple(linear.weight.shape) != tuple(w_np.shape):
                raise ValueError(
                    f"Layer {idx} weight shape mismatch: actor {tuple(linear.weight.shape)} vs ONNX {tuple(w_np.shape)}"
                )
            if tuple(linear.bias.shape) != tuple(b_np.shape):
                raise ValueError(
                    f"Layer {idx} bias shape mismatch: actor {tuple(linear.bias.shape)} vs ONNX {tuple(b_np.shape)}"
                )
            linear.weight.copy_(torch.from_numpy(w_np).to(device=device, dtype=dtype))
            linear.bias.copy_(torch.from_numpy(b_np).to(device=device, dtype=dtype))

    set_actor_exploration_std(actor_root, dist_obj, init_std=init_std)

    max_err = 0.0
    if verify_ort:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        in_dim = int(linears[0].in_features)
        rng = np.random.default_rng(0)
        x_np = rng.normal(0.0, 0.5, size=(8, in_dim)).astype(np.float32)

        ort_outs = np.concatenate([sess.run(None, {in_name: x_np[i : i + 1]})[0] for i in range(len(x_np))], axis=0)

        mlp_container = getattr(actor_root, "mlp", actor_root)
        was_training = mlp_container.training
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        mlp_container.eval()
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            with torch.no_grad():
                x_t = torch.from_numpy(x_np).to(device=device, dtype=dtype)
                pt_out = mlp_container(x_t).detach().cpu().numpy()
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
            if was_training:
                mlp_container.train()

        max_err = float(np.max(np.abs(pt_out - ort_outs)))
        if max_err > atol:
            raise AssertionError(f"ONNX warm-start parity check failed: max_abs_err={max_err:.3e} > {atol:.3e}")
    return max_err


def set_actor_trainable(runner: Any, trainable: bool) -> None:
    """Freeze or unfreeze actor parameters (including distribution std) for critic warmup."""
    actor_root, _, dist_obj = resolve_actor_module(runner)
    for param in actor_root.parameters():
        param.requires_grad_(trainable)
    if dist_obj is not None and isinstance(dist_obj, nn.Module) and dist_obj is not actor_root:
        for param in dist_obj.parameters():
            param.requires_grad_(trainable)


def _smoothstep(x: torch.Tensor) -> torch.Tensor:
    t = torch.clamp(x, min=0.0, max=1.0)
    return t * t * (3.0 - 2.0 * t)


def remap_s10_lowspeed_commands(cmd: torch.Tensor) -> torch.Tensor:
    """Smoothly remap low-speed commands above Official's deadzone with strict odd symmetry."""
    vx = cmd[:, 0]
    vy = cmd[:, 1]
    wz = cmd[:, 2]

    abs_vx = torch.abs(vx)
    abs_vy = torch.abs(vy)
    abs_wz = torch.abs(wz)

    on_x = _smoothstep((abs_vx - 0.012) / 0.018)
    off_x = 1.0 - _smoothstep((abs_vx - 0.25) / 0.20)
    vx_ref = torch.sign(vx) * (abs_vx + 0.036 * on_x * off_x)

    pure_xy_factor = 1.0 - _smoothstep((abs_vx - 0.10) / 0.15)

    on_y = _smoothstep((abs_vy - 0.012) / 0.018)
    off_y = 1.0 - _smoothstep((abs_vy - 0.35) / 0.25)
    w_y = on_y * off_y * pure_xy_factor
    vy_ref = torch.sign(vy) * ((1.0 - w_y) * abs_vy + w_y * (0.355 + 0.25 * abs_vy))

    on_z = _smoothstep((abs_wz - 0.012) / 0.018)
    off_z = 1.0 - _smoothstep((abs_wz - 0.55) / 0.30)
    w_z = on_z * off_z * pure_xy_factor
    wz_ref = torch.sign(wz) * ((1.0 - w_z) * abs_wz + w_z * (0.445 + 0.35 * abs_wz))

    out = cmd.clone()
    out[:, 0] = vx_ref
    out[:, 1] = vy_ref
    out[:, 2] = wz_ref
    return out


def calibrated_remap_s10_commands(cmd: torch.Tensor) -> torch.Tensor:
    """CoM-compensated smooth low-speed command remapping above Official's deadzone."""
    vx = cmd[:, 0]
    vy = cmd[:, 1]
    wz = cmd[:, 2]

    abs_vx = torch.abs(vx)
    abs_vy = torch.abs(vy)
    abs_wz = torch.abs(wz)

    on_x = _smoothstep((abs_vx - 0.012) / 0.018)
    off_x = 1.0 - _smoothstep((abs_vx - 0.25) / 0.20)
    vx_ref = torch.sign(vx) * (abs_vx + 0.036 * on_x * off_x)

    pure_xy = 1.0 - _smoothstep((abs_vx - 0.10) / 0.15)

    on_y = _smoothstep((abs_vy - 0.012) / 0.018)
    off_y = 1.0 - _smoothstep((abs_vy - 0.35) / 0.25)
    w_y = on_y * off_y * pure_xy
    y_floor = torch.where(vy >= 0, torch.full_like(vy, 0.355), torch.full_like(vy, 0.342))
    vy_ref = torch.sign(vy) * ((1.0 - w_y) * abs_vy + w_y * (y_floor + 0.25 * abs_vy))

    on_z = _smoothstep((abs_wz - 0.012) / 0.018)
    off_z = 1.0 - _smoothstep((abs_wz - 0.55) / 0.30)
    w_z = on_z * off_z * pure_xy
    z_floor = torch.where(wz >= 0, torch.full_like(wz, 0.495), torch.full_like(wz, 0.418))
    wz_ref = torch.sign(wz) * ((1.0 - w_z) * abs_wz + w_z * (z_floor + 0.18 * abs_wz))

    out = cmd.clone()
    out[:, 0] = vx_ref
    out[:, 1] = vy_ref
    out[:, 2] = wz_ref
    return out
