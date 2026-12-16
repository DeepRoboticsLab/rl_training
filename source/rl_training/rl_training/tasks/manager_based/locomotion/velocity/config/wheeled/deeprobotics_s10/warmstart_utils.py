# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD-3-Clause

"""Warm-start official S10 policy.onnx into RSL-RL 5.0.1 Actor with Critic Warmup & Behavior Anchor."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper
import torch
import torch.nn as nn


def extract_s10_onnx_weights(onnx_path: str | Path) -> dict[str, torch.Tensor]:
    """Extract 57->512->256->128->16 Linear weights from official sdk_deploy policy.onnx."""
    model = onnx.load(str(onnx_path))
    raw = {init.name: numpy_helper.to_array(init).astype(np.float32, copy=True) for init in model.graph.initializer}
    expected = ((0, (512, 57)), (2, (256, 512)), (4, (128, 256)), (6, (16, 128)))
    state: dict[str, torch.Tensor] = {}
    for idx, shape in expected:
        wk = f"actor.{idx}.weight" if f"actor.{idx}.weight" in raw else f"mlp.{idx}.weight"
        bk = f"actor.{idx}.bias" if f"actor.{idx}.bias" in raw else f"mlp.{idx}.bias"
        w = raw[wk]
        if w.shape == (shape[1], shape[0]):
            w = w.T.copy()
        assert w.shape == shape, f"Expected {shape} for {wk}, got {w.shape}"
        state[f"mlp.{idx}.weight"] = torch.from_numpy(w)
        state[f"mlp.{idx}.bias"] = torch.from_numpy(raw[bk])
    return state


def warmstart_runner_from_onnx(
    runner, onnx_path: str | Path, init_onnx_path: str | Path | None = None
) -> nn.Module:
    """Copy init_onnx_path (default official policy.onnx) into actor and return frozen official teacher."""
    state = extract_s10_onnx_weights(onnx_path)
    init_state = extract_s10_onnx_weights(init_onnx_path) if init_onnx_path else state
    actor = runner.alg.actor
    device = next(actor.parameters()).device
    with torch.no_grad():
        for idx in (0, 2, 4, 6):
            actor.mlp[idx].weight.copy_(init_state[f"mlp.{idx}.weight"].to(device))
            actor.mlp[idx].bias.copy_(init_state[f"mlp.{idx}.bias"].to(device))

    teacher = nn.Sequential(
        nn.Linear(57, 512),
        nn.ELU(),
        nn.Linear(512, 256),
        nn.ELU(),
        nn.Linear(256, 128),
        nn.ELU(),
        nn.Linear(128, 16),
    ).to(device)
    with torch.no_grad():
        for idx in (0, 2, 4, 6):
            teacher[idx].weight.copy_(state[f"mlp.{idx}.weight"].to(device))
            teacher[idx].bias.copy_(state[f"mlp.{idx}.bias"].to(device))
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def remap_s10_lowspeed_command(cmds: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth command-deadzone & anti-yaw compensation for S10 multi-teacher on-policy DAgger (v12).

    Maps raw SI commands ``(N, 3)`` into:
      - ``base_cmds``: smooth deadzone/yaw-trim compensated commands for official ``policy.onnx``
        (strictly identity at high speeds / obstacles so nominal & obstacle skills remain unmodified),
      - ``neg_y_cmds``: commands for the bidirectional ``-Y`` RL specialist teacher,
      - ``w_neg_y``: smooth blend weight in ``[0, 1]`` selecting the ``-Y`` low-speed specialist.
    """
    vx, vy, wz = cmds[:, 0], cmds[:, 1], cmds[:, 2]
    bvx, bvy, bwz = vx.copy(), vy.copy(), wz.copy()

    low_y = 1.0 - _smoothstep(0.012, 0.035, np.abs(vy))
    low_z = 1.0 - _smoothstep(0.012, 0.035, np.abs(wz))

    in_yp = (
        _smoothstep(0.010, 0.025, vy)
        * (1.0 - _smoothstep(0.28, 0.34, vy))
        * (1.0 - _smoothstep(0.08, 0.18, np.abs(vx)))
        * (1.0 - _smoothstep(0.08, 0.18, np.abs(wz)))
    )
    yp_vy = np.interp(
        vy,
        [0.0, 0.025, 0.050, 0.080, 0.100, 0.200, 0.320],
        [0.278, 0.279, 0.2805, 0.2855, 0.290, 0.306, 0.320],
    )
    yp_wz = np.interp(
        vy,
        [0.0, 0.025, 0.050, 0.080, 0.100, 0.200, 0.320],
        [-0.016, -0.016, -0.0155, -0.012, -0.009, -0.002, 0.0],
    )

    in_zp = (
        _smoothstep(0.010, 0.025, wz)
        * (1.0 - _smoothstep(0.42, 0.52, wz))
        * low_y
        * (1.0 - _smoothstep(0.08, 0.18, np.abs(vx)))
    )
    zp_vx = np.interp(
        wz,
        [0.0, 0.030, 0.050, 0.080, 0.100, 0.200, 0.500],
        [-0.042, -0.045, -0.050, -0.050, -0.045, -0.025, 0.0],
    )
    zp_wz = np.interp(
        wz,
        [0.0, 0.030, 0.050, 0.080, 0.100, 0.200, 0.500],
        [0.420, 0.440, 0.462, 0.478, 0.490, 0.520, 0.500],
    )

    in_zn = (
        _smoothstep(-0.010, -0.025, wz)
        * (1.0 - _smoothstep(-0.28, -0.36, wz))
        * low_y
        * (1.0 - _smoothstep(0.08, 0.18, np.abs(vx)))
    )
    zn_vx = np.interp(-wz, [0.0, 0.030, 0.050, 0.100, 0.200, 0.350], [0.016, 0.018, 0.020, 0.015, 0.005, 0.0])
    zn_wz = -np.interp(-wz, [0.0, 0.030, 0.050, 0.100, 0.200, 0.350], [0.200, 0.206, 0.212, 0.228, 0.265, 0.350])

    in_xz = low_y * low_z * (1.0 - _smoothstep(0.25, 0.32, np.abs(vx)))
    xz_vx = np.interp(
        vx,
        [-0.300, -0.200, -0.100, -0.050, -0.030, 0.000, 0.030, 0.050, 0.080, 0.100, 0.200, 0.300],
        [-0.300, -0.208, -0.115, -0.068, -0.044, 0.0156, 0.052, 0.078, 0.108, 0.128, 0.212, 0.300],
    )
    xz_wz = np.interp(
        vx,
        [-0.300, -0.200, -0.050, 0.000, 0.050, 0.100, 0.200, 0.300],
        [0.000, 0.030, 0.115, 0.122, 0.130, 0.090, 0.030, 0.000],
    )

    bvx = bvx + in_xz * (xz_vx - bvx) + in_zp * (zp_vx - bvx) + in_zn * (zn_vx - bvx)
    bvy = bvy + in_yp * (yp_vy - bvy)
    bwz = bwz + in_xz * (xz_wz - bwz) + in_yp * (yp_wz - bwz) + in_zp * (zp_wz - bwz) + in_zn * (zn_wz - bwz)

    w_neg_y = (
        _smoothstep(-0.010, -0.025, vy)
        * (1.0 - _smoothstep(-0.22, -0.32, vy))
        * (1.0 - _smoothstep(0.08, 0.18, np.abs(vx)))
        * (1.0 - _smoothstep(0.08, 0.18, np.abs(wz)))
    )
    neg_y_cmds = cmds.copy()
    neg_y_cmds[:, 1] = -np.interp(
        -vy,
        [0.0, 0.030, 0.050, 0.080, 0.100, 0.200, 0.320],
        [0.042, 0.043, 0.044, 0.062, 0.078, 0.200, 0.320],
    )

    return (
        np.stack([bvx, bvy, bwz], axis=1).astype(np.float32),
        neg_y_cmds.astype(np.float32),
        w_neg_y[:, None].astype(np.float32),
    )


def export_single_file_onnx(actor_mlp: nn.Module, out_path: str | Path, opset_version: int = 17) -> Path:
    """Export 57->512->256->128->16 MLP as a single self-contained ONNX file (no external .data sidecar)."""
    out_p = Path(out_path)
    raw_p = out_p.with_suffix(".raw.onnx")
    actor_cpu = actor_mlp.cpu().eval()
    dummy = torch.zeros((1, 57), dtype=torch.float32)
    torch.onnx.export(
        actor_cpu,
        dummy,
        str(raw_p),
        input_names=["obs"],
        output_names=["actions"],
        opset_version=opset_version,
        do_constant_folding=True,
    )
    model = onnx.load(str(raw_p), load_external_data=True)
    onnx.save_model(model, str(out_p), save_as_external_data=False)
    raw_p.unlink(missing_ok=True)
    Path(str(raw_p) + ".data").unlink(missing_ok=True)
    Path(str(out_p) + ".data").unlink(missing_ok=True)
    return out_p
