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
