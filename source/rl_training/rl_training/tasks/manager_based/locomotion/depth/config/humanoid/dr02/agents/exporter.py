# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD-3-Clause

"""Export the complete DR02 Depth actor as one ONNX graph."""

from __future__ import annotations

import os

import torch
from rsl_rl.runners import OnPolicyRunner


def export_policy(runner: OnPolicyRunner, path: str, filename: str = "policy.onnx") -> str:
    """Export proprioceptive observations and depth history through the deterministic actor."""
    policy = runner.alg.get_policy()
    if not hasattr(policy, "as_onnx"):
        raise TypeError(f"{type(policy).__name__} does not support ONNX export.")

    model = policy.as_onnx().to("cpu").eval()
    dummy_inputs = model.get_dummy_inputs()
    input_names = list(model.input_names)
    print(f"[INFO] ONNX inputs: {input_names}")
    output_names = list(model.output_names)
    print(f"[INFO] ONNX outputs: {output_names}")
    dynamic_axes = {
        name: {0: "batch_size"} for name in (*input_names, *output_names)
    }

    os.makedirs(path, exist_ok=True)
    save_path = os.path.join(path, filename)
    with torch.inference_mode():
        torch.onnx.export(
            model,
            dummy_inputs,
            save_path,
            export_params=True,
            opset_version=18,
            do_constant_folding=True,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
        )

    input_shapes = ", ".join(
        f"{name}={list(value.shape)}" for name, value in zip(input_names, dummy_inputs, strict=True)
    )
    print(f"[INFO] Depth ONNX policy saved to: {save_path}")
    print(f"[INFO] ONNX inputs (batch dimension is dynamic): {input_shapes}")
    return save_path
