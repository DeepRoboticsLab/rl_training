#!/usr/bin/env python3
"""Export an RSL-RL S10 checkpoint (model_*.pt) to a 57->512->256->128->16 ELU ONNX policy.

Runs purely on CPU (`CUDA_VISIBLE_DEVICES=""`) inside `.venv_eval`.
Verifies PyTorch vs ONNXRuntime numerical parity (< 1e-5) and checks opset/contract.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn


class S10ActorMLP(nn.Module):
    """Exact 57 -> 512 (ELU) -> 256 (ELU) -> 128 (ELU) -> 16 feedforward policy."""

    def __init__(self) -> None:
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(57, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 16),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(obs)


def extract_actor_linear_state(ckpt: dict) -> dict[str, torch.Tensor]:
    """Map either RSL-RL 5.x `actor_state_dict` or legacy `model_state_dict` to `S10ActorMLP`."""
    if "actor_state_dict" in ckpt:
        src = ckpt["actor_state_dict"]
        prefix = "mlp."
    elif "model_state_dict" in ckpt:
        src = ckpt["model_state_dict"]
        prefix = "actor."
    else:
        raise KeyError(f"Checkpoint missing actor_state_dict/model_state_dict; keys={list(ckpt.keys())}")

    mapped: dict[str, torch.Tensor] = {}
    for layer_idx in (0, 2, 4, 6):
        w_key = f"{prefix}{layer_idx}.weight"
        b_key = f"{prefix}{layer_idx}.bias"
        if w_key not in src or b_key not in src:
            raise KeyError(f"Expected keys {w_key}/{b_key} not found in checkpoint; sample keys={list(src.keys())[:10]}")
        mapped[f"actor.{layer_idx}.weight"] = src[w_key].detach().cpu().float()
        mapped[f"actor.{layer_idx}.bias"] = src[b_key].detach().cpu().float()
    return mapped


def export_checkpoint_to_onnx(ckpt_path: Path, out_onnx: Path, opset: int = 17) -> float:
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state = extract_actor_linear_state(ckpt)

    model = S10ActorMLP().eval()
    model.load_state_dict(state, strict=True)

    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    dummy_obs = torch.zeros(1, 57, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy_obs,
        str(out_onnx),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["obs"],
        output_names=["actions"],
        dynamo=False,
    )

    onnx_model = onnx.load(str(out_onnx))
    onnx.checker.check_model(onnx_model)
    in_dims = [d.dim_value for d in onnx_model.graph.input[0].type.tensor_type.shape.dim]
    out_dims = [d.dim_value for d in onnx_model.graph.output[0].type.tensor_type.shape.dim]
    assert in_dims == [1, 57], f"Unexpected ONNX input shape: {in_dims}"
    assert out_dims == [1, 16], f"Unexpected ONNX output shape: {out_dims}"

    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(42)
    test_obs = rng.normal(0.0, 0.5, size=(16, 57)).astype(np.float32)
    with torch.no_grad():
        pt_out = model(torch.from_numpy(test_obs)).numpy()
    ort_out = np.concatenate([sess.run(["actions"], {"obs": test_obs[i : i + 1]})[0] for i in range(16)], axis=0)
    max_err = float(np.max(np.abs(pt_out - ort_out)))
    if max_err >= 1e-5:
        raise AssertionError(f"ONNX export parity check failed: max_err={max_err:.3e}")
    return max_err


def main() -> None:
    parser = argparse.ArgumentParser(description="Export RSL-RL S10 checkpoint to drop-in 57D ONNX.")
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to model_*.pt checkpoint")
    parser.add_argument("--out", type=Path, required=True, help="Output policy.onnx path")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    max_err = export_checkpoint_to_onnx(args.ckpt, args.out, opset=args.opset)
    print(f"Exported {args.out} ({args.out.stat().st_size} B), PyTorch vs ORT max_abs_err={max_err:.3e}")


if __name__ == "__main__":
    main()
