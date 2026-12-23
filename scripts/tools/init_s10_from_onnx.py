#!/usr/bin/env python3
"""Load S10 actor MLP weights losslessly from an exported ONNX policy.

Designed to warm-start RSL-RL actor networks (57 -> 512 -> 256 -> 128 -> 16, ELU)
from the official DeepRobotics S10 ``policy.onnx`` without altering the 57-dim
observation / 16-dim action deployment contract.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import numpy_helper
import torch
import torch.nn as nn


def extract_actor_state_dict_from_onnx(onnx_path: str | Path) -> dict[str, torch.Tensor]:
    """Extract linear layer weights and biases from a Sequential MLP ONNX file."""
    model = onnx.load(str(onnx_path))
    initializers = {t.name: numpy_helper.to_array(t).copy() for t in model.graph.initializer}

    linear_layers: list[tuple[np.ndarray, np.ndarray]] = []
    for node in model.graph.node:
        if node.op_type == "Gemm":
            w_name = node.input[1]
            b_name = node.input[2] if len(node.input) > 2 else None
            w = initializers[w_name]
            # Check transB attribute (default 0 in ONNX Gemm; PyTorch export uses transB=1)
            trans_b = 0
            for attr in node.attribute:
                if attr.name == "transB":
                    trans_b = int(attr.i)
            if trans_b == 0:
                w = w.T
            b = initializers[b_name] if b_name is not None else np.zeros(w.shape[0], dtype=w.dtype)
            linear_layers.append((w, b))

    if not linear_layers:
        raise ValueError(f"No Gemm layers found in ONNX graph: {onnx_path}")

    state_dict: dict[str, torch.Tensor] = {}
    for layer_idx, (w, b) in enumerate(linear_layers):
        # Sequential MLP with activation between layers places Linear at indices 0, 2, 4, ...
        seq_idx = layer_idx * 2
        state_dict[f"{seq_idx}.weight"] = torch.from_numpy(w.astype(np.float32))
        state_dict[f"{seq_idx}.bias"] = torch.from_numpy(b.astype(np.float32))
    return state_dict


def _find_actor_mlp(runner: Any) -> nn.Module:
    """Locate the actor MLP module across RSL-RL v2/v3/v5 runner layouts."""
    alg = getattr(runner, "alg", None)
    if alg is None:
        raise AttributeError("Runner has no .alg attribute")

    candidates = [
        getattr(getattr(alg, "actor", None), "mlp", None),
        getattr(alg, "actor", None),
        getattr(getattr(alg, "policy", None), "actor", None),
    ]
    for mod in candidates:
        if isinstance(mod, nn.Sequential) or (
            isinstance(mod, nn.Module) and hasattr(mod, "0") and isinstance(getattr(mod, "0"), nn.Linear)
        ):
            return mod
    raise RuntimeError("Could not locate RSL-RL actor Sequential MLP module on runner.alg")


def load_actor_from_onnx_into_runner(runner: Any, onnx_path: str | Path, device: str | torch.device = "cpu") -> None:
    """Copy ONNX actor weights into an initialized RSL-RL runner in-place."""
    state_dict = extract_actor_state_dict_from_onnx(onnx_path)
    actor_mlp = _find_actor_mlp(runner)

    target_sd = actor_mlp.state_dict()
    for k, v in state_dict.items():
        if k not in target_sd:
            raise KeyError(f"Key '{k}' from ONNX not found in target actor MLP keys: {list(target_sd.keys())}")
        if tuple(target_sd[k].shape) != tuple(v.shape):
            raise ValueError(f"Shape mismatch for '{k}': ONNX {tuple(v.shape)} vs actor {tuple(target_sd[k].shape)}")

    actor_mlp.load_state_dict({k: v.to(device) for k, v in state_dict.items()}, strict=True)


def build_reference_mlp(in_dim: int = 57, hidden_dims: tuple[int, ...] = (512, 256, 128), out_dim: int = 16) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(prev, h))
        layers.append(nn.ELU())
        prev = h
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)


def verify_onnx_roundtrip(onnx_path: str | Path, num_samples: int = 100, seed: int = 42) -> float:
    """Load ONNX weights into PyTorch MLP and compare outputs against onnxruntime."""
    import onnxruntime as ort

    sd = extract_actor_state_dict_from_onnx(onnx_path)
    in_dim = int(sd["0.weight"].shape[1])
    out_keys = [k for k in sd if k.endswith(".weight")]
    last_w = sd[out_keys[-1]]
    out_dim = int(last_w.shape[0])
    hidden_dims = tuple(int(sd[k].shape[0]) for k in out_keys[:-1])

    mlp = build_reference_mlp(in_dim=in_dim, hidden_dims=hidden_dims, out_dim=out_dim)
    mlp.load_state_dict(sd, strict=True)
    mlp.eval()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    rng = np.random.default_rng(seed)
    x_np = rng.normal(0.0, 1.0, size=(num_samples, in_dim)).astype(np.float32)

    with torch.no_grad():
        y_torch = mlp(torch.from_numpy(x_np)).cpu().numpy()

    y_ort = np.concatenate(
        [sess.run([out_name], {in_name: x_np[i : i + 1]})[0] for i in range(num_samples)],
        axis=0,
    )
    return float(np.max(np.abs(y_torch - y_ort)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify or convert official S10 policy.onnx actor weights.")
    parser.add_argument("--onnx", type=Path, required=True, help="Path to policy.onnx")
    parser.add_argument("--save-pt", type=Path, default=None, help="Optional output path for extracted actor state_dict")
    parser.add_argument("--verify", action="store_true", help="Run 100-sample ONNX vs PyTorch numerical check")
    args = parser.parse_args()

    sd = extract_actor_state_dict_from_onnx(args.onnx)
    print("Extracted tensors:", {k: tuple(v.shape) for k, v in sd.items()})

    if args.save_pt is not None:
        args.save_pt.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"actor_mlp_state_dict": sd}, args.save_pt)
        print(f"Saved actor state_dict to {args.save_pt}")

    if args.verify:
        max_err = verify_onnx_roundtrip(args.onnx)
        print(f"Max abs diff (PyTorch vs ONNXRuntime over 100 samples): {max_err:.3e}")
        if max_err >= 2e-5:
            raise SystemExit(f"Verification failed: max_err={max_err} >= 2e-5")


if __name__ == "__main__":
    main()
