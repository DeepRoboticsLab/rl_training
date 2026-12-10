# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""Convert an official S10 57->512->256->128->16 ELU ONNX policy into an RSL-RL 5.0.1 warm-start checkpoint.

Also verifies exact forward numerical parity (max_abs_diff < 1e-5) against ONNX Runtime.
Runs completely standalone without launching Isaac Sim.

Example:
    python scripts/tools/init_s10_from_onnx.py \
        --onnx_path ../sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx \
        --output_pt /content/work/s10_warmstart_actor.pt \
        --init_std 0.25
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys

import torch


def _load_warmstart_utils():
    """Load warmstart_utils.py directly without triggering IsaacLab package __init__ imports."""
    this_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(this_dir, "warmstart_utils.py"),
        os.path.normpath(
            os.path.join(
                this_dir,
                "..",
                "..",
                "source",
                "rl_training",
                "rl_training",
                "tasks",
                "manager_based",
                "locomotion",
                "velocity",
                "config",
                "wheeled",
                "deeprobotics_s10",
                "warmstart_utils.py",
            )
        ),
    ]
    for path in candidates:
        if os.path.isfile(path):
            spec = importlib.util.spec_from_file_location("_s10_warmstart_utils", path)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod
    raise ModuleNotFoundError(f"Could not locate warmstart_utils.py; searched: {candidates}")


_ws = _load_warmstart_utils()
build_elu_mlp_from_weights = _ws.build_elu_mlp_from_weights
build_rsl_rl_actor_state_dict_from_onnx = _ws.build_rsl_rl_actor_state_dict_from_onnx
extract_mlp_weights_from_onnx = _ws.extract_mlp_weights_from_onnx
verify_torch_vs_onnx = _ws.verify_torch_vs_onnx


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert an S10 ONNX policy to an RSL-RL 5.0.1 warm-start actor checkpoint and verify parity."
    )
    parser.add_argument("--onnx_path", required=True, help="Path to official factory policy.onnx.")
    parser.add_argument("--output_pt", required=True, help="Output .pt warm-start checkpoint path.")
    parser.add_argument(
        "--init_std",
        type=float,
        default=0.25,
        help="Initial Gaussian exploration std for warm-start fine-tuning (default: 0.25).",
    )
    parser.add_argument(
        "--wheel_init_std",
        type=float,
        default=None,
        help="Optional distinct initial std for the 4 wheel actions (indices 12..15).",
    )
    parser.add_argument(
        "--std_type",
        choices=["log", "scalar"],
        default="log",
        help="RSL-RL 5.x GaussianDistribution std_type (S10 uses 'log').",
    )
    parser.add_argument("--no_verify", action="store_true", default=False, help="Skip ONNX Runtime parity check.")
    args = parser.parse_args()

    weights = extract_mlp_weights_from_onnx(args.onnx_path)
    obs_dim = int(weights[0][0].shape[1])
    action_dim = int(weights[-1][0].shape[0])
    hidden_dims = [int(w.shape[0]) for w, _ in weights[:-1]]
    print(f"[INFO] Extracted ONNX MLP: {obs_dim} -> {' -> '.join(map(str, hidden_dims))} -> {action_dim} (ELU)")

    if not args.no_verify:
        mlp = build_elu_mlp_from_weights(weights)
        max_diff = verify_torch_vs_onnx(mlp, args.onnx_path, obs_dim=obs_dim, atol=1e-5)
        print(f"[INFO] ONNX -> PyTorch roundtrip parity PASSED: max_abs_diff = {max_diff:.3e} (< 1e-5)")

    if args.wheel_init_std is not None and action_dim == 16:
        init_std: float | list[float] = [float(args.init_std)] * 12 + [float(args.wheel_init_std)] * 4
    else:
        init_std = float(args.init_std)

    actor_sd = build_rsl_rl_actor_state_dict_from_onnx(
        args.onnx_path,
        init_std=init_std,
        std_type=args.std_type,
    )

    ckpt = {
        "actor_state_dict": actor_sd,
        "iter": 0,
        "infos": {
            "source_onnx": os.path.abspath(args.onnx_path),
            "obs_dim": obs_dim,
            "action_dim": action_dim,
            "hidden_dims": hidden_dims,
            "init_std": init_std,
            "std_type": args.std_type,
            "warmstart_actor_only": True,
        },
    }

    out_path = os.path.abspath(args.output_pt)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save(ckpt, out_path)
    print(f"[INFO] Saved RSL-RL 5.0.1 actor warm-start checkpoint -> {out_path}")


if __name__ == "__main__":
    main()
