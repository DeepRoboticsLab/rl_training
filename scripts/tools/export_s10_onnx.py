# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""Export an S10 RSL-RL 5.0.1 (or legacy) .pt checkpoint to a drop-in sdk_deploy policy.onnx.

No Isaac Sim / IsaacLab dependency required. Enforces the exact S10PolicyRunner contract:
  - Input : 'obs'     float32[1, 57]
  - Output: 'actions' float32[1, 16]
  - Verification: ONNX Runtime max_abs_diff < 1e-5

Example:
    python scripts/tools/export_s10_onnx.py \
        --checkpoint_path logs/rsl_rl/deeprobotics_s10_rough/<run>/model_1000.pt \
        --output_path exported/policy.onnx
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os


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


export_checkpoint_to_onnx = _load_warmstart_utils().export_checkpoint_to_onnx


def main() -> None:
    parser = argparse.ArgumentParser(description="Export an S10 RSL-RL checkpoint to verified policy.onnx.")
    parser.add_argument("--checkpoint_path", required=True, help="Path to RSL-RL model_*.pt checkpoint.")
    parser.add_argument("--output_path", required=True, help="Destination .onnx path.")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version (17 or 18; default: 17).")
    parser.add_argument("--no_verify", action="store_true", default=False, help="Skip ONNX Runtime verification.")
    args = parser.parse_args()

    report = export_checkpoint_to_onnx(
        checkpoint_path=args.checkpoint_path,
        output_onnx_path=args.output_path,
        opset_version=args.opset,
        verify_ort=not args.no_verify,
        expected_obs_dim=57,
        expected_action_dim=16,
        atol=1e-5,
    )
    print("[INFO] Exported S10 policy.onnx successfully:")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
