# DeepRobotics Lynx S10 — Bounty #1 Drop-In Low-Speed & Obstacle Policy (`bounty1_s10`)

Single drop-in `57 -> 512 -> 256 -> 128 -> 16` ELU `policy.onnx` (**zero `sdk_deploy` C++ edits**) for DeepRobotics Lynx S10 solving the `0.05` single-axis deadzone (`vx`, `vy`, `wz`) while strictly maintaining zero-command stability, nominal speed calibration & monotonicity, cross-platform 8/8 obstacle traversal, and active-regime thermal efficiency.

## Quick Verification (1 Command)

Place `policy.onnx` into `sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx` (or pass `--policy` directly) and run the 81-scenario 1000 Hz MuJoCo suite matching `s10_policy_runner.hpp` bit-for-bit:

```bash
python eval_s10_mujoco.py \
  --policy policy.onnx \
  --baseline factory_baseline.json \
  --sdk-deploy-dir /path/to/sdk_deploy \
  --workers 8 \
  --out-json eval_full81.json \
  --out-md eval_full81.md
```

## Verified Results Summary (`policy.onnx`, SHA256 `BBB2F39B...5345F`)

- **ONNX Contract**: `obs: float32[1,57] -> actions: float32[1,16]`, single-file opset 17 (`784,849 B`), `0.027 ms` Win / `0.013 ms` Linux inference, `0` NaN, **0 `sdk_deploy` edits**.
- **Zero-Command Stability (10s)**: `0.0074 m` drift, `-2.49 deg` yaw (**PASS**, 23x lower drift than Factory `0.171 m`).
- **Low-Speed `±0.05` (All 6 Axes Sustained `s2..s9`)**: **PASS** (`vx = +0.0543 / -0.0588 m/s`, `vy = +0.0411 / -0.0475 m/s`, `wz = +0.0388 / -0.0452 rad/s`).
- **`linear_y = ±0.05` Yaw Coupling**: **PASS** (`+4.61 deg / -0.32 deg` over 10s, `|wz| = 0.0080 rad/s`).
- **Nominal Calibration & Monotonicity (24 Sweep Points)**: **PASS** (`mono = True` across X, Y, Yaw; `vx=0.5/1.0 -> 0.465/0.929`, `vy=0.4 -> 0.383 [-4.4%]`).
- **Obstacles (All 8 Terrains, Single ONNX, Both Windows & Linux)**: **PASS 8/8 Windows & 8/8 Linux** (`boxes_12cm_1.5: 9.52 m [+33%]`, `boxes_12cm_1.8: 9.87 m [+67%]`, `step_0.16: 10.33 m`, `S10_track.xml: 32.73 m`, `slope_15/25: 11.92 / 11.26 m`).
- **Thermal (Full Disclosure)**:
  - **Active-23 Like-for-Like** (all 23 non-stress scenarios where Factory moves): **`-13.6%` total `sum(tau^2)`**, `15/16` joints RMS `<=` Factory (worst `fl_hipx = +0.04%`), all 4 wheels `-7%..-42%`.
  - **All-39 (incl. 16 Factory-deadzone scenarios)**: `+1.31%` total `sum(tau^2)` on Windows.
- **42-Cell Sim2Real Stress Suite**: `0/42` falls, all 42 cells positive (`14/14` Yaw `>= +0.0345`, `12/14` X `>= +0.0321`, `stiction_0.5Nm_x = +0.0231` [6.2x Factory], `12/14` Y `|dyaw| < 6 deg`).
- **19-Case Unseen Off-Grid Generalization**: `0/19` falls, smooth linearity on `±0.04/±0.06/±0.12`, diagonal `(+0.05, ±0.05) -> +1.06/-2.79 deg`, unseen compound DR PASS.

## 3-Stage Reproducible Training Pipeline

1. **Stage-1 Native IsaacLab (`rl_training_s10_bounty1.patch`)**: Apply cleanly onto `DeepRoboticsLab/rl_training` HEAD (`git apply --check rl_training_s10_bounty1.patch`). Fixes all 6 S10 deadzone bugs, adds ONNX warm-start + critic warmup, frozen-factory teacher action anchoring, yaw-decoupling, 16-joint thermal balance, and Sim2Real DR.
2. **Stage-2 1000 Hz MuJoCo Replay-Anchored Joint Flat + Obstacle PPO (`mujoco_replay_polish.py`)**: Bridges the PhysX-vs-MuJoCo contact/stiction Sim2Sim gap directly inside exact 1000 Hz MuJoCo with asymmetric privileged critic, 50/50 clean-vs-DR stratification, and on-policy obstacle episodes.
3. **Stage-3 Multi-Expert DAgger Policy Distillation (`distill_s10_specialists.py`)**: Fuses our verified Stage-2 RL regime specialists into one single `57->512->256->128->16` ELU `policy.onnx` via smooth command-space blending across continuous commands, off-grid speeds, diagonal `(vx, vy)`, DR, and all 8 obstacle terrains.

## Unit Tests

```bash
python test_s10_bounty1.py
python test_stage2_mujoco.py --mode mujoco
python test_stage2_mujoco.py --mode torch
python test_distill.py --mode mujoco
python test_distill.py --mode torch
```

*Note: All metrics above are verified in 1000 Hz MuJoCo simulation on both Windows and Linux; physical Lynx S10 hardware verification is pending official DeepRobotics testing.*
