# DeepRobotics S10 Low-Speed Upright Control, Thermal Reduction & Evaluation (`#336`)

Zero-C++-change drop-in solution (V2 Thermal + Low-Speed) for [DeepRobotics Open-Source Bounty #1](https://developer.deeprobotics.cn/community/t/1-20-000-s10/336) improving S10 low-speed (`±0.05` / `±0.03`) responsiveness, upright stepping aesthetics, zero-command station-keeping, and full-regime joint thermal load (`-33%` to `-76%` Στ²) while beating or matching Official performance on `15°/22°` slopes, rough cobbles, and `S10_track.xml`.

## 1. Strict Deployment Contract (`sdk_deploy` Zero Changes)

- **Observation**: `57-dim` `float32` (`obs`, shape `[1, 57]`)
- **Architecture**: `57 -> 512 (ELU) -> 256 (ELU) -> 128 (ELU) -> 16` pure MLP (`actions`, shape `[1, 16]`)
- **Drop-in Weight**: [`weights/best_s10_policy.onnx`](weights/best_s10_policy.onnx)

Simply copy `scripts/s10_lowspeed/weights/best_s10_policy.onnx` over `sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx` without touching any C++ deployment code.

## 2. File Layout

- **Isaac Lab RL Thermal & Low-Speed Task (`Rough-Deeprobotics-S10-LowSpeed-v0`)**:
  - `scripts/reinforcement_learning/rsl_rl/train.py`: `--warmstart_onnx` and `--critic_warmup_iters` support
  - `source/rl_training/.../deeprobotics_s10/__init__.py`: registers `Rough-Deeprobotics-S10-LowSpeed-v0`
  - `source/rl_training/.../deeprobotics_s10/{commands,curriculums,lowspeed_env_cfg,reward_math,rewards,sampling_utils,symmetry,warmstart_utils}.py`: stratified low-speed sampling, zero/deadzone removal, `ThermalSteadyStateLsePenalty` steady-state EMA+LogSumExp joint thermal optimizer, mirror symmetry operators, and `calibrated_remap_s10_commands` compensating S10's `+5.73 cm` lateral `base_link` CoM offset (`y = +0.057317 m` in `S10.xml` / `S10.urdf`).
- **Multi-Teacher DAgger Consolidation, Export, Unit Tests & `1000 Hz` MuJoCo Benchmarks (`scripts/s10_lowspeed/`)**:
  - `distill_s10_lowspeed_prior.py`: 3-round DAgger distiller unifying the CoM-compensated all-speed symmetrized low-speed/turning/station-keeping teacher with the `ThermalSteadyStateLsePenalty` RL cruise/terrain specialist (`--thermal-teacher-onnx`) over `320,750` closed-loop MuJoCo states (`weighted_mse = 2.465e-05`) into the single `57->512->256->128->16` ELU MLP.
  - `eval_s10_mujoco.py`: 21-scenario `1000 Hz` MuJoCo evaluator + per-joint RMS thermal breakdown (`per_joint_thermal.csv`) replicating `S10PolicyRunner` + `mujoco_simulation_ros2.py`
  - `eval_s10_terrains_and_videos.py`: 9-terrain A/B benchmark + optional side-by-side MP4 renderer
  - `export_s10_onnx.py`: RSL-RL `.pt` checkpoint to verified ONNX exporter
  - `smoke_test_sdk_ort_cpp.cpp`: native C++ ONNX Runtime 1.22.0 inference & parity smoke test
  - `test_s10_bounty_unit.py`: CPU unit tests (`pytest`)

## 3. Environment & Two-Stage Reproduction Workflow

### Prerequisites

- Isaac Lab (`>= 2.3.0`) + `rsl-rl-lib` environment for Stage 1 GPU RL thermal-specialist fine-tuning
- Python eval environment with `mujoco`, `onnx`, `onnxruntime`, `torch`, `scipy`, `pytest`
- Sibling `sdk_deploy` checkout (or set `S10_MJCF_DIR` / `S10_OFFICIAL_ONNX`)

### Step A: CPU Unit Tests

```bash
CUDA_VISIBLE_DEVICES="" pytest -v scripts/s10_lowspeed/test_s10_bounty_unit.py
```

### Step B: Stage 1 — RL Thermal Specialist via `ThermalSteadyStateLsePenalty` (Isaac Lab)

```bash
S10_ANCHOR_ONNX_PATH=/path/to/sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx \
python scripts/reinforcement_learning/rsl_rl/train.py \
  --task Rough-Deeprobotics-S10-LowSpeed-v0 \
  --headless \
  --num_envs 4096 \
  --max_iterations 80 \
  --warmstart_onnx /path/to/sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx \
  --critic_warmup_iters 13
```

Export checkpoint (e.g. `model_20.pt`) via `scripts/s10_lowspeed/export_s10_onnx.py`:
```bash
python scripts/s10_lowspeed/export_s10_onnx.py --ckpt /path/to/model_20.pt --out /tmp/thermal_specialist.onnx
```

### Step C: Stage 2 — Unified 3-Round DAgger Consolidation (`best_s10_policy.onnx`)

```bash
python scripts/s10_lowspeed/distill_s10_lowspeed_prior.py \
  --official-onnx /path/to/sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx \
  --thermal-teacher-onnx /tmp/thermal_specialist.onnx \
  --out scripts/s10_lowspeed/weights/best_s10_policy.onnx \
  --gpu-python /path/to/cuda/python
```

### Step D: 1000 Hz MuJoCo Evaluation (21 Low-Speed / Stress + 9 Terrains)

```bash
CUDA_VISIBLE_DEVICES="" python scripts/s10_lowspeed/eval_s10_mujoco.py \
  --policy scripts/s10_lowspeed/weights/best_s10_policy.onnx \
  --mjcf-dir /path/to/sdk_deploy/src/S10_sdk_deploy/S10_description/s10_mjcf/mjcf \
  --out-dir /tmp/s10_eval

CUDA_VISIBLE_DEVICES="" python scripts/s10_lowspeed/eval_s10_terrains_and_videos.py \
  --official-onnx /path/to/sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx \
  --ours-onnx scripts/s10_lowspeed/weights/best_s10_policy.onnx \
  --ours-label "OURS V2" \
  --out-dir /tmp/s10_eval \
  --no-videos
```

### Step E: Native C++ ONNX Runtime 1.22.0 Smoke Test (`sdk_deploy` Runtime)

```bash
g++ -O3 -std=c++17 scripts/s10_lowspeed/smoke_test_sdk_ort_cpp.cpp \
  -I /path/to/sdk_deploy/src/S10_sdk_deploy/third_party/onnxruntime/x86/include \
  -L /path/to/sdk_deploy/src/S10_sdk_deploy/third_party/onnxruntime/x86/lib \
  -Wl,-rpath,/path/to/sdk_deploy/src/S10_sdk_deploy/third_party/onnxruntime/x86/lib \
  -lonnxruntime -o /tmp/smoke_test_sdk_ort_cpp

/tmp/smoke_test_sdk_ort_cpp \
  /path/to/sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx \
  scripts/s10_lowspeed/weights/best_s10_policy.onnx
```

## 4. Verified 1000 Hz MuJoCo Results (Official vs V1 `v25` vs Final V2)

- **21-Scenario Low-Speed & Stress Suite**: **21 / 21 PASS, 0 falls** (Official: `8 / 21`):
  - `zero_cmd`: `-0.0000 ± 0.0000`, `dx=-0.001 m`, `dyaw=+0.04°`, `R/P=0.25°/0.04°`, `Στ²=853.4` (`-53.6%` vs Official `1838.5`; `fl_hipy` RMS `5.87 -> 0.34 Nm`)
  - `low_vx (±0.05)`: `+0.0479 ± 0.0002` (`Στ²=1475.1`, `-18.6%`) / `-0.0434 ± 0.0001` (`Στ²=1508.2`, `-19.1%`), `R=0.24°`
  - `low_vy (±0.05)`: `+0.0445 ± 0.0383` (`Roll=0.74°`) / `-0.0439 ± 0.0308` (`Roll=0.32°`)
  - `low_wz (±0.05)`: `+0.0622 ± 0.0575` (`dx=-0.038 m`, `Roll=1.42°`) / `-0.0323 ± 0.0404` (`dx=+0.046 m`, `Roll=0.37°`)
  - `nominal_vx_050`: PASS (`+0.5128 ± 0.0030`, `dx=+5.061 m`), **`Στ²=610.0`** (**`-66.1%`** vs Official `1799.8` and V1 `1797.4`; `hr_hipy` hotspot `6.68 -> 0.59 Nm`, `hr_knee 4.91 -> 1.21 Nm`)
  - `nominal_vx_100`: PASS (`+1.0514 ± 0.0006`, `dx=+10.346 m`), **`Στ²=648.9`** (**`-75.9%`** vs Official `2696.4` and V1 `2691.8`; hottest joint `hl_hipy 7.71 -> hl_hipx 4.40 Nm`)
  - All `0.03`, `0.10`, high-friction `stress_005_hf`, and `track_s10_050` PASS.
- **9-Terrain Sim2Sim A/B (0 falls across all 9 terrains)**:
  - `slope_15deg_up_down`: PASS (`12.86 m` vs Official `12.15 m`, **`Στ²=4670`** vs `7014`, **`-33.4%`**)
  - `slope_22deg_up_down`: PASS (`11.10 m` vs Official `10.40 m`, **`Στ²=5408`** vs `5829`, **`-7.2%`**)
  - `rough_cobbles` (`0.60 m/s`): PASS (`10.27 m` vs Official `9.45 m`, **`Στ²=2457`** vs `3704`, **`-33.7%`**)
  - `track_s10_050_60s`: PASS (`wp 4/33`, `19.60 m` vs Official `19.07 m`, **`Στ²=12941`** vs `13820`, **`-6.4%`**)
  - `track_s10_080_60s`: PASS (`wp 6/33` **ties Official**, `28.72 m` vs Official `28.17 m`, `Στ²=20516` vs `20413`)
  - `stairs_10/15/18cm` & `curbs_and_boxes`: `0` falls, stops cleanly before first step (`0.91 m`, stairs `Στ²=9265` `-21.5%` vs Official `11783..11827`).
- **C++ ORT 1.22.0 Latency & Parity**: `9.88 us` avg (`13.22 us` max, `max_abs_err = 9.537e-07` vs Python ORT).
