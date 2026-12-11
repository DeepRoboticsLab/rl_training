# DeepRobotics S10 Low-Speed Upright Control & Evaluation (`#336`)

Zero-C++-change drop-in solution for [DeepRobotics Open-Source Bounty #1](https://developer.deeprobotics.cn/community/t/1-20-000-s10/336) improving S10 low-speed (`±0.05` / `±0.03`) responsiveness, upright stepping aesthetics, zero-command station-keeping, and joint thermal balance while preserving Official `22°` slope, rough cobble, and track performance.

## 1. Strict Deployment Contract (`sdk_deploy` Zero Changes)

- **Observation**: `57-dim` `float32` (`obs`, shape `[1, 57]`)
- **Architecture**: `57 -> 512 (ELU) -> 256 (ELU) -> 128 (ELU) -> 16` pure MLP (`actions`, shape `[1, 16]`)
- **Drop-in Weight**: [`weights/best_s10_policy.onnx`](weights/best_s10_policy.onnx)

Simply copy `scripts/s10_lowspeed/weights/best_s10_policy.onnx` over `sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx` without touching any C++ deployment code.

## 2. File Layout

- Isaac Lab Task & RL Components:
  - `scripts/reinforcement_learning/rsl_rl/train.py`: `--warmstart_onnx` and `--critic_warmup_iters` support
  - `source/rl_training/.../deeprobotics_s10/__init__.py`: registers `Rough-Deeprobotics-S10-LowSpeed-v0`
  - `source/rl_training/.../deeprobotics_s10/{commands,curriculums,lowspeed_env_cfg,reward_math,rewards,sampling_utils,symmetry,warmstart_utils}.py`
- Portable Distillation, Export, Unit Tests & `1000 Hz` MuJoCo Benchmarks:
  - `scripts/s10_lowspeed/distill_s10_lowspeed_prior.py`: 3-round DAgger distillation with CoM-offset compensation (`y = +0.057317 m` in `S10.xml`/`S10.urdf`), upright low-speed stepping symmetry, smooth zero-command wheel lock, and raw Official cruise blending
  - `scripts/s10_lowspeed/eval_s10_mujoco.py`: 21-scenario `1000 Hz` MuJoCo evaluator replicating `S10PolicyRunner` + `mujoco_simulation_ros2.py`
  - `scripts/s10_lowspeed/eval_s10_terrains_and_videos.py`: 9-terrain A/B benchmark + optional side-by-side MP4 renderer
  - `scripts/s10_lowspeed/export_s10_onnx.py`: RSL-RL `.pt` checkpoint to verified ONNX exporter
  - `scripts/s10_lowspeed/smoke_test_sdk_ort_cpp.cpp`: native C++ ONNX Runtime 1.22.0 inference & parity smoke test
  - `scripts/s10_lowspeed/test_s10_bounty_unit.py`: CPU unit tests (`pytest`)

## 3. Environment & Reproduction Steps

### Prerequisites

- Isaac Lab (`>= 2.3.0`) + `rsl-rl-lib` environment for GPU RL / GPU distillation
- Python eval environment with `mujoco`, `onnx`, `onnxruntime`, `torch`, `scipy`, `pytest`
- Sibling `sdk_deploy` checkout (or set `S10_MJCF_DIR` / `S10_OFFICIAL_ONNX`)

### Step A: CPU Unit Tests

```bash
CUDA_VISIBLE_DEVICES="" pytest -v scripts/s10_lowspeed/test_s10_bounty_unit.py
```

### Step B: Optional RL Warm-Start Fine-Tuning (Isaac Lab)

```bash
S10_ANCHOR_ONNX_PATH=/path/to/sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx \
python scripts/reinforcement_learning/rsl_rl/train.py \
  --task Rough-Deeprobotics-S10-LowSpeed-v0 \
  --headless \
  --num_envs 4096 \
  --max_iterations 80 \
  --warmstart_onnx /path/to/prior/policy.onnx \
  --critic_warmup_iters 13
```

### Step C: Reproduce `best_s10_policy.onnx` via 3-Round DAgger Distillation

```bash
python scripts/s10_lowspeed/distill_s10_lowspeed_prior.py \
  --official-onnx /path/to/sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx \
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
  --ours-label "OURS V25" \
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

## 4. Verified 1000 Hz MuJoCo Results

- **21-Scenario Low-Speed & Stress Suite**: **21 / 21 PASS, 0 falls** (Official: `8 / 21`):
  - `zero_cmd`: `+0.0000 ± 0.0000`, `dx=-0.000 m`, `dyaw=+0.06°`, `R/P=0.25°/0.03°`, `Στ²=853.3` (`-53.6%` vs Official)
  - `low_vx (±0.05)`: `+0.0472 ± 0.0006` / `-0.0444 ± 0.0002`, `R/P <= 0.25°/0.14°`
  - `low_vy (±0.05)`: `+0.0453 ± 0.0391` / `-0.0449 ± 0.0309`, `Roll <= 0.72°`
  - `low_wz (±0.05)`: `+0.0387 ± 0.0406` (`dx=+0.002 m`) / `-0.0360 ± 0.0387` (`dx=+0.057 m`), `Roll <= 1.54°`
  - All `0.03`, `0.10`, nominal, high-friction stress (`stress_005_hf`), and `track_s10_050` PASS.
- **9-Terrain Sim2Sim A/B**:
  - `slope_15deg_up_down`: PASS (`12.19 m`, `Στ²=7009`)
  - `slope_22deg_up_down`: PASS (`10.33 m`, `Στ²=5698`, cooler than Official `5829`)
  - `rough_cobbles` (`0.60 m/s`): PASS (`9.05 m`, `Στ²=4053`)
  - `track_s10_050_60s` / `track_s10_080_60s`: PASS (`wp 4/33` `19.11 m` / `wp 5/33` `21.82 m`)
  - `stairs_10/15/18cm` & `curbs_and_boxes`: `0` falls, stopped at first step (`0.91 m`, matching Official stairs behavior).
- **C++ ORT 1.22.0 Latency & Parity**: `22.51 us` avg (`max_abs_err = 3.874e-7` vs Python ORT).
