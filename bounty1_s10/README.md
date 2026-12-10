# V2 Policy Update (`d8_w2_28_uf16_wkw.onnx`) — 8/8 Strict Official Linux Full-81 + 11/11 Dynamic Joystick PASS

> **Drop-in ONNX upgrade** for PR #49 (`bounty1_s10/policy.onnx`, `784,849 bytes`, SHA256 `135E9D290DD2BC64EAE5BCBD579F8DFBEED011CC5D1EB106702D03FEB106B9BD`). Zero `sdk_deploy` C++ changes (`[1, 57] -> [1, 16]` float32 ELU MLP, `0.012 ms` Linux / `0.029 ms` Windows ORT CPU latency).
>
> **Verification scope (honest disclosure)**: Fully verified across an 81-scenario deterministic 1000 Hz MuJoCo Sim2Sim & Sim2Real suite (Linux x86_64 & Windows AMD64), an 11-scenario 1000 Hz Dynamic Joystick & Startup Overshoot suite, and 19 blind off-grid / diagonal / compound-DR tests (`0` falls, `0` NaNs across all runs). **Physical Lynx S10 hardware testing has not been run locally and is pending official hardware evaluation.**

---

## 1. What V2 Upgrades Over V1 (`BBB2F39B...` -> `135E9D29...`)

V2 was trained from our V1 champion using 5 coherent low-speed/obstacle specialists (`soft_startup_yaw`, closed-loop wheel-velocity `stiction_x`, signed `low_y_pos`/`low_y_neg` yaw-decoupled stress DR, and co-adapted `obs_cool_v2`), fused via multi-expert DAgger with dynamic joystick transition episodes (`dyn_trans`), and refined with zero-ortho output-head optimization:

| Metric | Official Factory | V1 (`BBB2F39B`) | **V2 (`135E9D29`) — Linux Full-81** | **V2 (`135E9D29`) — Win Full-81** |
| --- | --- | --- | --- | --- |
| **Strict 8-Gate Verdict** | Baseline | `6/8` (G6 & G8 missed) | **`8/8 PASS` (`overall_pass=True`)** | **`7/8`** (`obs=8/8`, see OS note below) |
| **Zero-Cmd `(0,0,0)` 10s Drift / Yaw** | `0.1713 m / -3.17 deg` | `0.0074 m / -2.49 deg` | **`0.0071 m / -2.42 deg`** (`24x` less drift) | **`0.0071 m / -2.42 deg`** |
| **Single-Axis `±0.05` X (SS 2–10s)** | `+0.0112 / -0.0423 m/s` | `+0.0543 / -0.0588 m/s` | **`+0.0524 / -0.0510 m/s`** | **`+0.0524 / -0.0510 m/s`** |
| **Single-Axis `±0.05` Y (SS 2–10s)** | `0.0000 / 0.0000 m/s` (DEAD) | `+0.0411 / -0.0475 m/s` | **`+0.0417 / -0.0505 m/s`** | **`+0.0417 / -0.0505 m/s`** |
| **Single-Axis `±0.05` Yaw (SS 2–10s)** | `-0.0056 / -0.0054 rad/s` (DEAD) | `+0.0388 / -0.0452 rad/s` | **`+0.0499 / -0.0474 rad/s`** | **`+0.0499 / -0.0474 rad/s`** |
| **`Y = ±0.05` Yaw Coupling (10s)** | N/A (motionless) | `+4.61 / -0.32 deg` | **`+1.27 / -1.70 deg`** (`|wz|=0.0024 rad/s`) | **`+1.27 / -1.70 deg`** |
| **Dynamic Joystick Startup Kick (`0->±0.05` Yaw `s0/s1`, 250ms peak)** | Dead (`FAIL`) | `-0.234 / -0.149`, pk `0.2837` (`FAIL`) | **`+0.056 / -0.045`, pk `0.0834` (`11/11 PASS`)** | **`+0.056 / -0.045`, pk `0.0834` (`11/11 PASS`)** |
| **E-STOP `1.0 -> 0` Settle / Post-Hold Drift** | `1.02 s` / `0.0285 m` | `0.64 s` / `0.0246 m` | **`0.64 s` / `0.0161 m`** (`0.117 m` brake) | **`0.64 s` / `0.0161 m`** |
| **Strict 42-Cell Sim2Real Stress (G6)** | Fails deadzone | `min=0.0231`, `y_yaw=11.16 deg` (`FAIL`) | **`0/42` falls, `min=0.0330`, `y_yaw=3.60 deg` (`PASS`)** | **`0/42` falls, `min=0.0330`, `y_yaw=3.60 deg` (`PASS`)** |
| **24-pt Monotonicity & Nominal Calib.** | `vy0.4=0.430`, `wz0.5=0.105` | `mono=True`, `PASS` | **`mono=True`, `vx1.0=0.928`, `vy0.4=0.385 (-3.8%)` (`PASS`)** | **`mono=True`, `PASS`** |
| **Obstacles (8 Terrains, single ONNX)** | `8/8` Baseline | `8/8 PASS` | **`8/8 PASS`** (`boxes12@1.5: 10.93m`, `@1.8: 12.43m`) | **`8/8 PASS`** (`boxes12@1.5: 8.49m`, `@1.8: 9.00m`) |
| **Active-23 Thermal (Like-for-Like)** | Baseline (`4978.6`) | `-9.94%`, `15/16` RMS (`13/16` `s2`) | **`-15.38%` (`4213.0`), `16/16` COOLER (`0/16` hot; worst `-0.74%` RMS / `-3.28%` `s2`)** | `-10.14%` (`4473.7`), `4/16` hot (see note) |
| **All-39 Non-Stress Total `sum(tau^2)`** | Baseline (`3466.0`) | `+6.85%` Lin / `+1.31%` Win | **`-3.61%` (`3341.0`) — net cooler incl. 16 Factory-deadzone runs!** | `+0.83%` (`3494.7`, see note) |

### Cross-OS Determinism & Windows Box-Bounce Disclosure
Across the 39 non-stress scenarios, **32/39 are numerically identical (`<= 1 tau^2` difference)** and **37/39 match within `<= 76 tau^2`** between Linux x86_64 (AVX-512 ORT) and Windows AMD64 (AVX2 ORT). The sole discrepancy arises from IEEE-754 float32 matmul rounding diverging on discrete block edges in `obs_boxes_12cm_1.8` (`sum(tau^2) 8,449 -> 13,436`, max_x `12.43 m -> 9.00 m`, still `+52%` over Factory `5.91 m`) and `obs_boxes_12cm_1.5` (`10,349 -> 11,292`, max_x `10.93 m -> 8.49 m`, still `+19%` over Factory `7.15 m`). That single chaotic obstacle bounce accounts for the entire `+4.44%` delta (`All-39 -3.61% -> +0.83%`, `Active-23 0/16 -> 4/16` hot: `fr_hipy +2.96%/+5.31%`, `fr_knee +1.81%`, `fr_wheel +0.47%`, `fl_wheel -0.55%/+1.06%`). All 8/8 terrains still pass with `0` falls on both OSes.

---

## 2. Visual Evidence (Charts & 3-Panel Synchronized 1000 Hz MuJoCo Videos)

- **High-DPI Charts (`charts/`)**:
  - `00_executive_summary.png` — 2x2 hero dashboard (6-axis `±0.05`, zero-drift & Y yaw decoupling, 8/8 obstacles, all 16/16 joints green)
  - `01_lowspeed_and_calibration.png` — `±0.05` accuracy, decoupling, and nominal speed calibration vs Factory, PR #47 & PR #48
  - `02_monotonicity_and_sim2real_stress.png` — X/Y/Yaw 24-pt sweeps + 42-cell Sim2Real stress suite (`14 perturbations x 3 axes`)
  - `03_obstacles_and_16joint_thermal.png` — 8-terrain raw meters + all 16 named joints RMS torque comparison
- **3-Panel Side-by-Side Comparison Videos & GIFs (`videos/`, Factory vs V1 vs V2)**:
  - `low_yaw_m005.{mp4,gif}` — Pure Yaw `-0.05 rad/s` startup audit (Factory dead, V1 elastic startup kick `-0.234 rad/s`, V2 smooth zero-kick `-0.045 rad/s`)
  - `low_y_p005.{mp4,gif}` — Pure Lateral `+0.05 m/s` (Factory motionless, V2 straight crab walk with `1.27 deg/10s` yaw coupling)
  - `low_x_stiction.{mp4,gif}` — Sim2Real `0.5 Nm` joint stiction stress on `X = +0.05 m/s` (Factory stuck, V1 bogged down, V2 rolls smoothly at `<50%` torque energy)
  - `obs_boxes_12cm.{mp4,gif}` — 12 cm staggered discrete blocks at `vx = 1.5 m/s` (zero falls, out-traverses Factory)
  - `dyn_teleop.{mp4,gif}` — Live dynamic joystick transitions (`X+0.05 -> Y+0.05 -> Yaw+0.05 -> STOP`)

---

## 3. Additional Verification (Blind Off-Grid, `s0..s9` Anti-Fakeout, Unit Tests)

- **Dynamic Joystick Benchmark (`eval/eval_dynamic_joystick.py`, 11/11 PASS)**: `0/11` falls, `0` NaNs, all 6 single-axis `0 -> ±0.05` startup tests PASS smooth & moving (`max |wz(s0..s1)| = 0.0562 <= 0.075`, 250ms peak `0.0834 <= 0.085`).
- **Blind 19-Case Off-Grid / Diagonal / Compound-DR (`0/19` falls)**: strictly monotonic across unseen `±0.04 / ±0.06 / ±0.12`, clean diagonals (`±2.17 deg`), compound unseen DR (`y+0.06 -> +0.0710` with `+0.25 deg` yaw, `w+0.06 -> +0.0494`).
- **Blind `s0..s9` Per-Second Anti-Fakeout**: sustained smooth motion every single second (`yaw+0.05`: `s0=+0.048 .. s9=+0.047`; `yaw-0.05`: `s0=-0.044 .. s9=-0.058`; `y-0.05`: `s0=-0.057, s1..s9=-0.050`).
- **Code Hygiene & Unit Tests**: `36/36` tests PASS (`test_s10_bounty1` `15/15`, `test_distill` `8/8`, `test_nullspace_polish` `4/4`, `test_es_refine` `5/5`, `test_dagger_pd_shave` `4/4`); `repos/sdk_deploy` and `repos/rl_training` untouched (`git apply --check` `rc=0`).

## 4. Reproduce in 1 Command

```bash
# Full 81-scenario 1000 Hz MuJoCo Sim2Sim & Sim2Real evaluation
python eval/eval_s10_mujoco.py --policy bounty1_s10/policy.onnx --baseline eval/factory_baseline.json

# 11-scenario Dynamic Joystick & Startup Overshoot evaluation
python eval/eval_dynamic_joystick.py --policy bounty1_s10/policy.onnx --label V2

# 3-panel side-by-side comparison videos & GIFs (Factory vs V1 vs V2)
python eval/render_comparison_videos.py \
  --policies "Factory=FACTORY" "V1=release/s10_bounty1/policy.onnx" "V2=bounty1_s10/policy.onnx" \
  --clips low_yaw_m005 low_y_p005 low_x_stiction obs_boxes_12cm dyn_teleop \
  --out-dir bounty1_s10/videos --gif
```
