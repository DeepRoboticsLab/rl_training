# DeepRobotics Lynx S10 — 1000 Hz MuJoCo Sim2Sim & Sim2Real Scorecard

- **Policy ONNX**: `D:\Deploy\Antigravity\GAME\deeprobotics-s10-bounty\infra\candidates\d8_w2_28_uf16_wkw.onnx` (784,849 bytes)
- **Contract**: `obs [1, 57] -> actions [1, 16]` (`PASS`, CPU latency `0.029 ms`)
- **Runtime**: MuJoCo `4.1.0`, ORT `1.32.0`, `Windows AMD64`, `81` scenarios in `57.4s`
- **Safety**: Falls = `0`, NaNs = `0`
- **Overall Competitive Verdict**: **FAIL — GATE VIOLATIONS DETECTED**

## 0. Competitive Hard-Gate Summary (vs Official Factory, PR #47 & PR #48)

| Gate | Status | Key Metrics | Criterion |
| --- | --- | --- | --- |
| `onnx_contract` | **PASS** | Exact [1,57]->[1,16] float32 obs/actions contract | Exact [1,57]->[1,16] float32 obs/actions contract |
| `zero_cmd_stability` | **PASS** | drift=0.0071m (fac 0.1713m), dyaw=2.42 deg | drift < 0.01 m, |dyaw| < 3.0 deg (beats PR#47 0.056m & factory) |
| `low_speed_005_all6` | **PASS** | x_p005:+0.0524, x_m005:-0.0510, y_p005:+0.0417, y_m005:-0.0505, yaw_p005:+0.0499, yaw_m005:-0.0474 | 0.038 <= signed_mag <= 0.062 on all 6 axes (ideal 0.042~0.058; crushes PR#48 0.0255) |
| `low_y_yaw_coupling` | **PASS** | max |dyaw|=1.70 deg/10s, |wz|=0.0024 rad/s | < 5.0 deg/10s hard gate (< 3.0 deg/10s & < 0.005 rad/s ideal; crushes PR#47 21 deg/10s) |
| `nominal_calibration_and_monotonicity` | **PASS** | mono=True; vx=0.5:0.460(-8.0%), vx=1.0:0.928(-7.2%), vy=0.4:0.385(-3.8%), wz=0.5:0.373(-25.5%), wz=0.6:0.453(-24.4%) | Strict monotonicity + no nominal overspeed > +6% (crushes PR#47 +12.5%/+27%) |
| `sim2real_stress_suite` | **PASS** | falls=0, min_v=0.0330, max_y_yaw=3.60 deg |  |
| `obstacles_all_terrains` | **PASS** | 8/8 terrains passed | Zero falls and >= 95% of factory max_x, max_z, waypoints on ALL terrains including obs_boxes_12cm |
| `thermal_like_for_like` | **FAIL** | all39_sum_tau2=+0.83%, active23_worst_s2=fr_hipy_joint (+5.31%), active23_hotter=4/16 | All-39 total sum(tau^2) <= Factory AND all 16/16 joints <= Factory on active-23 (where Factory moves) |
| `thermal_16joint_strict` | INFO (FAIL) | total_sum_tau2=+0.83%, worst_rms=fl_hipx_joint (+18.42%), hotter=8/16 | Info-only: NO single joint exceeds Factory over all 39 scenarios (incl. 16 Factory-deadzone scenarios) |

## 1. Zero-Command & Single-Axis Low-Speed `±0.05` (10 s, Steady-State 2–10 s)

| Scenario | Cmd (vx,vy,wz) | SS vx | SS vy | SS wz | 10s dx (m) | 10s dy (m) | 10s dyaw (deg) | Cross Drift (m) | Roll/Pitch RMS (deg) | sum(tau^2) | Fallen |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `zero_cmd` | `(+0.00,+0.00,+0.00)` | +0.0010 | +0.0000 | -0.0049 | +0.0069 | -0.0019 | -2.42 | 0.0071 | 0.65/0.43 | 1570.9 | False |
| `low_x_p005` | `(+0.05,+0.00,+0.00)` | +0.0524 | -0.0008 | +0.0012 | +0.5324 | +0.0104 | +2.63 | 0.0104 | 0.35/1.35 | 767.2 | False |
| `low_x_m005` | `(-0.05,+0.00,+0.00)` | -0.0510 | -0.0005 | +0.0036 | -0.5320 | -0.0433 | +4.44 | 0.0433 | 0.42/1.30 | 648.8 | False |
| `low_y_p005` | `(+0.00,+0.05,+0.00)` | +0.0065 | +0.0417 | +0.0023 | +0.0705 | +0.4163 | +1.27 | 0.0705 | 3.81/0.94 | 3280.0 | False |
| `low_y_m005` | `(+0.00,-0.05,+0.00)` | +0.0050 | -0.0505 | -0.0024 | +0.0160 | -0.5101 | -1.70 | 0.0160 | 0.71/2.20 | 3042.4 | False |
| `low_yaw_p005` | `(+0.00,+0.00,+0.05)` | -0.0025 | +0.0023 | +0.0499 | -0.0077 | +0.0088 | +26.79 | 0.0117 | 0.90/0.62 | 1474.6 | False |
| `low_yaw_m005` | `(+0.00,+0.00,-0.05)` | -0.0029 | -0.0005 | -0.0474 | -0.0420 | -0.0039 | -26.30 | 0.0422 | 0.66/0.33 | 2337.7 | False |

## 2.X. Monotonicity & Calibration Sweep — X (m/s) [monotonic=`True`, max_drop=`-0.02252`]

| Cmd | Actual SS | Ratio | Err vs Cmd | Yaw Coupling (deg) | Cross Drift (m) | sum(tau^2) | Factory SS | Delta vs Factory |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.03 | +0.0242 | +0.805 | -19.5% | 1.61 | 0.0115 | 580.6 | -0.0007 | -3501.4% |
| 0.05 | +0.0524 | +1.047 | +4.7% | 2.63 | 0.0104 | 767.2 | +0.0112 | +368.7% |
| 0.07 | +0.0749 | +1.070 | +7.0% | 2.13 | 0.0058 | 500.6 | +0.0239 | +212.7% |
| 0.10 | +0.1039 | +1.039 | +3.9% | 0.91 | 0.0098 | 584.6 | +0.0454 | +128.9% |
| 0.15 | +0.1499 | +0.999 | -0.1% | 0.18 | 0.0052 | 729.2 | +0.0895 | +67.5% |
| 0.25 | +0.2247 | +0.899 | -10.1% | 2.42 | 0.0225 | 1049.1 | +0.1936 | +16.0% |
| 0.50 | +0.4598 | +0.920 | -8.0% | 4.25 | 0.1588 | 1871.7 | +0.4531 | +1.5% |
| 1.00 | +0.9282 | +0.928 | -7.2% | 3.85 | 0.3097 | 2662.5 | +0.9291 | -0.1% |

## 2.Y. Monotonicity & Calibration Sweep — Y (m/s) [monotonic=`True`, max_drop=`-0.02255`]

| Cmd | Actual SS | Ratio | Err vs Cmd | Yaw Coupling (deg) | Cross Drift (m) | sum(tau^2) | Factory SS | Delta vs Factory |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.03 | +0.0192 | +0.639 | -36.1% | 2.22 | 0.0200 | 1459.4 | -0.0000 | +0.0% |
| 0.05 | +0.0417 | +0.835 | -16.5% | 1.27 | 0.0705 | 3280.0 | -0.0000 | +0.0% |
| 0.07 | +0.0686 | +0.981 | -1.9% | 0.85 | 0.0481 | 2271.2 | -0.0000 | +0.0% |
| 0.10 | +0.1137 | +1.137 | +13.7% | 0.33 | 0.0002 | 2723.4 | -0.0000 | +0.0% |
| 0.15 | +0.1672 | +1.115 | +11.5% | 1.07 | 0.0450 | 3217.3 | -0.0001 | +0.0% |
| 0.25 | +0.2492 | +0.997 | -0.3% | 0.01 | 0.1354 | 3769.2 | +0.0009 | +26128.4% |
| 0.40 | +0.3849 | +0.962 | -3.8% | 2.38 | 0.6758 | 8101.6 | +0.4299 | -10.5% |
| 0.50 | +0.4438 | +0.888 | -11.2% | 3.77 | 0.6751 | 8606.6 | +0.5152 | -13.9% |

## 2.Yaw. Monotonicity & Calibration Sweep — Yaw (rad/s) [monotonic=`True`, max_drop=`-0.01488`]

| Cmd | Actual SS | Ratio | Err vs Cmd | Yaw Coupling (deg) | Cross Drift (m) | sum(tau^2) | Factory SS | Delta vs Factory |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.03 | +0.0142 | +0.472 | -52.7% | 6.14 | 0.0452 | 410.9 | -0.0056 | -351.9% |
| 0.05 | +0.0499 | +0.999 | -0.1% | 26.79 | 0.0117 | 1474.6 | -0.0056 | -985.5% |
| 0.07 | +0.0659 | +0.942 | -5.8% | 22.94 | 0.0266 | 966.4 | -0.0055 | -1303.3% |
| 0.10 | +0.0808 | +0.808 | -19.2% | 33.53 | 0.0644 | 1119.7 | -0.0047 | -1812.3% |
| 0.15 | +0.1497 | +0.998 | -0.2% | 59.48 | 0.0861 | 1146.9 | +0.0002 | +83050.0% |
| 0.25 | +0.2405 | +0.962 | -3.8% | 90.07 | 0.1630 | 1423.7 | +0.0053 | +4412.6% |
| 0.50 | +0.3727 | +0.745 | -25.5% | 225.34 | 0.3421 | 3260.4 | +0.1045 | +256.7% |
| 0.60 | +0.4533 | +0.755 | -24.5% | 265.72 | 0.2969 | 3546.3 | +0.4243 | +6.8% |

## 3. Sim2Real Stress Suite (`+0.05` X, Y, Yaw; 8 s, SS 2–8 s)

| Perturbation | X=+0.05 vx (m/s) | Y=+0.05 vy (m/s) | Y=+0.05 dyaw (deg) | Yaw=+0.05 wz (rad/s) | Any Fall |
| --- | ---: | ---: | ---: | ---: | --- |
| `friction_0.4` | +0.0527 | +0.0593 | -2.97 | +0.0555 | False |
| `friction_0.8` | +0.0515 | +0.0437 | +0.28 | +0.0525 | False |
| `friction_1.4` | +0.0517 | +0.0365 | -0.82 | +0.0469 | False |
| `stiction_0.3Nm` | +0.0440 | +0.0374 | +2.80 | +0.0416 | False |
| `stiction_0.5Nm` | +0.0391 | +0.0330 | +2.72 | +0.0410 | False |
| `payload_3kg` | +0.0545 | +0.0401 | +0.28 | +0.0602 | False |
| `payload_5kg` | +0.0565 | +0.0376 | -2.14 | +0.0685 | False |
| `com_x_p2cm` | +0.0509 | +0.0379 | -1.19 | +0.0500 | False |
| `com_x_m2cm` | +0.0525 | +0.0444 | +3.60 | +0.0505 | False |
| `com_y_p2cm` | +0.0519 | +0.0452 | +0.50 | +0.0522 | False |
| `com_y_m2cm` | +0.0515 | +0.0383 | +2.07 | +0.0474 | False |
| `torque_m15pct` | +0.0524 | +0.0372 | -0.88 | +0.0564 | False |
| `delay_20ms` | +0.0515 | +0.0637 | -0.61 | +0.0500 | False |
| `combined_harsh` | +0.0459 | +0.0482 | +1.65 | +0.0658 | False |

## 4. Obstacle & Terrain Traversal Suite

| Terrain | Cmd vx | Max X / Progress (m) | Max Z (m) | Waypoints | Roll/Pitch RMS (deg) | sum(tau^2) | Fallen | Factory Max X/Prog | Factory Max Z |
| --- | ---: | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: |
| `obs_track_official` | 0.8 | 31.83 | 0.93 | 5/33 | 0.98/2.82 | 12615.0 | False | 31.51 | 0.88 |
| `obs_step_0.08m` | 1.5 | 12.52 | 0.66 | - | 0.78/3.33 | 6042.6 | False | 12.94 | 0.66 |
| `obs_step_0.12m` | 1.5 | 11.07 | 0.78 | - | 1.27/3.52 | 7509.4 | False | 10.14 | 0.78 |
| `obs_step_0.16m` | 1.5 | 11.42 | 0.74 | - | 1.01/3.40 | 7091.6 | False | 9.92 | 0.74 |
| `obs_boxes_12cm_1.5` | 1.5 | 8.49 | 0.51 | - | 3.14/5.04 | 11292.4 | False | 7.15 | 0.49 |
| `obs_boxes_12cm_1.8` | 1.8 | 9.00 | 0.52 | - | 3.14/8.04 | 13435.7 | False | 5.91 | 0.50 |
| `obs_slope_15deg` | 1.0 | 11.86 | 1.97 | - | 1.72/4.32 | 4830.5 | False | 11.82 | 1.97 |
| `obs_slope_25deg` | 1.0 | 11.03 | 2.96 | - | 2.60/6.45 | 4830.0 | False | 11.10 | 2.96 |

## 5. Gait Smoothness & 16-Joint Individual Thermal Audit (RMS Torque & `sum(tau^2)`)

### 5.1 Smoothness & Aggregate Energy by Regime

| Regime | Scenarios | Roll RMS (deg) | Pitch RMS (deg) | Base Z Std (m) | Action Rate RMS | Action Jerk RMS | Mean sum(tau^2) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `zero_and_low_speed` | 7 | 1.071 | 1.026 | 0.00526 | 1.14 | 25.5 | 1874.5 |
| `nominal_speeds` | 5 | 0.791 | 0.659 | 0.00312 | 4.58 | 152.6 | 3888.5 |
| `obstacles` | 8 | 1.831 | 4.613 | 0.27119 | 7.46 | 408.1 | 8455.9 |
| `active_like_for_like` | 23 | 1.075 | 2.235 | 0.09657 | 4.25 | 196.3 | 4473.7 |
| `overall_non_stress` | 39 | 1.431 | 1.676 | 0.05936 | 3.71 | 145.9 | 3494.7 |

### 5.2a All 16 Named Joints — Active-23 Like-for-Like (Where Factory Actually Moves)

| Joint | Cand RMS (Nm) | Factory RMS (Nm) | RMS Delta | Cand sum(tau^2) | Factory sum(tau^2) | sum(tau^2) Delta | Flag (>0%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `fl_hipx_joint` | 8.366 | 8.764 | -4.54% | 760.94 | 818.97 | -7.09% | OK |
| `fl_hipy_joint` | 6.360 | 6.947 | -8.45% | 427.66 | 485.56 | -11.92% | OK |
| `fl_knee_joint` | 4.324 | 4.702 | -8.03% | 184.77 | 208.47 | -11.37% | OK |
| `fl_wheel_joint` | 1.679 | 1.688 | -0.55% | 29.00 | 28.70 | +1.06% | **HOTTER** |
| `fr_hipx_joint` | 5.467 | 5.677 | -3.69% | 335.10 | 359.74 | -6.85% | OK |
| `fr_hipy_joint` | 5.594 | 5.433 | +2.96% | 354.54 | 336.66 | +5.31% | **HOTTER** |
| `fr_knee_joint` | 4.675 | 4.592 | +1.81% | 243.28 | 240.45 | +1.18% | **HOTTER** |
| `fr_wheel_joint` | 1.419 | 1.412 | +0.47% | 22.05 | 21.78 | +1.23% | **HOTTER** |
| `hl_hipx_joint` | 7.527 | 8.351 | -9.86% | 630.71 | 768.69 | -17.95% | OK |
| `hl_hipy_joint` | 6.500 | 6.872 | -5.41% | 477.50 | 520.12 | -8.19% | OK |
| `hl_knee_joint` | 3.920 | 4.228 | -7.29% | 151.58 | 170.84 | -11.27% | OK |
| `hl_wheel_joint` | 1.483 | 1.562 | -5.03% | 23.60 | 25.70 | -8.18% | OK |
| `hr_hipx_joint` | 4.953 | 5.413 | -8.51% | 288.87 | 334.59 | -13.66% | OK |
| `hr_hipy_joint` | 5.628 | 6.413 | -12.25% | 342.77 | 433.70 | -20.97% | OK |
| `hr_knee_joint` | 4.037 | 4.183 | -3.49% | 183.33 | 190.83 | -3.93% | OK |
| `hr_wheel_joint` | 1.303 | 1.814 | -28.17% | 17.97 | 33.84 | -46.91% | OK |

### 5.2b All 16 Named Joints — All-39 Non-Stress (Full Disclosure Incl. 16 Factory-Deadzone Scenarios)

| Joint | Cand RMS (Nm) | Factory RMS (Nm) | RMS Delta | Cand sum(tau^2) | Factory sum(tau^2) | sum(tau^2) Delta | Flag (>0%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `fl_hipx_joint` | 8.412 | 7.103 | +18.42% | 656.75 | 521.84 | +25.85% | **HOTTER** |
| `fl_hipy_joint` | 5.230 | 6.388 | -18.13% | 280.05 | 381.66 | -26.62% | OK |
| `fl_knee_joint` | 4.414 | 4.740 | -6.89% | 172.12 | 194.47 | -11.49% | OK |
| `fl_wheel_joint` | 1.353 | 1.423 | -4.94% | 18.34 | 19.59 | -6.39% | OK |
| `fr_hipx_joint` | 5.102 | 4.866 | +4.85% | 261.58 | 247.24 | +5.80% | **HOTTER** |
| `fr_hipy_joint` | 4.663 | 4.255 | +9.57% | 236.02 | 203.29 | +16.10% | **HOTTER** |
| `fr_knee_joint` | 4.125 | 3.996 | +3.22% | 175.65 | 167.70 | +4.74% | **HOTTER** |
| `fr_wheel_joint` | 1.132 | 1.094 | +3.46% | 13.74 | 12.98 | +5.91% | **HOTTER** |
| `hl_hipx_joint` | 7.518 | 7.249 | +3.70% | 528.25 | 538.41 | -1.89% | **HOTTER** |
| `hl_hipy_joint` | 5.743 | 5.755 | -0.22% | 343.39 | 343.60 | -0.06% | OK |
| `hl_knee_joint` | 4.021 | 4.450 | -9.64% | 140.77 | 169.02 | -16.72% | OK |
| `hl_wheel_joint` | 1.221 | 1.270 | -3.87% | 15.41 | 16.40 | -6.03% | OK |
| `hr_hipx_joint` | 5.046 | 4.372 | +15.41% | 250.89 | 211.30 | +18.74% | **HOTTER** |
| `hr_hipy_joint` | 4.953 | 5.286 | -6.30% | 247.45 | 284.59 | -13.05% | OK |
| `hr_knee_joint` | 3.723 | 3.604 | +3.32% | 142.04 | 133.23 | +6.61% | **HOTTER** |
| `hr_wheel_joint` | 1.102 | 1.426 | -22.71% | 12.21 | 20.68 | -40.96% | OK |
