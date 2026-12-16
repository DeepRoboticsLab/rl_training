# DeepRobotics Lynx S10 — 1000 Hz MuJoCo Sim2Sim & Sim2Real Scorecard

- **Policy ONNX**: `D:\Deploy\Antigravity\GAME\deeprobotics-s10-bounty\infra\v3_champion_cand\policy.onnx` (784,850 bytes)
- **Contract**: `obs [1, 57] -> actions [1, 16]` (`PASS`, CPU latency `0.026 ms`)
- **Runtime**: MuJoCo `4.1.0`, ORT `1.32.0`, `Windows AMD64`, `81` scenarios in `34.2s`
- **Safety**: Falls = `0`, NaNs = `0`
- **Overall Competitive Verdict**: **FAIL — GATE VIOLATIONS DETECTED**

## 0. Competitive Hard-Gate Summary (vs Official Factory, PR #47 & PR #48)

| Gate | Status | Key Metrics | Criterion |
| --- | --- | --- | --- |
| `onnx_contract` | **PASS** | Exact [1,57]->[1,16] float32 obs/actions contract | Exact [1,57]->[1,16] float32 obs/actions contract |
| `zero_cmd_stability` | **PASS** | drift=0.0088m (fac 0.1713m), dyaw=2.60 deg | drift < 0.01 m, |dyaw| < 3.0 deg (beats PR#47 0.056m & factory) |
| `low_speed_005_all6` | **PASS** | x_p005:+0.0516, x_m005:-0.0545, y_p005:+0.0522, y_m005:-0.0512, yaw_p005:+0.0589, yaw_m005:-0.0512 | 0.038 <= signed_mag <= 0.062 on all 6 axes (ideal 0.042~0.058; crushes PR#48 0.0255) |
| `low_y_yaw_coupling` | **PASS** | max |dyaw|=0.94 deg/10s, |wz|=0.0041 rad/s | < 5.0 deg/10s hard gate (< 3.0 deg/10s & < 0.005 rad/s ideal; crushes PR#47 21 deg/10s) |
| `nominal_calibration_and_monotonicity` | **PASS** | mono=True; vx=0.5:0.489(-2.1%), vx=1.0:0.956(-4.4%), vy=0.4:0.381(-4.8%), wz=0.5:0.385(-23.0%), wz=0.6:0.444(-26.1%) | Strict monotonicity + no nominal overspeed > +6% (crushes PR#47 +12.5%/+27%) |
| `sim2real_stress_suite` | **PASS** | falls=0, min_v=0.0338, max_y_yaw=7.14 deg |  |
| `obstacles_all_terrains` | **FAIL** | 7/8 terrains passed | Zero falls and >= 95% of factory max_x, max_z, waypoints on ALL terrains including obs_boxes_12cm |
| `thermal_like_for_like` | **FAIL** | all39_sum_tau2=-10.87%, active23_worst_s2=fr_wheel_joint (+6.20%), active23_hotter=1/16 | All-39 total sum(tau^2) <= Factory AND all 16/16 joints <= Factory on active-23 (where Factory moves) |
| `thermal_16joint_strict` | INFO (FAIL) | total_sum_tau2=-10.87%, worst_rms=fl_hipx_joint (+11.10%), hotter=6/16 | Info-only: NO single joint exceeds Factory over all 39 scenarios (incl. 16 Factory-deadzone scenarios) |

## 1. Zero-Command & Single-Axis Low-Speed `±0.05` (10 s, Steady-State 2–10 s)

| Scenario | Cmd (vx,vy,wz) | SS vx | SS vy | SS wz | 10s dx (m) | 10s dy (m) | 10s dyaw (deg) | Cross Drift (m) | Roll/Pitch RMS (deg) | sum(tau^2) | Fallen |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `zero_cmd` | `(+0.00,+0.00,+0.00)` | -0.0005 | +0.0000 | -0.0053 | -0.0086 | -0.0019 | -2.60 | 0.0088 | 0.66/0.40 | 1596.2 | False |
| `low_x_p005` | `(+0.05,+0.00,+0.00)` | +0.0516 | -0.0008 | +0.0019 | +0.5287 | +0.0115 | +3.13 | 0.0115 | 0.40/1.45 | 749.4 | False |
| `low_x_m005` | `(-0.05,+0.00,+0.00)` | -0.0545 | -0.0010 | +0.0012 | -0.5704 | -0.0316 | +2.55 | 0.0316 | 0.58/0.72 | 697.8 | False |
| `low_y_p005` | `(+0.00,+0.05,+0.00)` | +0.0013 | +0.0522 | +0.0041 | -0.0088 | +0.4931 | -0.14 | 0.0088 | 1.24/1.80 | 2265.9 | False |
| `low_y_m005` | `(+0.00,-0.05,+0.00)` | -0.0031 | -0.0512 | -0.0038 | -0.0036 | -0.4840 | +0.94 | 0.0036 | 1.11/2.31 | 2251.0 | False |
| `low_yaw_p005` | `(+0.00,+0.00,+0.05)` | -0.0030 | +0.0005 | +0.0589 | -0.0242 | -0.0122 | +31.96 | 0.0271 | 0.83/0.56 | 1581.0 | False |
| `low_yaw_m005` | `(+0.00,+0.00,-0.05)` | +0.0011 | -0.0000 | -0.0512 | -0.0046 | -0.0101 | -28.33 | 0.0111 | 0.73/0.36 | 2338.0 | False |

## 2.X. Monotonicity & Calibration Sweep — X (m/s) [monotonic=`True`, max_drop=`-0.0219`]

| Cmd | Actual SS | Ratio | Err vs Cmd | Yaw Coupling (deg) | Cross Drift (m) | sum(tau^2) | Factory SS | Delta vs Factory |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.03 | +0.0240 | +0.800 | -20.0% | 1.90 | 0.0139 | 531.8 | -0.0007 | -3481.7% |
| 0.05 | +0.0516 | +1.032 | +3.2% | 3.13 | 0.0115 | 749.4 | +0.0112 | +362.0% |
| 0.07 | +0.0735 | +1.050 | +5.0% | 1.81 | 0.0080 | 505.0 | +0.0239 | +207.0% |
| 0.10 | +0.1093 | +1.093 | +9.3% | 1.46 | 0.0154 | 546.0 | +0.0454 | +140.8% |
| 0.15 | +0.1550 | +1.033 | +3.3% | 0.83 | 0.0165 | 658.3 | +0.0895 | +73.3% |
| 0.25 | +0.2430 | +0.972 | -2.8% | 0.82 | 0.0024 | 928.3 | +0.1936 | +25.5% |
| 0.50 | +0.4894 | +0.979 | -2.1% | 2.59 | 0.0960 | 1598.9 | +0.4531 | +8.0% |
| 1.00 | +0.9564 | +0.956 | -4.4% | 2.39 | 0.1844 | 1697.5 | +0.9291 | +2.9% |

## 2.Y. Monotonicity & Calibration Sweep — Y (m/s) [monotonic=`True`, max_drop=`-0.01241`]

| Cmd | Actual SS | Ratio | Err vs Cmd | Yaw Coupling (deg) | Cross Drift (m) | sum(tau^2) | Factory SS | Delta vs Factory |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.03 | +0.0330 | +1.099 | +9.9% | 2.05 | 0.0240 | 1405.3 | -0.0000 | +0.0% |
| 0.05 | +0.0522 | +1.044 | +4.4% | 0.14 | 0.0088 | 2265.9 | -0.0000 | +0.0% |
| 0.07 | +0.0646 | +0.923 | -7.7% | 7.71 | 0.0303 | 1337.2 | -0.0000 | +0.0% |
| 0.10 | +0.0960 | +0.960 | -4.0% | 1.73 | 0.0081 | 2570.2 | -0.0000 | +0.0% |
| 0.15 | +0.1496 | +0.997 | -0.3% | 0.86 | 0.0598 | 3022.0 | -0.0001 | +0.0% |
| 0.25 | +0.2446 | +0.979 | -2.1% | 1.10 | 0.1432 | 3709.6 | +0.0009 | +25650.5% |
| 0.40 | +0.3810 | +0.953 | -4.8% | 2.76 | 0.7153 | 7990.3 | +0.4299 | -11.4% |
| 0.50 | +0.4454 | +0.891 | -10.9% | 3.84 | 0.6773 | 8696.1 | +0.5152 | -13.6% |

## 2.Yaw. Monotonicity & Calibration Sweep — Yaw (rad/s) [monotonic=`True`, max_drop=`-0.0121`]

| Cmd | Actual SS | Ratio | Err vs Cmd | Yaw Coupling (deg) | Cross Drift (m) | sum(tau^2) | Factory SS | Delta vs Factory |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.03 | +0.0176 | +0.585 | -41.5% | 6.45 | 0.0443 | 417.9 | -0.0056 | -411.9% |
| 0.05 | +0.0589 | +1.177 | +17.7% | 31.96 | 0.0271 | 1581.0 | -0.0056 | -1143.6% |
| 0.07 | +0.0710 | +1.014 | +1.4% | 27.99 | 0.0340 | 1148.5 | -0.0055 | -1394.9% |
| 0.10 | +0.0879 | +0.879 | -12.1% | 38.12 | 0.0158 | 1230.1 | -0.0047 | -1963.1% |
| 0.15 | +0.1086 | +0.724 | -27.6% | 52.99 | 0.0669 | 1299.4 | +0.0002 | +60211.1% |
| 0.25 | +0.2302 | +0.921 | -7.9% | 87.12 | 0.0928 | 1453.0 | +0.0053 | +4219.3% |
| 0.50 | +0.3851 | +0.770 | -23.0% | 229.22 | 0.2550 | 3177.7 | +0.1045 | +268.6% |
| 0.60 | +0.4436 | +0.739 | -26.1% | 261.26 | 0.2704 | 3595.4 | +0.4243 | +4.6% |

## 3. Sim2Real Stress Suite (`+0.05` X, Y, Yaw; 8 s, SS 2–8 s)

| Perturbation | X=+0.05 vx (m/s) | Y=+0.05 vy (m/s) | Y=+0.05 dyaw (deg) | Yaw=+0.05 wz (rad/s) | Any Fall |
| --- | ---: | ---: | ---: | ---: | --- |
| `friction_0.4` | +0.0509 | +0.0487 | +1.30 | +0.0367 | False |
| `friction_0.8` | +0.0502 | +0.0493 | -3.47 | +0.0639 | False |
| `friction_1.4` | +0.0505 | +0.0578 | -5.74 | +0.0621 | False |
| `stiction_0.3Nm` | +0.0410 | +0.0529 | +5.99 | +0.0474 | False |
| `stiction_0.5Nm` | +0.0355 | +0.0496 | -0.91 | +0.0462 | False |
| `payload_3kg` | +0.0533 | +0.0557 | -6.43 | +0.0671 | False |
| `payload_5kg` | +0.0563 | +0.0912 | -7.14 | +0.0720 | False |
| `com_x_p2cm` | +0.0499 | +0.0535 | -5.09 | +0.0636 | False |
| `com_x_m2cm` | +0.0511 | +0.0518 | -3.41 | +0.0620 | False |
| `com_y_p2cm` | +0.0507 | +0.1368 | +6.31 | +0.0589 | False |
| `com_y_m2cm` | +0.0505 | +0.0738 | +1.62 | +0.0338 | False |
| `torque_m15pct` | +0.0510 | +0.0365 | -5.12 | +0.0384 | False |
| `delay_20ms` | +0.0503 | +0.0780 | -5.56 | +0.0491 | False |
| `combined_harsh` | +0.0425 | +0.0467 | -0.21 | +0.0619 | False |

## 4. Obstacle & Terrain Traversal Suite

| Terrain | Cmd vx | Max X / Progress (m) | Max Z (m) | Waypoints | Roll/Pitch RMS (deg) | sum(tau^2) | Fallen | Factory Max X/Prog | Factory Max Z |
| --- | ---: | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: |
| `obs_track_official` | 0.8 | 31.61 | 0.89 | 5/33 | 1.01/2.23 | 11887.4 | False | 31.51 | 0.88 |
| `obs_step_0.08m` | 1.5 | 12.66 | 0.66 | - | 0.95/3.32 | 4604.2 | False | 12.94 | 0.66 |
| `obs_step_0.12m` | 1.5 | 11.52 | 0.78 | - | 1.16/3.69 | 6547.5 | False | 10.14 | 0.78 |
| `obs_step_0.16m` | 1.5 | 11.64 | 0.74 | - | 1.20/3.86 | 6310.8 | False | 9.92 | 0.74 |
| `obs_boxes_12cm_1.5` | 1.5 | 6.72 | 0.49 | - | 2.27/4.51 | 8900.1 | False | 7.15 | 0.49 |
| `obs_boxes_12cm_1.8` | 1.8 | 12.61 | 0.51 | - | 2.91/4.16 | 10535.9 | False | 5.91 | 0.50 |
| `obs_slope_15deg` | 1.0 | 11.79 | 1.97 | - | 1.21/4.54 | 3921.3 | False | 11.82 | 1.97 |
| `obs_slope_25deg` | 1.0 | 11.27 | 2.96 | - | 1.58/6.12 | 4186.0 | False | 11.10 | 2.96 |

## 5. Gait Smoothness & 16-Joint Individual Thermal Audit (RMS Torque & `sum(tau^2)`)

### 5.1 Smoothness & Aggregate Energy by Regime

| Regime | Scenarios | Roll RMS (deg) | Pitch RMS (deg) | Base Z Std (m) | Action Rate RMS | Action Jerk RMS | Mean sum(tau^2) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `zero_and_low_speed` | 7 | 0.793 | 1.084 | 0.00514 | 2.91 | 73.6 | 1639.9 |
| `nominal_speeds` | 5 | 1.004 | 0.722 | 0.00308 | 4.73 | 154.9 | 3612.0 |
| `obstacles` | 8 | 1.536 | 4.055 | 0.27321 | 7.13 | 415.7 | 7111.6 |
| `active_like_for_like` | 23 | 1.043 | 2.084 | 0.09715 | 4.18 | 199.7 | 3939.6 |
| `overall_non_stress` | 39 | 1.177 | 1.679 | 0.05968 | 4.47 | 169.7 | 3089.4 |

### 5.2a All 16 Named Joints — Active-23 Like-for-Like (Where Factory Actually Moves)

| Joint | Cand RMS (Nm) | Factory RMS (Nm) | RMS Delta | Cand sum(tau^2) | Factory sum(tau^2) | sum(tau^2) Delta | Flag (>0%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `fl_hipx_joint` | 8.102 | 8.764 | -7.55% | 699.96 | 818.97 | -14.53% | OK |
| `fl_hipy_joint` | 5.100 | 6.947 | -26.59% | 271.74 | 485.56 | -44.04% | OK |
| `fl_knee_joint` | 3.938 | 4.702 | -16.24% | 156.39 | 208.47 | -24.98% | OK |
| `fl_wheel_joint` | 1.435 | 1.688 | -14.99% | 21.29 | 28.70 | -25.83% | OK |
| `fr_hipx_joint` | 5.253 | 5.677 | -7.48% | 310.85 | 359.74 | -13.59% | OK |
| `fr_hipy_joint` | 5.315 | 5.433 | -2.18% | 327.17 | 336.66 | -2.82% | OK |
| `fr_knee_joint` | 4.515 | 4.592 | -1.68% | 223.85 | 240.45 | -6.90% | OK |
| `fr_wheel_joint` | 1.447 | 1.412 | +2.43% | 23.13 | 21.78 | +6.20% | **HOTTER** |
| `hl_hipx_joint` | 7.776 | 8.351 | -6.88% | 676.49 | 768.69 | -11.99% | OK |
| `hl_hipy_joint` | 5.760 | 6.872 | -16.18% | 394.40 | 520.12 | -24.17% | OK |
| `hl_knee_joint` | 3.818 | 4.228 | -9.71% | 151.20 | 170.84 | -11.49% | OK |
| `hl_wheel_joint` | 1.350 | 1.562 | -13.57% | 20.10 | 25.70 | -21.81% | OK |
| `hr_hipx_joint` | 4.692 | 5.413 | -13.32% | 258.17 | 334.59 | -22.84% | OK |
| `hr_hipy_joint` | 4.957 | 6.413 | -22.71% | 261.24 | 433.70 | -39.77% | OK |
| `hr_knee_joint` | 3.402 | 4.183 | -18.66% | 129.54 | 190.83 | -32.11% | OK |
| `hr_wheel_joint` | 1.154 | 1.814 | -36.40% | 14.09 | 33.84 | -58.36% | OK |

### 5.2b All 16 Named Joints — All-39 Non-Stress (Full Disclosure Incl. 16 Factory-Deadzone Scenarios)

| Joint | Cand RMS (Nm) | Factory RMS (Nm) | RMS Delta | Cand sum(tau^2) | Factory sum(tau^2) | sum(tau^2) Delta | Flag (>0%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `fl_hipx_joint` | 7.892 | 7.103 | +11.10% | 572.23 | 521.84 | +9.66% | **HOTTER** |
| `fl_hipy_joint` | 4.277 | 6.388 | -33.05% | 183.07 | 381.66 | -52.03% | OK |
| `fl_knee_joint` | 4.193 | 4.740 | -11.54% | 154.64 | 194.47 | -20.48% | OK |
| `fl_wheel_joint` | 1.166 | 1.423 | -18.11% | 13.60 | 19.59 | -30.56% | OK |
| `fr_hipx_joint` | 4.896 | 4.866 | +0.63% | 240.85 | 247.24 | -2.58% | **HOTTER** |
| `fr_hipy_joint` | 4.399 | 4.255 | +3.38% | 213.50 | 203.29 | +5.02% | **HOTTER** |
| `fr_knee_joint` | 3.976 | 3.996 | -0.50% | 160.45 | 167.70 | -4.32% | OK |
| `fr_wheel_joint` | 1.147 | 1.094 | +4.84% | 14.26 | 12.98 | +9.93% | **HOTTER** |
| `hl_hipx_joint` | 7.537 | 7.249 | +3.97% | 544.08 | 538.41 | +1.05% | **HOTTER** |
| `hl_hipy_joint` | 5.267 | 5.755 | -8.48% | 294.34 | 343.60 | -14.34% | OK |
| `hl_knee_joint` | 4.146 | 4.450 | -6.83% | 152.72 | 169.02 | -9.65% | OK |
| `hl_wheel_joint` | 1.147 | 1.270 | -9.68% | 13.69 | 16.40 | -16.49% | OK |
| `hr_hipx_joint` | 4.704 | 4.372 | +7.58% | 216.71 | 211.30 | +2.56% | **HOTTER** |
| `hr_hipy_joint` | 4.473 | 5.286 | -15.38% | 195.48 | 284.59 | -31.31% | OK |
| `hr_knee_joint` | 3.329 | 3.604 | -7.63% | 109.66 | 133.23 | -17.69% | OK |
| `hr_wheel_joint` | 1.013 | 1.426 | -28.95% | 10.12 | 20.68 | -51.07% | OK |
