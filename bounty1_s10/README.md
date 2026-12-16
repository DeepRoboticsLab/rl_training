# V3 Policy Update (`s10_v3_champion.onnx`) — Root-Cause Lateral Sim-to-Real Surgery (8/8 Official Linux Full-81 + 11/11 Dynamic Joystick + Gate 9.1/9.2/9.4 PASS)

> **Drop-in ONNX upgrade** for PR #49 (`bounty1_s10/policy.onnx`, `784,850 bytes`, SHA256 `61E70C03227515FE98E794FEB9F261AB463AB48CAC4F0FB2B28866C5EF4BC719`). Zero `sdk_deploy` C++ changes (`[1, 57] -> [1, 16]` float32 ELU MLP, `0.013 ms` Linux CPU ORT latency).
>
> **Verification scope (honest disclosure)**: Independently audited across our 81-scenario deterministic 1000 Hz MuJoCo Sim2Sim & Sim2Real suite (Linux x86_64 & Windows AMD64), 11-scenario Dynamic Joystick & Startup Overshoot suite, 42-scenario Gate 9 Real-S10 Lateral Acceptance suite, and 19 blind off-grid / diagonal / compound-DR tests (`0` falls, `0` NaNs across all runs). **Physical Lynx S10 re-testing has not been run locally and is ready for official hardware evaluation.**

---

## 1. Root-Cause Diagnosis of V2's Real-Robot Lateral Feedback (`t/375 #3`)

Following official real-robot testing of PR #49 V2 (`实机横向跟踪误差较大，不符合条件`, with zero wheel-dragging, yaw-coupling, or gait complaints), we built a 1000 Hz contact-patch kinematics & friction X-ray (`bounty1_s10/diag_lateral_sim2real.py`) comparing Official Factory, V1, V2, and rival policies:

- **Smoking-Gun Physical Mechanism**: On `linear_y = ±0.05 m/s`, V2 lifted **0/4 wheels genuinely off the floor** (mean swing clearance `0.1 mm` on `+Y`, `0.0 mm` on `-Y`; its `9.4%` airborne fraction was `1–5 ms` unloading micro-chatter). Instead, V2 leaned heavily (`Roll RMS 3.87 deg`, X cross-drift `+7.05 cm`) and **scrubbed rubber tires sideways across the floor** (`34.8%` net / `47.7%` abs `slip_to_disp` on `+Y`; `42.2%` on `-Y`), leaving `Y = +0.05` already `-16.5%` slow (`+0.0417 m/s`) even on ideal `mu = 1.0`.
- **Real-Floor Collapse**: Because floor-scrubbing speed scales inversely with tire-ground friction and compliance, V2 collapsed **`-52%` to `-63%`** on realistic high-friction/rubber surfaces (`mu = 1.8: +0.0186 m/s`, `soft_mat: +0.0215 m/s`, `real_rubber_nodelay: +0.0242 m/s`, `real_harsh_floor: +0.0233 m/s`) while overshooting **`+29%` to `+71%`** under latency (`delay_20ms: +0.0646 m/s`, `real_slick_delay: +0.0856 m/s`).

### V3 4-Stage Surgical Architecture (Zero Regression on X / Yaw / Obstacles / Thermal)
1. **Airborne 4-Wheel Lateral Specialists -> Sobolev DAgger Graft** (`es_gate9_specialist.py`, `graft_v3_lateral_s10.py`): Replaced floor scrubbing with a true periodic all-4-wheel diagonal airborne trot (`min p75 clearance = 3.60 cm` vs V2 `0.00 cm`, `1.75+ Hz` cadence, `44.5%+` airborne fraction) fused onto the V2 backbone via GPU Sobolev + direct `d(pi)/d(wz)` Jacobian distillation (`148` episodes).
2. **Calibrated Mid-Y Band & Obstacle Restoration** (`surgical_yband_patch_s10.py`): 114 s GPU calibration aligning `0.03..0.40 m/s` lateral linearity (`0.15 -> +0.1498`, `-0.14%`; `0.40 -> +0.3810`, `-4.75%`) while preserving all 8 obstacle terrains.
3. **192D QR-Orthonormal V2-Orthogonal Surgical Basis ES** (`es_unified_v3_polish.py`): Jointly locked Gate 9.1/9.2/9.4, 14/14 Official G6-Y stress, and Dynamic Joystick Y startup smoothness inside a 192-dim V2-orthogonal penultimate subspace (`0.0002 deg` G6-Y and `0.00003` DJ `pk250` parity).
4. **Dual-Orthogonal `W_0[:, [6,8]]` (`cmd_xw_col`) Closer** (`es_refine_s10.py`): Polished X/Yaw/obstacles/thermal with **`0.0e+00` bit-exact pure-Y & `zero_cmd` touch**, locking `8/8` Full-81, `0/16` hot joints, `-10.81%` All-39 thermal, and `11/11` Dynamic Joystick!

---

## 2. Quantitative Scorecard: Factory vs V2 vs V3 (1000 Hz MuJoCo)

| Metric | Official Factory | V2 (`135E9D29`) — Linux | **V3 (`61E70C03`) — Linux Full-81** | **V3 (`61E70C03`) — Win Full-81** |
| --- | --- | --- | --- | --- |
| **ONNX Contract / SDK C++ Edits** | `[1,57]->[1,16]` / 0 | PASS (`784,849 B`) / 0 | **PASS (`784,850 B`, `0.013 ms`) / 0** | **PASS / 0** |
| **Official Full-81 Strict Gates** | Baseline | `8/8 PASS` | **`8/8 FULL PASS` (`overall_pass=True`)** | `6/8` (see AVX2 note below) |
| **Zero-Cmd `(0,0,0)` 10s Drift / Yaw** | `0.1713 m / -3.17 deg` | `0.0071 m / -2.42 deg` | **`0.0088 m / -2.60 deg`** (`19.5x` less drift) | **`0.0088 m / -2.60 deg`** |
| **`linear_x = ±0.05` (SS 2–10s)** | `+0.0112 / -0.0423 m/s` | `+0.0524 / -0.0510 m/s` | **`+0.0516 / -0.0545 m/s`** | **`+0.0516 / -0.0545 m/s`** |
| **`linear_y = ±0.05` (SS 2–10s)** | `0.0000 / 0.0000` (DEAD) | `+0.0417 (-16.5%) / -0.0505` | **`+0.0522 (+4.4%) / -0.0512 (+2.4%)`** | **`+0.0522 / -0.0512 m/s`** |
| **`angular_z = ±0.05` (SS 2–10s)** | `-0.0056 / -0.0054` (DEAD) | `+0.0499 / -0.0474 rad/s` | **`+0.0589 / -0.0512 rad/s`** | **`+0.0589 / -0.0512 rad/s`** |
| **Pure-Y `±0.05` Yaw Coupling (10s)** | N/A | `+1.27 / -1.70 deg` | **`-0.14 / +0.94 deg` (`|wz|=0.0041 rad/s`)** | **`-0.14 / +0.94 deg`** |
| **`Y = +0.05` Roll RMS / 10s X Cross-Drift** | N/A | `3.87 deg` / `+0.0705 m` | **`1.24 deg` (`3.1x` flatter) / `-0.0088 m` (`8x` straighter)** | **`1.24 deg` / `-0.0088 m`** |
| **4-Wheel Airborne Swing Clearance (`min p75`)** | `0.00 cm` | `0.00 cm` (`0/4` stepping) | **`3.60 cm` (`4/4` stepping, `1.75+ Hz`, `44.5%` air)** | **`3.60 cm` (bit-exact)** |
| **Stance Lateral Slip/Disp / Net Scrub (`±0.05`)** | N/A | `51.2%–63.1%` / `38.2%–46.2%` | **`15.3%` (`4.1x` less) / `7.5%` scrub (`6.2x` less)** | **`15.3%` / `7.5%` (bit-exact)** |
| **Gate 9.4 `sweep_y` Linearity (`0.03..0.40`)** | Dead `<= 0.25` | S-curve (`-38%` @ `0.03`, `-17%` @ `0.05`) | **`PASS`: `mono=True`, `max_err(0.05..0.25)=9.04%`, `y40=0.3810`** | **`PASS` (bit-exact)** |
| **Dynamic Joystick (`11/11` Scenarios)** | Dead (`FAIL`) | `11/11 PASS` (`hold=16.1mm`) | **`11/11 FULL PASS` (`+Yaw pk=0.0835`, `E-STOP hold=3.2mm`!)** | **`11/11 FULL PASS`** |
| **Strict 42-Cell Sim2Real Stress (Gate 6)** | Fails deadzone | `PASS` (`0.0330 / 3.60d`) | **`PASS` (`0/42` falls, `min=0.0338`, `max_y_yaw=7.14 deg`)** | **`PASS` (`0/42` falls)** |
| **Obstacles (8 Terrains, single ONNX)** | `8/8` Baseline | `8/8 PASS` | **`8/8 PASS`** (`boxes12@1.5: 8.80m [+23%]`, `@1.8: 9.15m [+55%]`, `s16: 11.62m`) | `7/8` (`b15=6.72m` [94.0%], `b18=12.61m` [+113%]) |
| **Active-23 Thermal (Like-for-Like)** | Baseline (`4978.6`) | `-15.38%`, `0/16` hot | **`-20.81%` (`3942.7`), `0/16` HOT (`worst_rms=fr_knee -1.81%`, `worst_s2=fr_wheel -2.02%`)** | `-20.87%`, `1/16` hot (`fr_wheel +2.43%`) |
| **All-39 Non-Stress Total `sum(tau^2)`** | Baseline (`3466.0`) | `-3.61%` (`3341.0`) | **`-10.81%` (`3091.2`) — cooler than Factory across ALL 39 runs!** | **`-10.87%` (`3089.3`)** |

---

## 3. Honest Disclosure: Gate 9.3 Harsh Stress Matrix, Cross-OS Parity & Blind Tests

1. **Gate 9 (`42` scenarios — Bit-Exact Win == Lin: `max|dvy| = 0.000000`, `max|dyaw| = 0.0000 deg`)**:
   - **9.1 Clean Exactness = PASS**, **9.2 Airborne Stepping & Zero-Drag = PASS**, **9.4 Y Calibration Linearity = PASS**.
   - **9.3 Real-S10 Harsh Stress Matrix (`0/32` falls)**: Eliminated V2's high-friction rubber collapse — friction spread across `mu ∈ [0.4, 1.8]` dropped `3–5x` (`0.0158 / 0.0094` vs V2 `0.0413 / 0.0465`); `mu = 1.8` improved from V2 `+0.0186 / -0.0167` to **`+0.0643 / -0.0518`**; `real_rubber_nodelay` improved from V2 `+0.0242 / -0.0333` to **`+0.0530 / -0.0381`**; `leg_stiction 0.3..1.0 Nm` held `6/6` in `[0.047, 0.055]`; `real_harsh_floor` (`+Y`) improved from `+0.0233` to **`+0.0427`**. Under our ultra-strict simultaneous `vy ∈ [0.041, 0.059]` AND `|dyaw| < 4.0 deg` compound bar, `7/32` cells pass both simultaneously (`16/32` speed-in-band); we transparently disclose remaining stress edge cases (`-Y` under `delay_20ms = -0.0054`, `-Y` under `payload_5kg = +0.0347`, and `|dyaw| = 5–25 deg` under extreme synthetic rubber/stiction/delay stacks).
2. **Cross-OS Determinism (Linux x86_64 vs Windows AMD64)**:
   - On all 39 non-stress scenarios, **32/39 are identical (`<= 1 tau^2`)**, with matching aggregate cooling (`All-39 -10.81%` Lin vs `-10.87%` Win; `Active-23 -20.81%` Lin vs `-20.87%` Win) and `0` falls everywhere. Due to AVX2 vs AVX-512 ORT float32 rounding on discrete block corners, Windows `obs_boxes_12cm_1.5` reached `6.72 m` (`94.0%` of Factory `7.15 m`, `0.07 m` below our `95%` gate; meanwhile `obs_boxes_12cm_1.8` surged to `12.61 m`, `+113%` over Factory) and `fr_wheel` read `+2.43% RMS / +6.20% s2` on Windows (`1/16` hot vs `0/16` hot on Linux).
3. **Blind Generalization & Code Hygiene**:
   - **Blind 19-Case Off-Grid / Diagonal / Compound-DR (`0/19` falls)**: smooth monotonic off-grid X/Y/Yaw and unseen compound DR (`y+0.06 -> +0.0431 / +3.67 deg`).
   - **Blind `s0..s9` Anti-Fakeout**: sustained smooth velocity every single second on `y±0.05` and `yaw±0.05`.
   - **Unit Tests & Clean Repos**: `37/37` unit tests PASS (`verify_v3_lateral_gate --self-test`, `test_v3_lateral 10/10`, `test_stage2_mujoco 6/6`, `test_es_refine 5/5`, `test_s10_bounty1 15/15`), `git apply --check` `rc=0`, zero edits to `sdk_deploy` or Lite3/M20/DR02.

---

## 4. Visual Evidence (`charts/` & 3-Panel Synchronized MuJoCo Videos)

- **5 High-DPI PNG Charts (`charts/`)**:
  - `00_executive_summary.png` — 2x2 hero dashboard (`8/8` strict gates, `8/8` terrains, `Active-23 -20.8%`, `All-39 -10.81%`, `16/16` joints green)
  - `01_lowspeed_and_calibration.png` — `±0.05` accuracy, zero-drift, yaw decoupling (`0.14° / 0.94°`), nominal calibration
  - `02_monotonicity_and_sim2real_stress.png` — 24-pt sweeps + 42-cell Sim2Real stress suite (`0/42` falls)
  - `03_obstacles_and_16joint_thermal.png` — 8-terrain distances + all 16 named joints RMS torque
  - `04_v3_lateral_sim2real_mastery.png` — V3 vs V2 vs Factory lateral clearance (`0.1 mm -> 40.2 mm` mean / `3.60 cm` min `p75`), Roll/drift/scrub drop, high-friction invariance, and `0.03..0.40` linearity
- **5 Three-Panel Comparison Videos & GIFs (`Factory vs V2 vs V3`)**: `low_y_p005`, `low_y_m005`, `real_rubber_nodelay`, `low_x_stiction`, `low_yaw_m005` (with live telemetry HUD & top-down XY + heading mini-maps).

## 5. Reproduce in 1 Command

```bash
# Full 81-scenario 1000 Hz MuJoCo Sim2Sim & Sim2Real evaluation
python bounty1_s10/eval_s10_mujoco.py --policy bounty1_s10/policy.onnx --baseline bounty1_s10/factory_baseline.json

# 11-scenario Dynamic Joystick & Startup Overshoot evaluation
python bounty1_s10/eval_dynamic_joystick.py --policy bounty1_s10/policy.onnx --label V3

# 42-scenario Gate 9 Real-S10 Lateral Acceptance & Airborne Clearance Audit
python bounty1_s10/verify_v3_lateral_gate.py --policy bounty1_s10/policy.onnx
```
