# S10 low-speed response · 低速响应离线实验

[开源悬赏 1 / challenge](https://developer.deeprobotics.cn/community/t/1-20-000-s10/336)
· [SDK revision](https://github.com/DeepRoboticsLab/sdk_deploy/tree/603206852b92bdc9c7214ce55c9b5b28efe434b5/src/S10_sdk_deploy)

**仅限仿真。** 本目录用同一组模型、策略和静立初态做成对回放。目标是让三个单轴小指令
产生可持续的同向位移。在模型中可以做到，但横移的部分关节负担上升，低速不能越过本实验的
5 mm 台阶，实机步态与温度都还没有验证。没有新的网络权重或训练步骤。

**Simulation only.** This is an isolated CPU experiment. It does not change the training
environment or stock actor. There is no robot transport or live command interface.
A run starts at rest and consists of one fixed command followed by a latched stop.
The profile is not a runtime mode switcher. No continuous drive transitions are implemented.

## Reproduce / 复现

Use a separate Python environment, independent of Isaac Lab. Tested on Windows x64,
CPython 3.12.14, NumPy 2.3.5, MuJoCo 3.3.7, ONNX Runtime 1.23.2.
The example below uses a POSIX shell and an existing Python 3.12 environment. Run it from
this directory. The first three commands obtain dependencies. All replays use local files.
An existing SDK checkout can be used instead. The SDK files are not redistributed.

```sh
python -m pip install -r requirements.txt
git clone https://github.com/DeepRoboticsLab/sdk_deploy.git sdk_deploy
git -C sdk_deploy checkout --detach 603206852b92bdc9c7214ce55c9b5b28efe434b5
export S10_SOURCE="$PWD/sdk_deploy/src/S10_sdk_deploy"
python -m unittest -v test_low_speed test_trial test_terrain test_disturbance
python trial_runner.py --sdk "$S10_SOURCE" --seconds 10 --signed
python trial_runner.py --sdk "$S10_SOURCE" --seconds 10 --signed --raw
python trial_runner.py --sdk "$S10_SOURCE" --seconds 60
python trial_runner.py --sdk "$S10_SOURCE" --seconds 60 --raw
python terrain.py --sdk "$S10_SOURCE"
python disturbance.py --sdk "$S10_SOURCE"
```

In PowerShell, set `$env:S10_SOURCE = (Resolve-Path ./sdk_deploy/src/S10_sdk_deploy).Path`
instead of the export and use `"$env:S10_SOURCE"` after `--sdk`. Expect 20 passing tests.
SDK-dependent tests skip if the variable is unset. The three CLIs print JSON to stdout.
For a smaller check use `terrain.py --sdk ... --group 3` or
`disturbance.py --sdk ... --axis 1` (indices 0, 1, 2 for x, y, yaw).
`model_io.py` checks the XML, 17 STL files and policy.onnx by digest before loading them.
Differences across platforms and numeric libraries are possible.

## What changes / 方法

1. Reconstruct the PD loop in model joint coordinates. Simulate 300 ms settling, 801 stand-up
   samples at 5 ms, then 250 zero-command frames at 20 ms. Keep the last actor history, previous
   PD command and the MuJoCo state. Average 25 stationary load estimates to compensate for
   asymmetry. Reject invalid leverage or total load.
2. The reference runs the shipped ONNX actor at 50 Hz. This is a reconstruction using the
   [actor convention](https://github.com/DeepRoboticsLab/sdk_deploy/blob/603206852b92bdc9c7214ce55c9b5b28efe434b5/src/S10_sdk_deploy/run_policy/s10_policy_runner.hpp),
   not a measurement of the native SDK, controller timing, motor calibration or I/O.
3. The candidate branches only at the start of a trial. Outside a single axis of magnitude
   0.02–0.08 or on failed calibration, it runs the same reference. Otherwise it replaces
   the reference generator for that trial with a 200 Hz profile. Both use a 1 ms PD and physics step.
   The rates differ intentionally. The study compares the two complete configurations.
4. For x, ramp the wheels into rolling with constant leg geometry after entry.
   For y and yaw, move diagonal pairs, change footprint during swing, and shift vertical
   load toward support. Solve for joint angles and compensate wheel speed for leg pitch.
   Estimate lateral velocity from roll rate and leg motion, weighted by knee loading.
   Correct lateral tracking and yaw drift using that estimate and the gyro. Positive yaw
   includes a small forward wheel trim. The fitted gains depend on the model and direction.
5. The candidate only sees the command, joint positions and velocities, gyro, previous PD
   target, stationary offsets and elapsed control ticks. Root pose and contacts are used
   by the evaluator. A stop freezes foot placement after a brief coast and fades out
   the corrections. Each new trial starts from the saved standing state.

## Results / 单轴对照

Each input is 0.05 with the other two components zero. By default it enters the policy directly.
`--raw` additionally applies the SDK multipliers (1.5, 0.5, 0.6), so it tests different targets.
The table uses **mm/s** for x and y, **mrad/s** for yaw. JSON uses SI units, with angles
labelled `_deg` in degrees.

| Input | Axis | Target | Reference 10 s | Profile 10 s | Reference 60 s | Profile 60 s | Worst window 60 s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| direct | x | 50 | 12.435 | 48.726 | 11.44 | 49.688 | 49.877 |
| direct | y | 50 | 0.103 | 49.499 | 0.022 | 49.536 | 38.973 |
| direct | yaw | 50 | -4.929 | 48.098 | -5.542 | 49.671 | 35.593 |
| raw | x | 75 | 28.561 | 73.079 | 27.601 | 74.53 | 74.816 |
| raw | y | 25 | 0.09 | 25.745 | 0.021 | 24.64 | 12.356 |
| raw | yaw | 30 | -5.284 | 28.939 | -5.611 | 29.819 | 16.856 |

- `body_mean` projects each 20 ms translation onto the midpoint heading for that interval.
  `delta` and `min_window` use the initial heading, with yaw unwrapped. `min_window`
  is the least signed average over 0.5 s windows, every 20 ms after the first second.
  Positive values indicate net movement over those windows. Shorter reversals are possible.
- The 60 s direct runs still ended with 17.8 mm of sideways drift on x, 55.9 mm of
  longitudinal drift on y, and 65.7 mm of translation during yaw. During the following
  2 s stop, maximum additional displacement ranged from 3.1 to 9.3 mm for those runs.
- For the negative 10 s direct pulses, profile means were -48.687, -47.938 and -48.072.
  The largest single-joint RMS increases on negative y and yaw were
  1.076 and 0.520 N·m, respectively.

### Loads and smoothness / 不利结果

For the 60 s direct pulses, excluding the stop, each pair is reference → candidate.
The peak is over all joints and 1 ms steps. Power sums the time means of
`abs(torque * joint_speed)`. Rate is the RMS norm of roll and pitch body rates.
The last column counts joints with higher RMS torque out of 16.

| Axis | Peak (N·m) | Power (W) | Rate (rad/s) | Sum of mean square torques (ratio) | Higher RMS |
| --- | ---: | ---: | ---: | ---: | ---: |
| x | 7.758 → 7.733 | 0.359 → 0.024 | 0.00032 → 0.00135 | 0.276 | 0 |
| y | 8.155 → 11.196 | 0.169 → 4.240 | 0.00067 → 0.12279 | 0.474 | 5 |
| yaw | 7.912 → 10.424 | 0.342 → 3.370 | 0.00074 → 0.11053 | 0.347 | 0 |

In y the front left hip roll RMS rose by 0.293 N·m. The reference barely moves for y
and turns in the wrong direction for positive yaw. The lower aggregate squared torque
does **not** establish equal heating or gait quality. The y and yaw profiles have higher
peak effort, absolute mechanical power and angular-rate variation. No temperature model
is used. The JSON includes per-joint peaks, RMS, power and separate stop data.

### Synthetic obstacles / 越障

`terrain.py` transfers the standing state into a scene with a step or 100 mm wide rail.
The leading edge is 128 mm in front of the leading wheel centre. Reject initial contact.
After the pulse and a 1 s stop, require contact during the trial and both rear wheel centres
50 mm past the step edge or the far side of the rail. This is a local diagnostic.
Test heights in mm are 0 (control), 5, 12, 25, 40, 60, 80, 100, 120, 150.

| Forward command | Geometry | Duration | Nonzero heights crossed by both (mm) |
| ---: | --- | ---: | --- |
| 0.5 m/s | step | 6 s | 5, 12, 25, 40, 60 |
| 1.0 m/s | rail | 5 s | 5, 12, 25, 40, 60 |
| 0.2 m/s | rail | 9 s | 5, 12 |
| 0.05 m/s | step and rail | 20 s each | none |

The first three groups are outside the low-speed branch. All 30 pairs including their
flat controls had identical sampled trajectories and torques. At 0.05 m/s neither
method cleared even 5 mm. This does not cover obstacles entered from another gait.

### Sensitivity / 延迟和负载

`disturbance.py` tests both input conventions for 6 s plus a 2 s stop, with ten
scenarios and seed 27411 + axis index. It checks that the clean path reproduces the
normal runner. At an identical tick it supplies the same noise samples to both controllers.
The outer reference packet can be delayed by 2–20 ms. Inner PD still uses ideal feedback.
The two load variants jointly perturb mass, inertia, centre of mass and friction.

All 60 candidate cases had positive minimum windows. Four y cases overshot the mean
speed by more than 20%. A 20 ms delay alone raised the direct y mean from 50.17
to 63.26 mm/s and raw y from 27.42 to 34.34 mm/s. With the stronger combined
perturbation those were 63.14 and 35.20 mm/s. These are synthetic, single-seed tests.

## Still open / 待验证

请先复核指令倍率、静立时的参考策略漂移、时序与关节坐标。尤其需要检查横移的
关节负担和延迟超速、行进中切换及停车。若值得继续，由具备条件的团队在保护条件下
独立验证三个正方向、同一障碍集、步态平顺性与外观、逐关节温升。需要同等初温、
负载、地面、时长与重复次数的对照实测。这里的力矩和功率只用于筛选风险。

Hardware review remains open. Validate SDK parity, delays and transitions first.
The organizer's same-condition robot tests, visual gait review and joint temperature
measurements are necessary to assess the challenge criteria.
