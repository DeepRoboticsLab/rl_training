# S10 low-speed response, v59 — bounty 1

This is a reproducible simulation submission for [the official task](https://developer.deeprobotics.cn/community/t/1-20-000-s10/336), which allows simulation evidence followed by official robot validation. It includes source, exact ONNX/JIT weights, selection parameters, rejected candidates and paired results. No physical robot was operated.

The public baseline MLP is frozen. The final policy combines a calibrated forward branch with lateral/yaw phase trajectories and measured orientation/gyro feedback. v59 uses support X scale 0.7, common wheel feedforward −0.015, wheel heading gain 0.5, and preserves desired heading during recovery. The rejected residual and encoder velocity-estimator experiments are not part of the final policy.

## Results

Each of the three commands is sent separately, with the other components zero. Nominal Isaac means for x/y/yaw response are respectively 0.04422 m/s, 0.04259 m/s and 0.05111 rad/s. Full vectors, cross-axis drift and raw-error metrics are retained in the evidence.

| Verification | Result |
| --- | --- |
| Three axes × 111 paired MuJoCo cases, 60 s | All respond, no falls |
| Four lateral MuJoCo cases, 600 s, including eccentric 3 kg loads and repeated pushes | All respond, no falls |
| Isaac lateral / yaw load-noise-push, 200 robots per axis, 60 s | 100% response, no termination |
| Isaac lateral, 40 robots, extra 3 kg, repeated pushes, 600 s | 100% response, no termination; mean body Y 0.036607 m/s |
| Same 600 s test, applied physical-substep torque-square ratio / maximum-joint RMS ratio | 0.4921 / 0.6285 versus original |
| Same test, maximum absolute heading error | 0.3666 rad |
| Minimal isolated CPU environment, three axes | Reproduced without Isaac or PyTorch |
| JIT CPU/CUDA, NumPy/Torch/ONNX, native SDK phase contract | Passed recorded numerical checks |

See [final_audit.json](final_audit.json), [motion.csv](motion.csv), [joint_rms.csv](joint_rms.csv), [long-window statistics](long_window_motion.csv), and [evidence](evidence). The engineering response screen is requested-axis mean >0.01 with no fall/termination; it is **not an official tracking-error tolerance**.

**Limits:** instantaneous velocity oscillation and cross-axis drift remain. Some individual joint RMS values increase. Torque-square/RMS are uncalibrated heating proxies, not measured temperatures. True motor temperature, real gait appearance, paired obstacle capability and ARM deployment remain untested. See [pending hardware validation](PENDING_HARDWARE_VALIDATION.txt); official acceptance has not occurred.

## Minimal CPU reproduction

Use Python 3.11 on Linux. From the repository root:

```bash
git submodule update --init --recursive
cd experiments/s10_low_speed
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-offline.txt
.venv/bin/python prepare_assets.py
.venv/bin/python code/reproduce_offline.py --axis all --duration 60
.venv/bin/python code/reproduce_offline.py --axis y --duration 600 \
  --seed 9098 --payload_kg 3 --com_y 0.02 --noise
.venv/bin/python code/reproduce_offline.py --axis yaw --duration 60 \
  --seed 8600 --payload_kg 3 --noise --push
```

The script evaluates the original and exact shipped ONNX under identical physical settings, writes both measurements and saves candidate trajectories. `--timestep .001` independently checks the physical step. `--record` additionally needs FFmpeg and a working OpenGL/EGL setup. Linux is the tested platform; Windows was not tested.

## Export and optimization

With the recorded PyTorch 2.7.0 / ONNX 1.21.0 environment, run from this directory:

```bash
python code/export_phase_policy.py --baseline model/original_policy.onnx \
  --phase_parameters model/phase_parameters.json \
  --yaw_parameters model/yaw_phase_parameters.json \
  --recovery model/recovery_settings.json --calibration model/calibration.json \
  --yaw_gait --yaw_stride_scale 1.5 --preserve_heading_on_recovery \
  --output regenerated_model
```

This regenerates a behavior-equivalent ONNX/JIT from the selected parameters without re-running stochastic optimization. `code/s10_experiment.py --mode phase_calibrate` contains the CEM/physics search; `--mode train` and `--mode residual_train` retain the exploratory neural training code, although their weights were not selected. [training/selection_notes.txt](training/selection_notes.txt) explains rejected candidates. Selected parameters and small decision records are retained here; [the large-evidence index](training/large-evidence-index.json) records hashes and archive paths for complete search matrices and per-case results. Historical command files describe the original GPU host layout; use the portable commands below for this checkout.

## Isaac reproduction

Install the parent repository into the tested Isaac environment first (`python -m pip install -e source/rl_training`). Recorded environment: Isaac Sim 5.1.0, IsaacLab commit `c22775241e28f465fe345fa1a482ad6d29d712b0`, PyTorch 2.7.0+cu128, rsl-rl-lib 5.0.1, RTX 4070 SUPER. From this directory in that environment:

```bash
python code/s10_experiment.py --mode phase_eval --headless \
  --baseline model/original_policy.onnx --physics_dt .002 \
  --phase_parameters model/phase_parameters.json \
  --yaw_parameters model/yaw_phase_parameters.json --yaw_gait --yaw_stride_scale 1.5 \
  --recovery model/recovery_settings.json --preserve_heading_on_recovery \
  --calibration model/calibration.json --jit_policy model/policy_jit.pt \
  --only_axis y --num_envs 40 --duration 600 --seed 11903 \
  --stress --sensor_noise --payload_kg 3 --disturbance \
  --repeat_disturbance_s 60 --integrate_heat --output results/candidate_long600
```

Repeat the exact command with `--baseline_only` and a distinct output path for the paired original. Do not compare different physical steps. The policy runs at 50 Hz; 2 ms is the main physical step and 1 ms the independent check. No ROS/DDS robot commands are sent.

## Deployment and integrity

The exact final ONNX SHA256 is `dfa52f3ee526ec4905ecb6684fbc59962d74ff020763aab55e374ac05b2df7b3`. The model declares 76 observations (SDK57 + phase/blend/heading + 16 reserved measured-torque channels) and uses the first 60. It requires the companion SDK runner patch; an unchanged 57-dimensional runner cannot load it. The original model is supplied solely as the paired baseline. Normal-speed/stop/negative protected mappings remain exact in the tested regions.

The full immutable evidence archive is `S10_Task1_Optimized_v59.zip`, SHA256 `15be766019a634091f981fddc6f035c3ab9241297c92fb97788ba9dafa53d71d`. It contains videos, dense MuJoCo traces, compact GPU trajectories, physical-substep integrals, an HTML report and 704 checked file hashes. The PR retains small evidence files. The [separate evidence branch](https://github.com/maxwelllls/rl_training/tree/evidence/s10-low-speed-v59) stores nine Git-sized parts plus a download/join/SHA256/ZIP-CRC verification script; those binary parts are outside this PR. Full GPU per-frame joint torque/velocity files are retained on the training host, with hashes in the archive's `data_packaging.json`.

Baseline `rl_training`: `704ebfaa9312873f726906ec8b1cd960879a5a6d`; S10 model submodule: `119a332c544fe7cedc48d83754bbc20d8cddcf40`; baseline SDK/model: `aebe93a7db39ecfec01af40ba269b8456b733d94`. Original code, model and assets retain their upstream copyright and license; the baseline/derived policy's original SDK license is included as [model/LICENSE.original-policy.txt](model/LICENSE.original-policy.txt). New contribution code uses the parent repository's BSD-3-Clause license.
