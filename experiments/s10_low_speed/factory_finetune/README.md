# S10 task 1 — factory weight fine-tuning v110

The original public policy weights initialize the native 57→512→256→128→16 ELU network. Nine phase/heading input columns start at zero (initial output error exactly zero). The network is then fine-tuned on the official S10 terrain families with payload/COM/noise/push variation. Later physics searches update existing input/output layer tensors. A small eligibility classifier guards unsupported starts using SDK57 and measured motor torques; contact forces are labels only.

The frozen ONNX is `cd0572137bf303f977f9547190b217873726860aa72acf87a08018226dad4497`. Input remains SDK76; no runtime interface change is required. The supplied SDK patch is the already published backward-compatible runner.

## Evidence

- Final Y: 103 fresh paired conditions, all candidate responses and no falls; separate three-axis set: 33 per axis, all99 responses and no falls.
- Official terrain: original73 / v59 143 / candidate147 first-band crossings; original73 / v59 140 / candidate145 routes; failures1 /6 /1. Every original crossing retained, no additional failed case, identical physical hashes.
- New-seed 1ms, abrupt140s commands and600s3kg eccentric repeated pushes: no candidate falls.
- Native SDK: 600 frames, old57 mapping error0, target error1.242e-7.

`audit.json`, `report.html`, raw `results/`, and `joint_rms_y.csv` retain full vectors and per-joint values. The response screen >0.01 SI is an engineering criterion, not an official tolerance. Some motor RMS values increase; P99 command-transition target steps are not uniformly better. Torque is not temperature. Real temperature, gait, obstacles, ARM and official acceptance remain pending.

## Exact ONNX CPU reproduction

Use Linux Python3.11 and an initialized official deep_robotics_model submodule. No Isaac, ROS, DDS or robot connection is needed.

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements-cpu.txt
.venv/bin/python code/reproduce.py --xml /path/to/rl_training/deep_robotics_model/S10/mjcf/S10.xml --axis all --duration 60
.venv/bin/python code/reproduce.py --xml /path/to/S10.xml --axis y --duration 60 --seed 76062 --payload_kg 3 --com_y .02 --noise
.venv/bin/python code/reproduce.py --xml /path/to/S10.xml --axis y --conditions_path results/final_y/conditions.json --scenario unseen_87001
```

`--timestep .001` checks a smaller physics step; `--record` needs FFmpeg and working EGL/OpenGL. The model/PD scales and physical-substep torque integration match the recorded evaluation. Full training/physics source snapshots are in `source_code/`; historical training paths are marked `<WORKSPACE>`. They are provenance snapshots, not the portable entry point. Initial and final PPO checkpoints/configs are in `training/`, and the exact inference checkpoint is `model/candidate.pt`.

## Re-export trained weights

Use the recorded PyTorch/ONNX environment (see `runtime.json`), then:

```bash
python code/export_model.py --checkpoint model/candidate.pt --baseline model/original_policy.onnx --output regenerated
```

The checkpoint carries deployment metadata, so re-export needs no old teacher model. `model/policy.onnx` is the exact tested binary; numerical behavior is checked by the exporter. Original and selected tensors are preserved; ONNX does not contain PPO critic/optimizer state, so fine-tuning from only factory ONNX reconstructs these training components while retaining the factory actor weights.

## Full raw evidence

The large `results/`, support-training inputs, initial/final PPO checkpoints and historical source snapshots are in the [immutable evidence branch](https://github.com/maxwelllls/rl_training/tree/evidence/s10-factory-finetune-v110). Run its standard-library `download_and_verify.py` to join and verify the archive. Archive SHA256: `2969fe8f4096b726c83a37f74a865ad98d19adb7d53776da29af73ff9b452c28`. This code checkout keeps the compact per-case JSON, conditions, selected tensors and figures; it does not duplicate the raw NPY/NPZ archive. `training_code/` contains training snapshots that use the recorded workspace layout; portable inference/re-export use `code/`.
