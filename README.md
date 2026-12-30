# rl_training

[![IsaacSim](https://img.shields.io/badge/IsaacSim-5.1.0-silver.svg)](https://docs.omniverse.nvidia.com/isaacsim/latest/overview.html)
[![Isaac Lab](https://img.shields.io/badge/IsaacLab-2.3.2-silver)](https://isaac-sim.github.io/IsaacLab)
[![RSL-RL](https://img.shields.io/badge/RSL--RL-5.0.1-silver)](https://github.com/leggedrobotics/rsl_rl)
[![Discord](https://img.shields.io/badge/-Discord-5865F2?style=flat&logo=Discord&logoColor=white)](https://discord.gg/gdM9mQutC8)
[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://docs.python.org/3/whatsnew/3.11.html)
[![Linux platform](https://img.shields.io/badge/platform-linux--64-orange.svg)](https://releases.ubuntu.com/22.04/)
[![License](https://img.shields.io/badge/license-BSD%203--Clause-blue.svg)](https://opensource.org/license/bsd-3-clause)

## Training tasks

**rl_training** provides Isaac Lab locomotion tasks for Deep Robotics robots. Use the environment ID from the table when launching training.

| Robot Model         | Environment Name (ID)                                      | Screenshot | Tutorial Videos |
|---------------------|------------------------------------------------------------|------------|-----------------|
| [Deeprobotics Lite3](https://www.deeprobotics.cn/robot/index/product1.html) | Rough-Deeprobotics-Lite3-v0 | <img src="./docs/imgs/deeprobotics_lite3.png" alt="Lite3" width="300"> | [Bilibili](https://b23.tv/UoIqsFn) / [YouTube](https://youtube.com/playlist?list=PLy9YHJvMnjO0X4tx_NTWugTUMJXUrOgFH&si=pjUGF5PbFf3tGLFz) |
| [Deeprobotics M20](https://www.deeprobotics.cn/robot/index/m20.html) | Rough-Deeprobotics-M20-v0 | <img src="./docs/imgs/deeprobotics_m20.png" alt="deeprobotics_m20" width="300"> | [Bilibili](https://b23.tv/CSEyYvw) / [YouTube](https://youtu.be/5VKMahWWYM4?si=ctktKv-1FmfcdbeZ) |
| [Deeprobotics M20S](https://www.deeprobotics.cn/robot/index/m20.html) | Rough-Deeprobotics-M20S-v0 | <img src="./docs/imgs/deeprobotics_m20.png" alt="deeprobotics_m20s" width="300"> | — |
| [Deeprobotics DR02](https://www.deeprobotics.cn/robot/index/dr02.html) | Amp-Flat-Deeprobotics-DR02-v0 | <img src="./docs/imgs/deeprobotics_dr02.png" alt="deeprobotics_dr02" width="300"> | **Training** [Bilibili](https://b23.tv/658wI0Q) / [YouTube](https://youtu.be/xmptqd-LDUs?si=APUTRh6i8KmLGrmD)<br>**DR02 Pro deployment** [Bilibili](https://www.bilibili.com/video/BV1q6xD6MEEk/) / [YouTube](https://youtu.be/6G4IpndLDF0) |
| [Deeprobotics DR02](https://www.deeprobotics.cn/robot/index/dr02.html) | Depth-Rough-Deeprobotics-DR02-v0 | <img src="./docs/imgs/deeprobotics_dr02.png" alt="deeprobotics_dr02" width="300"> | — |
| [Deeprobotics S10](https://www.deeprobotics.cn/robot/index/lynxs10.html) | Rough-Deeprobotics-S10-v0 | <img src="./docs/imgs/deeprobotics_s10.png" alt="deeprobotics_s10" width="300"> | [S10 Low-Speed Guide & Weights](./policies/s10_bounty1/README.md) |

## Installation

1. Install **Isaac Sim 5.1.0, Isaac Lab 2.3.2, and Python 3.11** on Linux using the [Isaac Lab installation guide](https://isaac-sim.github.io/IsaacLab/v2.3.2/source/setup/installation/index.html). Activate the Python environment you used for Isaac Lab. Run the following commands in Bash.
2. Clone this repository outside the Isaac Lab checkout and install its training package.

   ```bash
   git clone --recurse-submodules https://github.com/DeepRoboticsLab/rl_training.git
   cd rl_training
   python -m pip install -e source/rl_training
   ```

   For an existing clone, run `git submodule update --init --recursive` from the repository root to fetch the robot assets.

3. List the registered tasks to verify the installation.

   ```bash
   python scripts/tools/list_envs.py
   ```

   If Isaac Sim fails during startup, see [Conda runtime troubleshooting](#conda-runtime).

## Train and play

Run the scripts from the repository root. For the rough-terrain velocity tasks, select a task ID from the table. For DR02, use the [task-specific commands](#dr02-locomotion).

```bash
TASK=Rough-Deeprobotics-Lite3-v0
python scripts/reinforcement_learning/rsl_rl/train.py --task="$TASK" --headless
python scripts/reinforcement_learning/rsl_rl/play.py --task="$TASK" --num_envs=10
```

| Action | Arguments |
| --- | --- |
| Set the number of simulated environments | `--num_envs=32` |
| Record 200 steps of video (requires FFmpeg) | `--video --video_length 200` |
| Play a specific checkpoint | `--checkpoint /path/to/model.pt` |
| Select a run for playback | `--load_run run_folder_name` |
| Resume training from a checkpoint in a run | `--resume --load_run run_folder_name --checkpoint model.pt` |

### Distributed training

Set `TASK` as above. Launch one worker per GPU. Each worker creates `--num_envs` environments, so this example uses 2,048 environments across two GPUs.

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2 \
  scripts/reinforcement_learning/rsl_rl/train.py --task="$TASK" --headless --distributed --num_envs=1024
```

For two machines with two GPUs each, run the following on **both** machines. Use the same task ID, rendezvous ID, and reachable address of the first machine on both.

```bash
RDZV_ENDPOINT=trainer-0:5555  # Replace with the first machine's hostname and an available port.
python -m torch.distributed.run --nnodes=2 --nproc_per_node=2 \
  --rdzv_backend=c10d --rdzv_id=123 --rdzv_endpoint="$RDZV_ENDPOINT" \
  scripts/reinforcement_learning/rsl_rl/train.py --task="$TASK" --headless --distributed
```

### Monitor and compare runs

Start TensorBoard from the repository root with `tensorboard --logdir=logs`. Each RSL-RL run stores its configuration in `params/agent.yaml` and `params/env.yaml`. Compare two run directories with:

```bash
python scripts/tools/compare_runs.py /path/to/first/run /path/to/second/run
```

## Task-specific instructions

### DR02 locomotion

**AMP on flat terrain.** To check the robot assets and AMP setup, run one learning iteration. A successful run writes `model_0.pt` under `logs/rsl_rl/dr02_amp/<run>/`. For full training, omit the environment and iteration limits.

```bash
TASK=Amp-Flat-Deeprobotics-DR02-v0
python scripts/reinforcement_learning/rsl_rl/train.py --task="$TASK" --headless --num_envs=16 --max_iterations=1
python scripts/reinforcement_learning/rsl_rl/play.py --task="$TASK" --num_envs=10
```

**Depth images on rough terrain.** Enable cameras and disable Fabric for training. To inspect the depth images during playback, select the dedicated play environment.

```bash
python scripts/reinforcement_learning/rsl_rl/train.py --task=Depth-Rough-Deeprobotics-DR02-v0 \
  --headless --enable_cameras env.sim.use_fabric=false
python scripts/reinforcement_learning/rsl_rl/play.py --task=Depth-Rough-Deeprobotics-DR02-Play-v0 \
  --num_envs=1 --show_depth --rendering_mode performance env.sim.use_fabric=true env.sim.render_interval=4
```

For [distributed training](#distributed-training), use the depth training ID and add the same camera and Fabric options. Training was verified with 1,024 environments per GPU on two RTX 4090s.

**DR02 startup issues**

- If the importer cannot find `DR02-pro.urdf` or `DR02-pro_fix_joints.urdf`, run `git submodule update --init --recursive` from the repository root.
- If AMP reports a missing `pybullet_utils` or incompatible RSL-RL, rerun `python -m pip install -e source/rl_training` in the training environment. The package specifies PyBullet 3.2.7 and RSL-RL 5.0.1.
- The URDF importer may report that it assigned inertias to fixed sensor links or adjusted joint axes. These warnings occurred in successful DR02 training runs.

### Velocity-task keyboard controls

Add `--keyboard` to the velocity-task playback command to control one robot.

| Motion | Positive direction | Negative direction |
| --- | --- | --- |
| Forward / backward | Numpad 8 or Up | Numpad 2 or Down |
| Lateral | Numpad 4 or Right | Numpad 6 or Left |
| Yaw | Numpad 7 or Z | Numpad 9 or X |

### S10 low-speed locomotion

Full Chinese documentation, 7-node 4-layer ELU MLP weights (`785 KB`, `obs [1, 57] -> actions [1, 16]`, drop-in compatible with `sdk_deploy` with zero C++ changes), and 1000 Hz MuJoCo evaluation reports are located in [`policies/s10_bounty1/`](./policies/s10_bounty1/README.md).

```bash
# 1. Run unit tests & 1000 Hz MuJoCo evaluations (no GPU required)
pytest tests/test_s10_bounty1.py -v
python scripts/tools/eval_s10_bounty1_mujoco.py \
  --onnx policies/s10_bounty1/policy.onnx \
  --baseline-onnx /path/to/sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx \
  --xml /path/to/sdk_deploy/src/S10_sdk_deploy/S10_description/s10_mjcf/mjcf/S10.xml \
  --workers 8
python scripts/tools/eval_s10_v4_master_gate.py \
  --onnx policies/s10_bounty1/policy.onnx \
  --baseline /path/to/sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx \
  --xml /path/to/sdk_deploy/src/S10_sdk_deploy/S10_description/s10_mjcf/mjcf/S10.xml \
  --workers 8
python scripts/tools/eval_s10_v2_comprehensive.py \
  --onnx policies/s10_bounty1/policy.onnx \
  --baseline-onnx /path/to/sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx \
  --xml /path/to/sdk_deploy/src/S10_sdk_deploy/S10_description/s10_mjcf/mjcf/S10.xml \
  --workers 8

# 2. Stage-1 Isaac Lab airborne/dual-CoM/thermal PPO + Stage-2/3/4 1000 Hz MuJoCo ES/DAgger/V6 zero-regression polish
python scripts/reinforcement_learning/rsl_rl/train.py --task Rough-Deeprobotics-S10-V4Optimal-v0 --headless
python scripts/reinforcement_learning/rsl_rl/train.py --task Rough-Deeprobotics-S10-ThermalCruise-v0 --headless
python scripts/reinforcement_learning/rsl_rl/train.py --task Rough-Deeprobotics-S10-Obstacle-v0 --headless
python scripts/tools/es_s10_v4_optimal_specialist.py --help
python scripts/tools/train_s10_v4_optimal_consolidate.py --help
python scripts/tools/es_s10_v5_direct_upgrade.py --help
python scripts/tools/es_s10_v5_ortho_polish.py --help
python scripts/tools/es_s10_v6_subspace_polish.py --help
python scripts/tools/es_s10_v6_vywz_oracle.py --help
python scripts/tools/train_s10_v6_zero_regression_dagger.py --help
python scripts/tools/es_s10_v6_ortho_polish.py --help
```

### Lite3, M20, and S10 checkpoint export

The standalone ONNX exporter supports Lite3, M20, and S10 checkpoints and runs without Isaac Sim. Set `--robot` to `lite3`, `m20`, or `s10` to match the checkpoint.

```bash
python scripts/tools/export_onnx_fast.py --robot lite3 \
  --checkpoint_path /path/to/model.pt --output_path exported/lite3_policy.onnx
```

The exporter embeds joint names, stiffness, damping, default positions, and action scales as ONNX model properties. Add `--no_metadata` to skip them. For MuJoCo or hardware deployment, see the deployment repositories in the [Deep Robotics GitHub organization](https://github.com/DeepRoboticsLab).

## Development and troubleshooting

### Conda runtime

If Isaac Sim reports `CXXABI_1.3.15 not found`, it may be loading the system C++ runtime ahead of Conda's copy. Follow-on errors can mention `omni.kit` or failed test-module imports. From the affected Linux Conda environment, install the activation hooks and reactivate that same environment before restarting Isaac Sim.

```bash
isaac_env_prefix="$CONDA_PREFIX"
python scripts/tools/setup_conda_runtime.py
conda deactivate
conda activate "$isaac_env_prefix"
```

If the script reports an outdated runtime, run `conda install -c conda-forge "libstdcxx-ng>=15"`, then repeat the setup. The hooks preserve the previous `LD_PRELOAD` and restore it on deactivation.

### Enable the Omniverse extension

In Isaac Sim, open **Window → Extensions → Settings**. Under **Extension Search Paths**, add the absolute paths to this repository's `source` directory and Isaac Lab's `source` directory. Refresh the extension list and enable `rl_training` under **Third Party**. The [example UI extension](source/rl_training/rl_training/ui_extension_example.py) loads when enabled.

### VS Code indexing

If Pylance cannot resolve extension imports, add the extension search paths to `.vscode/settings.json`. Replace `/path/to/IsaacLab` with your checkout.

```json
{
    "python.languageServer": "Pylance",
    "python.analysis.extraPaths": [
        "${workspaceFolder}/source/rl_training",
        "/path/to/IsaacLab/source/isaaclab",
        "/path/to/IsaacLab/source/isaaclab_assets",
        "/path/to/IsaacLab/source/isaaclab_mimic",
        "/path/to/IsaacLab/source/isaaclab_rl",
        "/path/to/IsaacLab/source/isaaclab_tasks"
    ]
}
```

### Clean USD caches

Simulation runs generate temporary USD files under `/tmp/IsaacLab/usd_*`. After simulation jobs have stopped, remove stale caches to reclaim disk space.

```bash
rm -rf /tmp/IsaacLab/usd_*
```

## Contributing

Pull requests with bug fixes and training configuration improvements are welcome.

## Acknowledgements

The project uses some code from the following open-source code repositories:

- [fan-ziqi/robot_lab](https://github.com/fan-ziqi/robot_lab)
- The DR02 depth task adapts the parkour environment and policy components from [Roboparty/roboparty_train](https://github.com/Roboparty/roboparty_train). See the [RoboLab license](./LICENSE-RoboLab) and the [RSL-RL license](./LICENSE-RSL-RL).
