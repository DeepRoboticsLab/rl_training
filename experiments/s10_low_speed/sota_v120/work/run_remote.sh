#!/usr/bin/env bash
set -euo pipefail
export CONDA_PREFIX=/home/boomy/robot_rl_ws/.miniconda3/envs/env_isaaclab
export PATH="$CONDA_PREFIX/bin:$PATH"
export LD_PRELOAD="/home/boomy/robot_rl_ws/.miniconda3/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
export ACCEPT_NVIDIA_EULA=YES
export OMNI_KIT_ACCEPT_EULA=YES
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
cd /home/boomy/s10_low_speed/rl_training
exec python "$@"
