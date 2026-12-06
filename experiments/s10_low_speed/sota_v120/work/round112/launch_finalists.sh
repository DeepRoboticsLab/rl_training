#!/usr/bin/env bash
set -euo pipefail
root=/home/boomy/s10_low_speed
python=/home/boomy/robot_rl_ws/.miniconda3/envs/env_isaaclab/bin/python
export OMP_NUM_THREADS=1
cd "$root"
for step in 200 300 400; do
 "$python" round112/export_lateral.py --checkpoint "runs/round112_robust_native_rl/model_${step}.pt" --tag "round112_rl${step}_lateral"
done
"$python" -u round112/screen_finalists.py --tags round112_hard_lateral round112_rl200_lateral round112_rl300_lateral round112_rl400_lateral --output round112_finalists
