#!/usr/bin/env bash
set -euo pipefail
root=/home/boomy/s10_low_speed
python=/home/boomy/robot_rl_ws/.miniconda3/envs/env_isaaclab/bin/python
export OMP_NUM_THREADS=1
cd "$root"
"$python" round112/export_selected.py --parameters runs/round112_weight_refinement/best.json --tag round112_weights
"$python" round112/export_selected.py --parameters runs/round112_weight_refinement/best.json --tag round112_weights_g22 --guard_start .22 --guard_stop .30
"$python" round112/export_selected.py --parameters runs/round112_weight_refinement/best.json --tag round112_weights_g24 --guard_start .24 --guard_stop .30
"$python" -u round112/validate_weights.py
