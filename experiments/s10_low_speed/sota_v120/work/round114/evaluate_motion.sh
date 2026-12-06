#!/usr/bin/env bash
set -euo pipefail
cd /home/boomy/s10_low_speed
python=/home/boomy/robot_rl_ws/.miniconda3/envs/env_isaaclab/bin/python
export OMP_NUM_THREADS=1
tags=(round114_smooth199)
for iteration in 50 150 250 319; do
  checkpoint="runs/round115_motion/model_${iteration}.pt"
  while ! test -f "$checkpoint"; do sleep 10; done
  sleep 3
  tag="round115_motion${iteration}"
  "$python" round114/export_sota.py --checkpoint "$checkpoint" --tag "$tag"
  tags+=("$tag")
  "$python" round114/screen_models.py --tags "${tags[@]}" --include_references --include_new_failures \
    --output round115_screen --workers 6
  "$python" round114/audit_screen.py results/round115_screen
done
