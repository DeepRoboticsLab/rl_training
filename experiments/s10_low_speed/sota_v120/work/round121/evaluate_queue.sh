#!/usr/bin/env bash
set -euo pipefail
cd /home/boomy/s10_low_speed
python=/home/boomy/robot_rl_ws/.miniconda3/envs/env_isaaclab/bin/python
export OMP_NUM_THREADS=1
tags=(round120_selected)
for iteration in 50 150 250 319; do
  tag="round121_joint${iteration}"
  "$python" round120/export_profile.py --checkpoint "runs/round121_joint_constraints/model_${iteration}.pt" --tag "$tag"
  tags+=("$tag")
done
"$python" round114/screen_models.py --tags "${tags[@]}" --include_references --include_new_failures --include_latest_failures --output round121_screen --workers 6
"$python" round114/audit_screen.py results/round121_screen
"$python" round114/paired_development.py --directory round121_screen
