#!/usr/bin/env bash
set -euo pipefail
cd /home/boomy/s10_low_speed
python=/home/boomy/robot_rl_ws/.miniconda3/envs/env_isaaclab/bin/python
export OMP_NUM_THREADS=1
"$python" round120/export_profile.py --checkpoint runs/round118_selected/candidate.pt --tag round120_selected
tags=(round120_selected round114_smooth199 round115_motion319)
for iteration in 50 150 250 379; do
  checkpoint="runs/round119_factory_heat/model_${iteration}.pt"
  while ! test -f "$checkpoint"; do sleep 10; done
  sleep 3
  tag="round119_heat${iteration}"
  "$python" round120/export_profile.py --checkpoint "$checkpoint" --tag "$tag"
  tags+=("$tag")
  "$python" round114/screen_models.py --tags "${tags[@]}" --include_references --include_new_failures --include_latest_failures \
    --output round119_screen --workers 6
  "$python" round114/audit_screen.py results/round119_screen
  "$python" round114/paired_development.py --directory round119_screen
done
