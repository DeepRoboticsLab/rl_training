#!/usr/bin/env bash
set -euo pipefail
cd /home/boomy/s10_low_speed
python=/home/boomy/robot_rl_ws/.miniconda3/envs/env_isaaclab/bin/python
export OMP_NUM_THREADS=1
"$python" round114/export_sota.py --checkpoint runs/round114_coverage/initial.pt --tag round114_initial
tags=(round114_initial round114_coverage50)
"$python" round114/screen_models.py --tags "${tags[@]}" --include_references --workers 6
for variant in coverage smooth combined; do
  checkpoint="runs/round114_${variant}/model_199.pt"
  while ! test -f "$checkpoint"; do sleep 10; done
  sleep 3
  tag="round114_${variant}199"
  "$python" round114/export_sota.py --checkpoint "$checkpoint" --tag "$tag"
  tags+=("$tag")
  "$python" round114/screen_models.py --tags "${tags[@]}" --include_references --workers 6
  "$python" round114/audit_screen.py results/round114_screen
done
