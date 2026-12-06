#!/usr/bin/env bash
set -euo pipefail
cd /home/boomy/s10_low_speed
python=/home/boomy/robot_rl_ws/.miniconda3/envs/env_isaaclab/bin/python
export OMP_NUM_THREADS=1
for item in 025:.25 050:.5 075:.75; do
  suffix=${item%%:*}; alpha=${item#*:}; tag="round114_combined_mix${suffix}"
  "$python" round114/interpolate.py --alpha "$alpha" --tag "$tag"
  "$python" round114/export_sota.py --checkpoint "runs/$tag/candidate.pt" --tag "$tag"
done
"$python" round114/screen_models.py --tags round114_combined_mix025 round114_combined_mix050 round114_combined_mix075 \
 --output round114_mixes --workers 6
"$python" round114/audit_screen.py results/round114_mixes
