#!/usr/bin/env bash
set -euo pipefail
cd /home/boomy/s10_low_speed
python=/home/boomy/robot_rl_ws/.miniconda3/envs/env_isaaclab/bin/python
export OMP_NUM_THREADS=1
"$python" round122/check_geometry.py
"$python" round122/export_projection.py
"$python" round114/screen_models.py --tags round120_selected round122_fr15_other00 round122_fr15_other15 round122_fr30_other00 round122_fr30_other15 round122_fr45_other00 round122_fr45_other15 round122_fr60_other00 round122_fr60_other15 --include_references --include_new_failures --include_latest_failures --output round122_screen --workers 6
"$python" round114/audit_screen.py results/round122_screen
"$python" round114/paired_development.py --directory round122_screen
