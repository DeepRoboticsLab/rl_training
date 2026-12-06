#!/usr/bin/env bash
set -euo pipefail
cd /home/boomy/s10_low_speed
python=/home/boomy/robot_rl_ws/.miniconda3/envs/env_isaaclab/bin/python
export OMP_NUM_THREADS=1
"$python" round122/refine_feedback.py
"$python" round114/screen_models.py --tags round120_selected round122_fr60_other00 round122_fr60_feedback000 round122_fr60_feedback050 round122_fr60_feedback150 round122_fr60_feedback200 --include_references --include_new_failures --include_latest_failures --output round122_refine --workers 6
"$python" round114/audit_screen.py results/round122_refine
"$python" round114/paired_development.py --directory round122_refine
"$python" round114/stress_models.py --tags round122_fr30_other00 round122_fr60_other00 --output round122_stress --workers 6
