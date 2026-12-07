#!/usr/bin/env bash
set -euo pipefail
cd /home/boomy/s10_low_speed
python=/home/boomy/robot_rl_ws/.miniconda3/envs/env_isaaclab/bin/python
export OMP_NUM_THREADS=1
tags=(round114_smooth199 round115_motion319 round116_history50)
for specification in round116_history:150 round116_history:259 round117_velocity_error:50 round117_velocity_error:150 round117_velocity_error:259; do
  run=${specification%%:*}; iteration=${specification#*:}
  checkpoint="runs/$run/model_${iteration}.pt"
  while ! test -f "$checkpoint"; do sleep 10; done
  sleep 3
  tag="${run}${iteration}"
  "$python" round116/export_history.py --checkpoint "$checkpoint" --tag "$tag"
  "$python" round116/verify_history_contract.py --policy "artifacts/$tag/policy.onnx"
  tags+=("$tag")
  "$python" round114/screen_models.py --tags "${tags[@]}" --include_references --include_new_failures \
    --output round116_screen --workers 6
  "$python" round114/audit_screen.py results/round116_screen
  "$python" round114/paired_development.py --directory round116_screen
done
