#!/usr/bin/env bash
set -euo pipefail
root=/home/boomy/s10_low_speed
python=/home/boomy/robot_rl_ws/.miniconda3/envs/env_isaaclab/bin/python
export OMP_NUM_THREADS=4
"$python" -u "$root/round60/distill_phase_reference.py" --output "$root/runs/round87_factory_phase_reference" --steps 6000
for step in 1000 3000 6000; do
 tag="round87_step${step}"
 "$python" "$root/round60/export_factory_checkpoint.py" \
  --checkpoint "$root/runs/round87_factory_phase_reference/step_${step}.pt" \
  --baseline "$root/sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx" --output "$root/artifacts/$tag"
 "$python" -u "$root/round60/cpu_eval.py" --policy "$root/artifacts/$tag/policy.onnx" \
  --tag "$tag" --duration 60 --output "$root/results/${tag}_cpu"
done
