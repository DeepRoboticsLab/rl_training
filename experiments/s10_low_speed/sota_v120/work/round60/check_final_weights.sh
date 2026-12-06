#!/usr/bin/env bash
set -euo pipefail
root=/home/boomy/s10_low_speed
python=/home/boomy/robot_rl_ws/.miniconda3/envs/env_isaaclab/bin/python
for tag in round93 round94; do
 extra=()
 if [ "$tag" = round94 ]; then extra=(--parameters -.006 1 1 1 1); fi
 "$python" "$root/round60/prepare_native_weight_candidate.py" \
  --source "$root/runs/round89_factory_phase_official_dt002/model_1079.pt" \
  --source_onnx "$root/artifacts/round89_1079/policy.onnx" --output "$root/runs/${tag}_native_candidate" "${extra[@]}"
 "$python" "$root/round60/export_factory_checkpoint.py" \
  --checkpoint "$root/runs/${tag}_native_candidate/candidate.pt" \
  --baseline "$root/sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx" --output "$root/artifacts/${tag}_native"
 "$python" -u "$root/round60/cpu_eval.py" --policy "$root/artifacts/${tag}_native/policy.onnx" \
  --tag "$tag" --duration 60 --output "$root/results/${tag}_cpu"
done
