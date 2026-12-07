#!/usr/bin/env bash
set -euo pipefail
root=/home/boomy/s10_low_speed
python=/home/boomy/robot_rl_ws/.miniconda3/envs/env_isaaclab/bin/python
export OMP_NUM_THREADS=4
while [ ! -f "$root/datasets/round80_flat_teacher/manifest.json" ]; do sleep 10; done
"$python" -u "$root/round60/distill_factory.py" --data "$root/datasets/round80_flat_teacher" \
 --output "$root/runs/round81_factory_bc" --epochs 30 --batch_size 4096
for epoch in 5 10 20 30; do
 tag="round81_epoch${epoch}"
 "$python" "$root/round60/export_factory_checkpoint.py" \
  --checkpoint "$root/runs/round81_factory_bc/epoch_${epoch}.pt" \
  --baseline "$root/sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx" --output "$root/artifacts/$tag"
 "$python" -u "$root/round60/cpu_eval.py" --policy "$root/artifacts/$tag/policy.onnx" \
  --tag "$tag" --duration 60 --output "$root/results/${tag}_cpu"
done
