#!/usr/bin/env bash
set -euo pipefail
root=/home/boomy/s10_low_speed
python=/home/boomy/robot_rl_ws/.miniconda3/envs/env_isaaclab/bin/python
export OMP_NUM_THREADS=4
while [ ! -f "$root/datasets/round82_raw_history/manifest.json" ]; do sleep 10; done
"$python" -u "$root/round60/distill_factory.py" --data "$root/datasets/round82_raw_history" \
 --output "$root/runs/round83_factory_history_bc" --history_frames 10 --history_stride 2 --epochs 30 --batch_size 4096
for epoch in 5 10 20 30; do
 tag="round83_epoch${epoch}"
 "$python" "$root/round60/export_factory_checkpoint.py" \
  --checkpoint "$root/runs/round83_factory_history_bc/epoch_${epoch}.pt" \
  --baseline "$root/sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx" --output "$root/artifacts/$tag"
 "$python" -u "$root/round60/cpu_eval.py" --policy "$root/artifacts/$tag/policy.onnx" \
  --tag "$tag" --duration 60 --output "$root/results/${tag}_cpu"
done
