#!/usr/bin/env bash
set -euo pipefail
root=/home/boomy/s10_low_speed
for dt in .002 .005; do
 bash "$root/round60/run_round60.sh" --operation eval --course flat --policy_kind phase_native \
 --teacher "$root/artifacts/round87_step6000/policy_jit.pt" \
 --budget_file "$root/round60/per_joint_reference.json" --mode phase_eval \
 --phase_parameters "$root/artifacts/phase_v59_full/phase_parameters.json" \
 --terrain flat --num_envs 32 --duration 24 --physics_dt "$dt" --seed 18801 --headless \
 --output "$root/results/round87_gpu_y_dt${dt}" > "$root/round87_gpu_y_dt${dt}.log" 2>&1
done
