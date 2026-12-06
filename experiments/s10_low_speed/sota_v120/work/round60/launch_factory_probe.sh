#!/usr/bin/env bash
set -euo pipefail
root=/home/boomy/s10_low_speed
bash "$root/round60/run_round60.sh" --operation eval --course flat --policy_kind native \
 --teacher "$root/artifacts/round70_100/policy_jit.pt" \
 --budget_file "$root/round60/per_joint_reference.json" --mode phase_eval \
 --phase_parameters "$root/artifacts/phase_v59_full/phase_parameters.json" \
 --terrain flat --num_envs 16 --duration 24 --physics_dt .002 --seed 27001 --headless \
 --output "$root/results/round70_100_gpu_y" > "$root/round70_100_gpu_y.log" 2>&1
