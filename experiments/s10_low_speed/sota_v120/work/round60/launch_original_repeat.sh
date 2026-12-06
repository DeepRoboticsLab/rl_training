#!/usr/bin/env bash
set -euo pipefail
root=/home/boomy/s10_low_speed
bash "$root/round60/run_round60.sh" --operation matrix --course mixed --matrix_reference_repeat \
 --policy_kind original --teacher "$root/artifacts/phase_v59_full/policy_jit.pt" \
 --budget_file "$root/round60/per_joint_reference.json" --mode phase_eval \
 --phase_parameters "$root/artifacts/phase_v59_full/phase_parameters.json" \
 --yaw_parameters "$root/runs/phase_v20_snapshot_0/best.json" \
 --terrain rough --num_envs 300 --duration 60 --physics_dt .002 --seed 26066 --headless \
 --output "$root/results/round90_original_repeat" > "$root/round90_original_repeat.log" 2>&1
