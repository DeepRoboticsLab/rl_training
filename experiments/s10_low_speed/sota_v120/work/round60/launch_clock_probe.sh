#!/usr/bin/env bash
set -euo pipefail
root=/home/boomy/s10_low_speed
bash "$root/round60/run_round60.sh" --operation eval --course pyramid_stairs --difficulty .15 \
 --clock_recovery terrain --policy_kind v59 --teacher "$root/artifacts/phase_v59_full/policy_jit.pt" \
 --budget_file "$root/round60/per_joint_reference.json" --mode phase_eval \
 --phase_parameters "$root/artifacts/phase_v59_full/phase_parameters.json" \
 --terrain rough --num_envs 32 --duration 60 --physics_dt .002 --seed 26061 --headless \
 --output "$root/results/round64_diag_stairs_y_clock" \
 > "$root/round64_diag_stairs_y_clock.log" 2>&1
