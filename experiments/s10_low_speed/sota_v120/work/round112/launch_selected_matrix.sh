#!/usr/bin/env bash
set -euo pipefail
root=/home/boomy/s10_low_speed
tag=round113_period100
export PYTHONPATH="$root/round112:$root/round60:$root${PYTHONPATH:+:$PYTHONPATH}"
exec bash "$root/run_remote.sh" "$root/round112/robust_s10.py" \
 --operation matrix --course mixed --policy_kind phase_native --teacher "$root/artifacts/$tag/policy_jit.pt" \
 --budget_file "$root/round60/per_joint_reference.json" --mode phase_eval \
 --phase_parameters "$root/artifacts/$tag/phase_parameters.json" \
 --yaw_parameters "$root/runs/phase_v20_snapshot_0/best.json" \
 --terrain rough --num_envs 300 --duration 60 --physics_dt .002 --seed 26066 --headless \
 --clock_recovery filtered --matrix_candidate_only \
 --matrix_reference "$root/results/round96_native_terrain/matrix.json" \
 --output "$root/results/${tag}_matrix"
