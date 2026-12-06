#!/usr/bin/env bash
set -euo pipefail
root=/home/boomy/s10_low_speed
bash "$root/round60/run_round60.sh" --operation collect --course flat \
 --teacher "$root/artifacts/phase_v59_full/policy_jit.pt" \
 --budget_file "$root/round60/per_joint_reference.json" --mode phase_eval \
 --phase_parameters "$root/artifacts/phase_v59_full/phase_parameters.json" \
 --yaw_parameters "$root/runs/phase_v20_snapshot_0/best.json" \
 --terrain flat --stress --sensor_noise --disturbance --num_envs 200 --duration 120 \
 --physics_dt .002 --seed 18003 --headless --output "$root/datasets/round86_phase_teacher" \
 > "$root/round86_collect.log" 2>&1
