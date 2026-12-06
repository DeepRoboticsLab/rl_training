#!/usr/bin/env bash
set -euo pipefail
root=/home/boomy/s10_low_speed
nohup bash "$root/round60/run_round60.sh" --operation train --course mixed \
 --teacher "$root/artifacts/phase_v59_full/policy_jit.pt" \
 --budget_file "$root/round60/per_joint_reference.json" \
 --mode residual_train --phase_parameters "$root/artifacts/phase_v59_full/phase_parameters.json" \
 --terrain rough --max_difficulty .35 --num_envs 1024 --iterations 1000 --physics_dt .002 \
 --seed 16061 --headless --output "$root/runs/round60_rough_residual" \
 > "$root/round60_train.log" 2>&1 < /dev/null &
echo "TRAIN_PID=$!"
