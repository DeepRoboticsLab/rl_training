#!/usr/bin/env bash
set -euo pipefail
root=/home/boomy/s10_low_speed
nohup bash "$root/round60/run_round60.sh" --operation train --course mixed --flat_fraction .4 \
 --course_start edge --clock_recovery terrain --teacher "$root/artifacts/phase_v59_full/policy_jit.pt" \
 --budget_file "$root/round60/per_joint_reference.json" \
 --resume "$root/runs/round65_load_rough_finetune/model_400.pt" \
 --mode residual_train --phase_parameters "$root/artifacts/phase_v59_full/phase_parameters.json" \
 --terrain rough --max_difficulty .35 --num_envs 1024 --iterations 1000 --physics_dt .002 \
 --seed 16067 --headless --output "$root/runs/round67_course_finetune" \
 > "$root/round67_train.log" 2>&1 < /dev/null &
echo "TRAIN_PID=$!"
