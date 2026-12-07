#!/usr/bin/env bash
set -euo pipefail
root=/home/boomy/s10_low_speed
nohup bash "$root/round60/run_round60.sh" --operation fine_native_phase --course mixed \
 --flat_fraction .8 --course_start edge --clock_recovery terrain \
 --teacher "$root/artifacts/phase_v59_full/policy_jit.pt" --budget_file "$root/round60/per_joint_reference.json" \
 --checkpoint "$root/runs/round87_factory_phase_reference/step_6000.pt" --critic_warmup 80 \
 --mode residual_train --phase_parameters "$root/artifacts/phase_v59_full/phase_parameters.json" \
 --terrain rough --max_difficulty .35 --num_envs 512 --iterations 1000 --physics_dt .002 \
 --seed 18089 --headless --output "$root/runs/round89_factory_phase_official_dt002" \
 > "$root/round89_train.log" 2>&1 < /dev/null &
echo "FACTORY_PHASE_DT002_PID=$!"
