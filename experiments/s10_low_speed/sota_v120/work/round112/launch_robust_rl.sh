#!/usr/bin/env bash
set -euo pipefail
root=/home/boomy/s10_low_speed
# The already running paired matrix must release the GPU before training.
while pgrep -f '^python /home/boomy/s10_low_speed/round60/s10_round60.py --operation matrix' >/dev/null; do sleep 5; done
export PYTHONPATH="$root/round112:$root/round60:$root${PYTHONPATH:+:$PYTHONPATH}"
exec bash "$root/run_remote.sh" "$root/round112/robust_s10.py" \
 --operation fine_native_phase --course mixed --flat_fraction .8 --course_start edge --clock_recovery terrain \
 --teacher "$root/artifacts/round109_eligible/policy_jit.pt" \
 --budget_file "$root/round60/per_joint_reference.json" \
 --checkpoint "$root/runs/round109_eligible/candidate.pt" --critic_warmup 40 \
 --mode residual_train --phase_parameters "$root/artifacts/phase_v59_full/phase_parameters.json" \
 --terrain rough --max_difficulty .35 --num_envs 512 --iterations 480 --physics_dt .002 \
 --seed 264112 --headless --output "$root/runs/round112_robust_native_rl"
