#!/usr/bin/env bash
set -euo pipefail
root=/home/boomy/s10_low_speed
export PYTHONPATH="$root/round121:$root/round116:$root/round114:$root/round60:$root:$root/round112${PYTHONPATH:+:$PYTHONPATH}"
export S10_SOTA_VARIANT=combined
export S10_MOTION_FOCUSED=1
export S10_VELOCITY_ERROR=1
name=${1:-round121_joint_constraints}
envs=${2:-256}; iterations=${3:-360}; warmup=${4:-20}
exec bash "$root/run_remote.sh" "$root/round121/joint_constraints_s10.py" \
 --operation fine_native_phase --course mixed --flat_fraction .8 --course_start edge --clock_recovery filtered \
 --teacher "$root/artifacts/round118_selected/policy_jit.pt" --budget_file "$root/round60/per_joint_reference.json" \
 --checkpoint "$root/runs/round118_selected/candidate.pt" --critic_warmup "$warmup" \
 --mode residual_train --phase_parameters "$root/artifacts/phase_v59_full/phase_parameters.json" \
 --terrain rough --max_difficulty .35 --num_envs "$envs" --iterations "$iterations" --physics_dt .002 \
 --seed 264121 --headless --output "$root/runs/$name"
