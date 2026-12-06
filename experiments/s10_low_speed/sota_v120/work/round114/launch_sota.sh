#!/usr/bin/env bash
set -euo pipefail
root=/home/boomy/s10_low_speed
export PYTHONPATH="$root/round114:$root/round60:$root:$root/round112${PYTHONPATH:+:$PYTHONPATH}"
export S10_SOTA_VARIANT=${1:-combined}
name=${2:-round114_${S10_SOTA_VARIANT}}
envs=${3:-256}
iterations=${4:-180}
warmup=${5:-20}
exec bash "$root/run_remote.sh" "$root/round114/sota_s10.py" \
 --operation fine_native_phase --course mixed --flat_fraction .8 --course_start edge --clock_recovery filtered \
 --teacher "$root/artifacts/round109_eligible/policy_jit.pt" \
 --budget_file "$root/round60/per_joint_reference.json" \
 --checkpoint "$root/runs/round109_eligible/candidate.pt" --critic_warmup "$warmup" \
 --mode residual_train --phase_parameters "$root/artifacts/phase_v59_full/phase_parameters.json" \
 --terrain rough --max_difficulty .35 --num_envs "$envs" --iterations "$iterations" --physics_dt .002 \
 --seed 264114 --headless --output "$root/runs/$name"
