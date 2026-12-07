#!/usr/bin/env bash
set -euo pipefail
root=/home/boomy/s10_low_speed
export PYTHONPATH="$root/round60:$root${PYTHONPATH:+:$PYTHONPATH}"
nohup bash "$root/run_remote.sh" "$root/round60/factory_finetune.py" \
 --unfreeze all --learning_rate .00003 --strong_objectives --resume_warmup 40 \
 --normal_fraction 0 --narrow_commands --training_pushes \
 --resume_factory "$root/runs/round75_factory_walk_seed/seed.pt" \
 --mode train --terrain rough --max_difficulty .35 \
 --num_envs 1024 --iterations 1800 --physics_dt .005 --seed 17076 --headless \
 --output "$root/runs/round76_factory_walk_finetune" > "$root/round76_train.log" 2>&1 < /dev/null &
echo "FACTORY_WALK_PID=$!"
