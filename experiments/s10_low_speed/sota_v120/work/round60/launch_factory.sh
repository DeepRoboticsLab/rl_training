#!/usr/bin/env bash
set -euo pipefail
root=/home/boomy/s10_low_speed
export PYTHONPATH="$root/round60:$root${PYTHONPATH:+:$PYTHONPATH}"
nohup bash "$root/run_remote.sh" "$root/round60/factory_finetune.py" \
 --unfreeze last2 --warmup 60 --mode train --terrain rough --max_difficulty .35 \
 --num_envs 1024 --iterations 1500 --physics_dt .002 --seed 17001 --headless \
 --output "$root/runs/round70_factory_last2" > "$root/round70_train.log" 2>&1 < /dev/null &
echo "FACTORY_TRAIN_PID=$!"
