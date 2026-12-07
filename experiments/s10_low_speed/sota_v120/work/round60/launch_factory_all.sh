#!/usr/bin/env bash
set -euo pipefail
root=/home/boomy/s10_low_speed
export PYTHONPATH="$root/round60:$root${PYTHONPATH:+:$PYTHONPATH}"
nohup bash "$root/run_remote.sh" "$root/round60/factory_finetune.py" \
 --unfreeze all --learning_rate .00003 --curriculum_steps 500 \
 --resume_factory "$root/runs/round70_factory_last2/model_59.pt" \
 --mode train --terrain rough --max_difficulty .35 \
 --num_envs 1024 --iterations 1800 --physics_dt .005 --seed 17002 --headless \
 --output "$root/runs/round71_factory_all" > "$root/round71_train.log" 2>&1 < /dev/null &
echo "FACTORY_ALL_PID=$!"
