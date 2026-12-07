#!/usr/bin/env bash
set -euo pipefail
cd /home/boomy/s10_low_speed
previous_pid=${1:?previous training PID required}
while test -d "/proc/$previous_pid"; do sleep 5; done
test -f runs/round116_history/model_259.pt
export S10_VELOCITY_ERROR=1
export S10_ADAPTER_START=82
exec bash round116/launch_history.sh round117_velocity_error 256 240 20
