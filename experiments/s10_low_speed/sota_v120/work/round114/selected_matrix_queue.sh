#!/usr/bin/env bash
set -euo pipefail
cd /home/boomy/s10_low_speed
previous_pid=${1:?initial matrix process PID required}
while test -d "/proc/$previous_pid"; do sleep 5; done
test -f results/round114_initial_matrix/matrix.json
exec bash round114/launch_matrix.sh round114_smooth199
