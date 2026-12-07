#!/usr/bin/env bash
set -euo pipefail
root=/home/boomy/s10_low_speed
export PYTHONPATH="$root/round60:$root${PYTHONPATH:+:$PYTHONPATH}"
exec bash "$root/run_remote.sh" "$root/round60/s10_round60.py" "$@"
