#!/usr/bin/env bash
set -euo pipefail
cd /home/boomy/s10_low_speed
export S10_MOTION_FOCUSED=1
exec bash round114/launch_sota.sh combined round115_motion 256 300 20
