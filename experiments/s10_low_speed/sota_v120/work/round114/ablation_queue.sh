#!/usr/bin/env bash
set -euo pipefail
cd /home/boomy/s10_low_speed
for variant in coverage smooth combined; do
  name="round114_${variant}"
  printf '%s START %s\n' "$(date --iso-8601=seconds)" "$name"
  bash round114/launch_sota.sh "$variant" "$name" 256 180 20 > "${name}.log" 2>&1
  test -f "runs/${name}/model_199.pt"
  test -f "runs/${name}/command_coverage.json"
  printf '%s COMPLETE %s\n' "$(date --iso-8601=seconds)" "$name"
done
