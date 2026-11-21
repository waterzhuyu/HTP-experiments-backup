#!/usr/bin/env bash
set -euo pipefail
cd /workspace/guozuyu/HTP-full-reproduction-20261113
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
attempt="$1"
[[ "$attempt" =~ ^[1-9][0-9]*$ ]]
for city in chengdu porto; do
  stem="stage4_${city}_pilot10_od_conditions_seed42_20261122_attempt$attempt"
  (
    set -C
    nice -n 10 ionice -c 3 uv run --frozen python -m htp_reproduction.stage4_pilot10_od_conditions \
       --city "$city" --manifest "artifacts/pilot10/stage234_${city}_pilot10_population_seed42_attempt1" \
       --output "artifacts/diagnostics/$stem" > "artifacts/logs/$stem.log" 2>&1
  )
done
