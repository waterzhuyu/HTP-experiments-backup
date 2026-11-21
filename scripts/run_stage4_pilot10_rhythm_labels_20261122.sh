#!/usr/bin/env bash
set -euo pipefail
cd /workspace/guozuyu/HTP-full-reproduction-20261113
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
attempt="$1"
[[ "$attempt" =~ ^[1-9][0-9]*$ ]]
for city in chengdu porto; do
  case "$city" in
    chengdu) sha=f95c9bf0dc532c90307a7dc4cddb182fb26a2a85240651183f88badfe32bc7a2 ;;
    porto) sha=dc273e97f4254a056f235f5a09f830a9a313f70fbbfb18c0fe5054303eeccf78 ;;
  esac
  name="stage4_${city}_pilot10_rhythm_labels_seed42_20261122_attempt$attempt"
  (
    set -C
    nice -n 10 ionice -c 3 uv run --frozen python -m htp_reproduction.stage4_pilot10_rhythm_labels \
      --city "$city" --manifest "artifacts/pilot10/stage234_${city}_pilot10_population_seed42_attempt1" \
      --prior "artifacts/diagnostics/stage3_${city}_e3prime_pilot10_train_prior_seed42_20261122_attempt2" \
      --prior-sha256 "$sha" --output "artifacts/diagnostics/$name" > "artifacts/logs/$name.log" 2>&1
  )
done
