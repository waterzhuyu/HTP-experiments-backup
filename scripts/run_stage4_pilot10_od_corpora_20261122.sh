#!/usr/bin/env bash
set -euo pipefail
cd /workspace/guozuyu/HTP-full-reproduction-20261113
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
attempt="$1"
condition_pid="$2"
[[ "$attempt" =~ ^[1-9][0-9]*$ && "$condition_pid" =~ ^[1-9][0-9]*$ ]]
for city in chengdu porto; do
  cond="artifacts/diagnostics/stage4_${city}_pilot10_od_conditions_seed42_20261122_attempt1"
  while true; do
    state=$(python3 -c 'import json,sys;from pathlib import Path;p=Path(sys.argv[1]);print(json.loads(p.read_text())["status"] if p.exists() else "queued")' "$cond/run.json")
    if [[ "$state" == completed ]]; then
      break
    fi
    if [[ "$state" == failed ]] || ! ps -p "$condition_pid" -o args= | grep -Fq scripts/run_stage4_pilot10_od_conditions_20261122.sh; then
      printf 'OD conditions for %s stopped in %s\n' "$city" "$state" >&2
      exit 1
    fi
    sleep 15
  done
  digest=$(sha256sum "$cond/run.json" | cut -d ' ' -f 1)
  for item in E3-a E3-c E3-b; do
    arm="${item/-/}"
    key="stage4_${city}_${arm,,}_pilot10_od_corpus_seed42_20261122_attempt$attempt"
    (
      set -C
      nice -n 10 ionice -c 3 uv run --frozen python -m htp_reproduction.stage4_pilot10_od_corpus \
        --city "$city" --variant "$item" --conditions "$cond" --conditions-sha256 "$digest" \
        --manifest "artifacts/pilot10/stage234_${city}_pilot10_population_seed42_attempt1" \
        --output "artifacts/stage4_tasks/$key" > "artifacts/logs/$key.log" 2>&1
    )
  done
done
