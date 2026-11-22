#!/usr/bin/env bash
set -euo pipefail
cd /workspace/guozuyu/HTP-full-reproduction-20261113
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
attempt="$1"
pid="$2"
[[ "$attempt" =~ ^[1-9][0-9]*$ && "$pid" =~ ^[1-9][0-9]*$ ]]
for city in chengdu porto; do
  for arm in e3a e3c e3b; do
    name="stage4_${city}_${arm}_pilot10_u_corpora_seed42_20261122_attempt$attempt"
    folder="artifacts/stage4_tasks/$name"
    while true; do
      state=$(python3 -c 'import json,sys;from pathlib import Path;p=Path(sys.argv[1]);print(json.loads(p.read_text())["status"] if p.exists() else "queued")' "$folder/run.json")
      if [[ "$state" == completed ]]; then
        break
      fi
      if [[ "$state" == failed ]] || ! ps -p "$pid" -o args= | grep -Fq scripts/run_stage4_pilot10_u_corpora_20261122.sh; then
        printf 'Understanding corpus %s exited at %s\n' "$name" "$state" >&2
        exit 1
      fi
      sleep 15
    done
    digest=$(sha256sum "$folder/run.json" | cut -d ' ' -f 1)
    nice -n 10 ionice -c 2 -n 7 uv run --frozen python -m htp_reproduction.verify_stage4_pilot10_u_corpus \
      --corpus "$folder" --corpus-sha256 "$digest" --output "artifacts/checks/${name}_verified.json"
  done
done
