#!/usr/bin/env bash
set -euo pipefail
cd /workspace/guozuyu/HTP-full-reproduction-20261113
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
extractor_pid=${1:-}
if [[ -n "$extractor_pid" ]]; then
  [[ "$extractor_pid" =~ ^[0-9]+$ ]]
  grep -zFxq scripts/run_e_detail_pilot10_features_20261122.sh "/proc/$extractor_pid/cmdline"
  start=$(awk '{print $22}' "/proc/$extractor_pid/stat")
  printf 'Waiting for feature launcher PID %s (start ticks %s)\n' "$extractor_pid" "$start"
  while [[ -r "/proc/$extractor_pid/stat" ]] &&
        awk -v start="$start" '$3 != "Z" && $22 == start {live=1} END {exit !live}' "/proc/$extractor_pid/stat"; do
    sleep 20
  done
fi
failed=0
for city in chengdu porto; do
  features=artifacts/diagnostics/stage3_${city}_e_detail_pilot10_features_seed42_20261122_attempt1
  out=artifacts/diagnostics/stage3_${city}_e_detail_pilot10_heads_seed42_20261122_attempt1
  if ! digest=$(python3 - "$features/run.json" "$city" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

raw = Path(sys.argv[1]).read_bytes()
record = json.loads(raw)
if (record['status'] != 'completed' or record['city'] != sys.argv[2]
        or any(x['status'] != 'completed' for x in record['splits'].values())):
    raise SystemExit('Feature cache is not complete for ' + sys.argv[2])
print(hashlib.sha256(raw).hexdigest())
PY
  ); then
    failed=1
    continue
  fi
  log="artifacts/logs/${out##*/}.log"
  (
    set -C
    uv run --frozen python -m htp_reproduction.stage3_e_detail_pilot10_train \
      --city "$city" --features "$features" --features-sha256 "$digest" --output "$out" > "$log" 2>&1
  ) || failed=1
done
exit "$failed"
