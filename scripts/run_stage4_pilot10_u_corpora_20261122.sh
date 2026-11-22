#!/usr/bin/env bash
set -euo pipefail
cd /workspace/guozuyu/HTP-full-reproduction-20261113
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
attempt="$1"
[[ "$attempt" =~ ^[1-9][0-9]*$ ]]
for city in chengdu porto; do
  type="artifacts/diagnostics/stage4_${city}_pilot10_type_labels_seed42_20261122_attempt1"
  digest=$(python3 - "$type/run.json" "$city" <<'PY'
import hashlib,json,sys
from pathlib import Path
raw=Path(sys.argv[1]).read_bytes()
r=json.loads(raw)
if r['status']!='completed' or r['city']!=sys.argv[2]:
    raise SystemExit('Own completed type labels required')
print(hashlib.sha256(raw).hexdigest())
PY
  )
  for variant in E3-a E3-c E3-b; do
    arm="${variant/-/}"
    name="stage4_${city}_${arm,,}_pilot10_u_corpora_seed42_20261122_attempt$attempt"
    (
      set -C
      nice -n 10 ionice -c 2 -n 7 uv run --frozen python -m htp_reproduction.stage4_pilot10_u_corpus \
         --city "$city" --variant "$variant" --manifest "artifacts/pilot10/stage234_${city}_pilot10_population_seed42_attempt1" \
         --type-labels "$type" --type-labels-sha256 "$digest" --output "artifacts/stage4_tasks/$name" > "artifacts/logs/$name.log" 2>&1
    )
  done
done
