#!/usr/bin/env bash
set -euo pipefail
cd /workspace/guozuyu/HTP-full-reproduction-20261113
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
attempt="$1"
corpus_pid="$2"
[[ "$attempt" =~ ^[1-9][0-9]*$ && "$corpus_pid" =~ ^[1-9][0-9]*$ ]]
for city in chengdu porto; do
  for arm in e3a e3c e3b; do
    name="stage4_${city}_${arm}_pilot10_od_corpus_seed42_20261122_attempt$attempt"
    folder="artifacts/stage4_tasks/$name"
    while true; do
      state=$(python3 -c 'import json,sys;from pathlib import Path;p=Path(sys.argv[1]);print(json.loads(p.read_text())["status"] if p.exists() else "queued")' "$folder/run.json")
      if [[ "$state" == completed ]]; then
        break
      fi
      if [[ "$state" == failed ]] || ! ps -p "$corpus_pid" -o args= | grep -Fq scripts/run_stage4_pilot10_od_corpora_20261122.sh; then
        printf 'OD corpus %s stopped in %s\n' "$name" "$state" >&2
        exit 1
      fi
      sleep 15
    done
    digest=$(sha256sum "$folder/run.json" | cut -d ' ' -f 1)
    nice -n 10 ionice -c 3 uv run --frozen python -m htp_reproduction.verify_stage4_pilot10_od_corpus \
      --corpus "$folder" --corpus-sha256 "$digest" --output "artifacts/checks/${name}_verified.json"
  done
done
python3 - "$attempt" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

attempt = sys.argv[1]
results = {}
for city in ('chengdu','porto'):
    arms = {}
    for variant in ('e3a','e3b','e3c'):
        path = Path(f'artifacts/checks/stage4_{city}_{variant}_pilot10_od_corpus_seed42_20261122_attempt{attempt}_verified.json')
        raw = path.read_bytes()
        record = json.loads(raw)
        if record['status'] != 'passed' or record['city'] != city or record['variant'] != 'E3-' + variant[-1]:
            raise SystemExit('OD arm receipt mismatch')
        arms[variant] = dict(sha256=hashlib.sha256(raw).hexdigest(), splits=record['splits'])
    for split in ('train','validation'):
        if len({v['splits'][split]['ordered_prompt_token_sha256'] for v in arms.values()}) != 1:
            raise SystemExit(f'Public prompt tokens differ across {city} {split} arms')
    results[city] = arms
output = Path(f'artifacts/checks/stage4_pilot10_six_od_corpora_prompt_match_attempt{attempt}.json')
with output.open('x') as f:
    json.dump(dict(status='passed', exact_prompt_token_match=True, results=results), f, indent=2, allow_nan=False)
    f.write('\n')
print(output)
PY
