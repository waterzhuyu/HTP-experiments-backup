#!/usr/bin/env bash
set -euo pipefail
cd /workspace/guozuyu/HTP-full-reproduction-20261113
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
pid="$1"
[[ "$pid" =~ ^[1-9][0-9]*$ ]]
for city in chengdu porto; do
  u="artifacts/checks/stage4_${city}_e3a_pilot10_u_corpora_seed42_20261122_attempt1_verified.json"
  od="artifacts/checks/stage4_${city}_e3a_pilot10_od_corpus_seed42_20261122_attempt1_verified.json"
  until [[ -r "$u" && -r "$od" ]]; do
    if ! ps -p "$pid" -o args= | grep -Fq scripts/verify_stage4_pilot10_u_corpora_20261122.sh; then
      printf 'Cannot prepare %s task schedules without both terminal receipts\n' "$city" >&2
      exit 1
    fi
    sleep 15
  done
  n=$(python3 -c 'import json,sys; q=json.load(open(sys.argv[1])); assert q["status"]=="passed"; print(q["splits"]["train"]["destination"]["requested"])' "$u")
  uv run --frozen python -m htp_reproduction.stage4_pilot10_joint_preflight \
    --city "$city" --variant E3-a \
    --u-verification "$u" --u-verification-sha256 "$(sha256sum "$u" | cut -d ' ' -f 1)" \
    --od-verification "$od" --od-verification-sha256 "$(sha256sum "$od" | cut -d ' ' -f 1)" \
    --examples-per-epoch "$((6*((n+5)/6)))" --effective-batch 64 --epochs 2 \
    --output "artifacts/diagnostics/stage4_${city}_e3a_pilot10_joint_schedule_seed42_20261122_attempt1"
done
