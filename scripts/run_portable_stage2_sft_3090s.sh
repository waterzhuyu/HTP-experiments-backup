#!/usr/bin/env bash
# Real per-arm engineering, full selected-TRAIN fitting, then CPU terminal audit.
set -euo pipefail
cd /workspace/guozuyu/HTP-full-reproduction-20261113
city="${1:?city}"
variant="${2:?E3 variant}"
task="${3:?task}"
gpu="${4:?idle physical GPU index}"
backend="${5:?verified candidate SDPA backend}"
attempt="${6:?new attempt number}"
case "$city:$variant:$task:$backend" in
    chengdu:E3-[abc]:given_route:math|chengdu:E3-[abc]:destination:math|porto:E3-[abc]:given_route:math|porto:E3-[abc]:destination:math) ;;
    *) printf '%s\n' 'Expected a supported pilot10 arm and the math SDPA candidate' >&2; exit 2 ;;
esac
[[ "$gpu" =~ ^[0-9]+$ && "$attempt" =~ ^[1-9][0-9]*$ ]]
host_tag="${STAGE2_HOST_TAG:-3090s}"
case "$host_tag" in
    3090s|4090s) ;;
    *) printf '%s\n' 'Expected 3090s or 4090s for STAGE2_HOST_TAG' >&2; exit 2 ;;
esac
slug="${variant,,}"
tag="stage2_${city}_${slug/-/}_${task}_pilot10_portable_${backend}_${host_tag}_seed42"
engineering="artifacts/checks/${tag}_engineering_attempt${attempt}"
full="artifacts/runs/${city}/${tag}_sft_attempt${attempt}"
terminal="artifacts/checks/${tag}_sft_terminal_attempt${attempt}.json"
for path in "$engineering" "$full" "$terminal"; do test ! -e "$path"; done
snapshot=artifacts/portable_sft/e3_all_tasks_20261121_attempt2/transfer_manifest.json
digest=f8a94199924be097c8a3c89e3c8f9e898548b9db61ef5fb47e3a72055850dcdf
common=(--city "$city" --variant "$variant" --task "$task" --sdpa-backend "$backend"
        --snapshot "$snapshot" --snapshot-sha256 "$digest" --gpu "$gpu")
mkdir -p artifacts/logs
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="$gpu"
uv run --frozen python -m htp_reproduction.stage2_pilot10_portable_sft_run "${common[@]}" \
    --mode engineering --output "$engineering" > "artifacts/logs/${engineering##*/}.log" 2>&1
uv run --frozen python -m htp_reproduction.stage2_pilot10_portable_sft_run "${common[@]}" \
    --mode full --engineering-run "$engineering" --output "$full" > "artifacts/logs/${full##*/}.log" 2>&1
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    uv run --frozen python -m htp_reproduction.verify_stage2_pilot10_portable_sft --sft-run "$full" \
    --snapshot "$snapshot" --snapshot-sha256 "$digest" --output "$terminal" > "artifacts/logs/${terminal##*/}.log" 2>&1
