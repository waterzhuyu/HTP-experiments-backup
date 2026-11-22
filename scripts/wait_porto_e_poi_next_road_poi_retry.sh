#!/usr/bin/env bash
# Retry the independently certified Porto E3-c next-road POI arm on an idle GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
stem=stage3_porto_e_poi_pilot10_next_road_poi_math_4090s_seed42
sft=artifacts/runs/porto/"${stem}"_sft_attempt1
terminal=artifacts/checks/"${stem}"_sft_terminal_attempt1.json
predictions=artifacts/inference/"${stem}"_val_retry_attempt2
score=artifacts/diagnostics/"${stem}"_val_retry_attempt2_scored
sft_sha=ae999663e65d62a9835ffd10a661e7e915477941655d5aee7de0bf85bbc7af32
terminal_sha=c251ce1ca9b83996177e93d3647e142f7c2570342c1ba993b3d1c4a73bbcda14

test -z "$(git status --porcelain)"
test "$(sha256sum "$sft/run.json" | cut -d' ' -f1)" = "$sft_sha"
test "$(sha256sum "$terminal" | cut -d' ' -f1)" = "$terminal_sha"
jq -e --arg sha "$sft_sha" '.status == "passed" and .source_run_sha256 == $sha and
    .task == "next_road" and .arm == "poi" and .test_dispatch_allowed == false' "$terminal" >/dev/null
test ! -e "$predictions"
test ! -e "$score"
if [[ $# == 1 && $1 == --check ]]; then
    echo "Porto next-road POI retry is bound to the certified model"
    exit 0
fi
[[ $# == 0 ]]
exec {dispatch}>>artifacts/gpu_locks/stage3_porto_e_poi_next_road_poi_val_retry_attempt2.lock
flock -n "$dispatch"
echo "$(date -Iseconds) waiting for an idle 4090s GPU for the Porto next-road POI retry"
while true; do
    snap=$(nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits)
    jobs=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader)
    while IFS=, read -r gpu uuid memory util; do
        gpu=${gpu// /}; uuid=${uuid// /}; memory=${memory// /}; util=${util// /}
        if [[ "$util" != 0 || ! "$memory" =~ ^[0-9]+$ || "$jobs" == *"$uuid"* ]] || (( memory > 24 )); then
            continue
        fi
        if ! CUDA_VISIBLE_DEVICES='' uv run --frozen python -c \
            'import sys; from htp_reproduction.diagnose_pilot10_sft_replay import idle_unreserved; idle_unreserved(int(sys.argv[1]))' "$gpu"; then
            continue
        fi
        echo "$(date -Iseconds) starting next-road POI inference on GPU $gpu"
        bash scripts/run_porto_e_poi_pilot10_val_20261122.sh infer next_road poi "$sft" "$terminal" --gpu "$gpu" "$predictions"
        bash scripts/run_porto_e_poi_pilot10_val_20261122.sh score next_road poi "$predictions" "$score"
        exit
    done <<< "$snap"
    sleep 45
done
