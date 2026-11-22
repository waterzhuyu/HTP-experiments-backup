#!/usr/bin/env bash
# Start one independent 60-second E5 tokenizer fit on a truly idle 4090s slot.
set -euo pipefail
check_only=false
if [[ "${1-}" == --check ]]; then
    check_only=true
    shift
fi
if [[ $# != 3 || ! $1 =~ ^(chengdu|porto)$ || ! $2 =~ ^[0-9]+$ || ! $3 =~ ^[a-zA-Z0-9_]+$ ]]; then
    printf 'Usage: bash %s [--check] CITY PHYSICAL_GPU ATTEMPT\n' "$0" >&2
    exit 2
fi
cd "$(dirname "$0")/.."
test -z "$(git status --porcelain)"
city=$1
gpu=$2
attempt=$3
layout=rule_gap60s
manifest="artifacts/pilot10/stage234_${city}_pilot10_population_seed42_attempt1"
cost="artifacts/stage3_e5/stage3_${city}_e5_pilot10_train_cost_seed42_attempt1"
terminal="artifacts/checks/stage3_${city}_e5_pilot10_train_cost_terminal_seed42_attempt1"
preflight="artifacts/checks/stage3_${city}_e5_rule_gap60s_pilot10_native_preflight_seed42_20261122_attempt1.json"
stem="stage3_${city}_e5_rule_gap60s_pilot10_tokenizer_seed42_${attempt}"
output="artifacts/runs/$city/$stem"
log="artifacts/logs/$stem.log"
digest() { sha256sum "$1" | cut -d' ' -f1; }
jq -e --arg city "$city" --arg m "$(digest "$manifest/run.json")" \
    --arg c "$(digest "$cost/run.json")" --arg t "$(digest "$terminal/run.json")" '
    .kind == "stage3_e5_pilot10_gap60_native_preflight" and .status == "completed"
    and .city == $city and .layout == "rule_gap60s" and .seed == 42 and .split == "train"
    and .test_dispatch_allowed == false and .actual_optimizer_updates == 0
    and .capacity.all_trips_fit_individually and .changed_tuple_counts_vs_gap0 > 0
    and .population_manifest_sha256 == $m and .cost_run_sha256 == $c and .cost_terminal_sha256 == $t
' "$preflight" >/dev/null
if [[ -e "$output" || -e "$log" ]]; then
    printf 'Use an independent attempt because %s or %s already exists.\n' "$output" "$log" >&2
    exit 2
fi
if [[ "$check_only" == true ]]; then
    printf 'Verified gap60 native TRAIN roots for %s. Output %s\n' "$city" "$output"
    exit 0
fi
read -r uuid memory util < <(nvidia-smi -i "$gpu" --query-gpu=uuid,memory.used,utilization.gpu \
    --format=csv,noheader,nounits | tr -d ' ' | tr ',' ' ')
jobs=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits)
if [[ "$util" != 0 || ! "$memory" =~ ^[0-9]+$ || "$jobs" == *"$uuid"* ]] || (( memory > 24 )); then
    printf 'GPU %s is occupied. No run started.\n' "$gpu" >&2
    exit 3
fi
mkdir -p artifacts/logs
set -o noclobber
export CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1
uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_training \
    --city "$city" --layout "$layout" --manifest "$manifest" --cost-run "$cost" --cost-terminal "$terminal" \
    --gpu "$gpu" --output "$output" >"$log" 2>&1
test "$(jq -er .status "$output/run.json")" = completed
sha256sum "$output/run.json"
