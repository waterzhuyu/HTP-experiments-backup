#!/usr/bin/env bash
# Fit one Chengdu E2 arm, certify it, and evaluate it in Porto and Chengdu.
set -euo pipefail
check_only=false
if [[ "${1-}" == --check ]]; then
    check_only=true
    shift
fi
if [[ $# != 3 || ! $1 =~ ^(raw|factors)$ || ! $2 =~ ^[0-9]+$ || ! $3 =~ ^[a-zA-Z0-9_]+$ ]]; then
    printf 'Usage: %s [--check] REPRESENTATION PHYSICAL_GPU ATTEMPT\n' "$0" >&2
    exit 2
fi
cd "$(dirname "$0")/.."
test -z "$(git status --porcelain)"
rep=$1
gpu=$2
attempt=$3
device=$(nvidia-smi -i "$gpu" --query-gpu=name --format=csv,noheader)
case "$device" in
    *4090*) hardware=4090s ;;
    *3090*) hardware=3090s ;;
    *) printf 'Unsupported GPU %s\n' "$device" >&2; exit 2 ;;
esac
stem="stage3_e2_chengdu_${rep}_qwen_math_${hardware}_seed42_${attempt}"
corpus=artifacts/stage3_tasks/stage3_e2_pilot10_qwen_route_corpus_seed42_20261122_attempt1
corpus_sha=c193be55d003dad809f079e3302d8d82dff77b462ef8c3d3e11ed19224de6c26
porto=artifacts/diagnostics/stage4_porto_pilot10_od_conditions_seed42_20261122_attempt1
porto_sha=8590c1aa8a3d76ddc0f58b35e9cde9de2566a360b9f14aa15329d662963c11e5
chengdu=artifacts/diagnostics/stage4_chengdu_pilot10_od_conditions_seed42_20261122_attempt1
preflight="artifacts/checks/stage3_e2_chengdu_to_porto_${rep}_cross_city_preflight_seed42_20261122_attempt1"
if [[ "$hardware" == 3090s ]]; then
    preflight="artifacts/checks/stage3_e2_chengdu_to_porto_${rep}_preflight_3090s_seed42_20261122_attempt1"
fi
engineering="artifacts/checks/${stem}_engineering"
sft="artifacts/runs/chengdu/${stem}_sft"
terminal="artifacts/checks/${stem}_sft_terminal.json"

digest() {
    sha256sum "$1" | cut -d' ' -f1
}
test "$(digest "$corpus/run.json")" = "$corpus_sha"
test "$(digest "$porto/run.json")" = "$porto_sha"
chengdu_sha=$(digest "$chengdu/run.json")
jq -e --arg rep "$rep" --arg corpus "$corpus_sha" --arg conditions "$porto_sha" '
    .kind == "stage3_e2_pilot10_cross_city_eval" and .operation == "preflight" and .status == "completed"
    and .contract.representation == $rep and .contract.source_domain == "chengdu"
    and .contract.target_domain == "porto" and .contract.requested == 2422 and .all_ods_reachable == true
    and .corpus_sha256 == $corpus and .conditions_sha256 == $conditions and .test_dispatch_allowed == false
' "$preflight/run.json" >/dev/null
for path in "$engineering" "$sft" "$terminal" "artifacts/inference/${stem}_porto_val" \
    "artifacts/inference/${stem}_chengdu_val" "artifacts/diagnostics/${stem}_porto_score" \
    "artifacts/diagnostics/${stem}_chengdu_score"; do
    if [[ -e "$path" || -e "artifacts/logs/${path##*/}.log" ]]; then
        printf 'Use a new attempt ID because %s has an existing output or log.\n' "$path" >&2
        exit 2
    fi
done

if [[ "$hardware" == 3090s ]]; then
    test "$rep" = raw
    local_preflight=artifacts/checks/stage3_e2_chengdu_to_chengdu_raw_preflight_3090s_seed42_20261122_attempt1
    train_preflight=artifacts/checks/stage3_e2_chengdu_raw_qwen_math_3090s_seed42_20261122_preflight_attempt1
    jq -e --arg corpus "$corpus_sha" --arg conditions "$chengdu_sha" '
        .kind == "stage3_e2_pilot10_qwen_route_eval" and .operation == "preflight" and .status == "completed"
        and .domain == "chengdu" and .representation == "raw" and .decode == "graph"
        and .requested == 2605 and .corpus_sha256 == $corpus and .conditions_sha256 == $conditions
        and .test_dispatch_allowed == false
    ' "$local_preflight/run.json" >/dev/null
    jq -e --arg corpus "$corpus_sha" '
        .kind == "stage3_e2_pilot10_qwen_route_sft" and .mode == "preflight" and .status == "completed"
        and .domain == "chengdu" and .representation == "raw"
        and .budget.samples == 51653 and .budget.total_updates == 1616
        and .corpus_sha256 == $corpus and .test_dispatch_allowed == false
    ' "$train_preflight/run.json" >/dev/null
fi
if [[ "$check_only" == true ]]; then
    printf 'Frozen E2 inputs passed for Chengdu %s on %s.\nTraining path %s\n' "$rep" "$hardware" "$sft"
    exit 0
fi

export TOKENIZERS_PARALLELISM=false
mkdir -p artifacts/logs
uv run --frozen python - "$gpu" <<'PY'
import sys
from htp_reproduction.diagnose_pilot10_sft_replay import idle_unreserved
idle_unreserved(int(sys.argv[1]))
PY
gpu_run() {
    CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
        uv run --frozen python -m "$@"
}
cpu_run() {
    CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        nice -n 10 ionice -c 3 uv run --frozen python -m "$@"
}
common=(--representation "$rep" --corpus "$corpus" --corpus-sha256 "$corpus_sha")
trainer=htp_reproduction.stage3_e2_pilot10_route_sft
printf 'E2 Chengdu %s engineering and SFT on GPU %s\n' "$rep" "$gpu"
gpu_run "$trainer" "${common[@]}" --domain chengdu --gpu "$gpu" --mode engineering \
    --output "$engineering" >"artifacts/logs/${engineering##*/}.log" 2>&1
gpu_run "$trainer" "${common[@]}" --domain chengdu --gpu "$gpu" --mode full \
    --engineering-run "$engineering" --output "$sft" >"artifacts/logs/${sft##*/}.log" 2>&1
test "$(jq -er .status "$sft/run.json")" = completed
sft_sha=$(digest "$sft/run.json")
cpu_run htp_reproduction.verify_stage3_e2_pilot10_route_sft --sft-run "$sft" --sft-sha256 "$sft_sha" \
    --engineering-run "$engineering" --output "$terminal" >"artifacts/logs/${terminal##*/}.log" 2>&1
test "$(jq -er .status "$terminal")" = passed
terminal_sha=$(digest "$terminal")

wait_inference_gpu() {
    local deadline=$((SECONDS + 21600))
    local uuid memory util jobs
    while (( SECONDS < deadline )); do
        read -r uuid memory util < <(nvidia-smi -i "$gpu" --query-gpu=uuid,memory.used,utilization.gpu             --format=csv,noheader,nounits | tr -d ' ' | tr ',' ' ')
        jobs=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits)
        if [[ "$util" == 0 && "$memory" =~ ^[0-9]+$ && "$jobs" != *"$uuid"* ]] && (( memory <= 24 )); then
            return
        fi
        sleep 30
    done
    printf 'No idle GPU %s before the E2 VAL deadline.\n' "$gpu" >&2
    return 3
}

evaluate() {
    local target=$1 module=$2
    shift 2
    local inference="artifacts/inference/${stem}_${target}_val"
    local score="artifacts/diagnostics/${stem}_${target}_score"
    wait_inference_gpu
    printf 'E2 Chengdu %s to %s VAL\n' "$rep" "$target"
    gpu_run "$module" "${common[@]}" "$@" --operation infer \
        --sft-run "$sft" --sft-sha256 "$sft_sha" --terminal "$terminal" --terminal-sha256 "$terminal_sha" \
        --gpu "$gpu" --output "$inference" >"artifacts/logs/${inference##*/}.log" 2>&1
    test "$(jq -er .status "$inference/run.json")" = completed
    if [[ "$hardware" == 3090s ]]; then
        printf 'Portable E2 inference ready at %s\n' "$inference"
        return
    fi
    cpu_run "$module" "${common[@]}" "$@" --operation score \
        --predictions "$inference" --predictions-sha256 "$(digest "$inference/run.json")" \
        --output "$score" >"artifacts/logs/${score##*/}.log" 2>&1
    test "$(jq -er .status "$score/run.json")" = completed
    sha256sum "$score/run.json"
}
evaluate porto htp_reproduction.stage3_e2_pilot10_cross_city_eval \
    --conditions "$porto" --conditions-sha256 "$porto_sha" \
    --preflight "$preflight/run.json" --preflight-sha256 "$(digest "$preflight/run.json")"
evaluate chengdu htp_reproduction.stage3_e2_pilot10_route_eval \
    --domain chengdu --decode graph --conditions "$chengdu" --conditions-sha256 "$chengdu_sha"
