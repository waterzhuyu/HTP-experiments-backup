#!/usr/bin/env bash
# Run both E4 VAL tasks with a verified student, optionally separating GPU and CPU hosts.
set -euo pipefail

infer=true
score=true
case "${1-}" in
    --infer-only) score=false; shift ;;
    --score-only) infer=false; shift ;;
esac

usage() {
    printf 'Usage: bash %s [--infer-only] CITY ARM SFT_RUN TERMINAL --gpu PHYSICAL_GPU ATTEMPT\n' "$0" >&2
    printf '       bash %s --score-only CITY ARM ATTEMPT\n' "$0" >&2
    exit 2
}
if [[ "$infer" == true ]]; then
    [[ $# == 7 && $5 == --gpu && $6 =~ ^[0-9]+$ ]] || usage
    sft=$3
    terminal=$4
    gpu=$6
    attempt=$7
else
    [[ $# == 3 ]] || usage
    attempt=$3
fi
[[ $1 =~ ^(chengdu|porto)$ && $2 =~ ^(baseline|distill|distill_weak)$ &&
   $attempt =~ ^[a-zA-Z0-9_]+$ ]] || usage
cd "$(dirname "$0")/.."
test -z "$(git status --porcelain)"

city=$1
arm=$2
packet="artifacts/stage3_tasks/stage3_${city}_e4_pilot10_train_packet_seed42_20261122_attempt1"
prefix="stage3_${city}_e4_pilot10_${arm}"
tasks=(next_road given_route)

digest() {
    sha256sum "$1" | cut -d' ' -f1
}
check_new() {
    for path in "$@"; do
        if [[ -e "$path" ]]; then
            printf 'Use a new attempt ID because %s exists.\n' "$path" >&2
            exit 2
        fi
    done
}
packet_sha=$(digest "$packet/run.json")
if [[ "$infer" == true ]]; then
    sft_sha=$(digest "$sft/run.json")
    terminal_sha=$(digest "$terminal")
    jq -e --arg city "$city" --arg arm "$arm" --arg packet_sha "$packet_sha" '
        .kind == "stage3_e4_pilot10_student_sft" and .status == "completed"
        and .mode == "full" and .city == $city and .arm == $arm
        and .packet_sha256 == $packet_sha
    ' "$sft/run.json" >/dev/null
    jq -e --arg sft_sha "$sft_sha" '
        .status == "passed" and .source_run_sha256 == $sft_sha
    ' "$terminal" >/dev/null
fi

mkdir -p artifacts/logs
for task in "${tasks[@]}"; do
    stem="${prefix}_${task}_val_seed42_20261122_${attempt}"
    if [[ "$infer" == true ]]; then
        check_new "artifacts/inference/$stem" "artifacts/logs/$stem.log"
    else
        jq -e --arg task "$task" --arg arm "$arm" --arg city "$city" --arg packet "$packet_sha" '
            .kind == "stage3_e4_pilot10_eval" and .operation == "infer" and .status == "completed"
            and .task == $task and .arm == $arm and .city == $city and .packet_sha256 == $packet
        ' "artifacts/inference/$stem/run.json" >/dev/null
    fi
    if [[ "$score" == true ]]; then
        check_new "artifacts/diagnostics/${stem}_scored" "artifacts/logs/${stem}_scored.log"
    fi
done

export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
set -o noclobber
for task in "${tasks[@]}"; do
    stem="${prefix}_${task}_val_seed42_20261122_${attempt}"
    predictions="artifacts/inference/$stem"
    scored="artifacts/diagnostics/${stem}_scored"
    shared=(--task "$task" --arm "$arm" --packet "$packet" --packet-sha256 "$packet_sha")
    if [[ "$infer" == true ]]; then
        CUDA_VISIBLE_DEVICES="$gpu" uv run --frozen python -m htp_reproduction.stage3_e4_pilot10_eval \
            --operation infer "${shared[@]}" --gpu "$gpu" --sft-run "$sft" --sft-sha256 "$sft_sha" \
            --terminal "$terminal" --terminal-sha256 "$terminal_sha" --output "$predictions" \
            >"artifacts/logs/$stem.log" 2>&1
        test "$(jq -r '.status' "$predictions/run.json")" = completed
    fi
    if [[ "$score" == true ]]; then
        CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
            uv run --frozen python -m htp_reproduction.stage3_e4_pilot10_eval \
            --operation score "${shared[@]}" --predictions "$predictions" \
            --predictions-sha256 "$(digest "$predictions/run.json")" --output "$scored" \
            >"artifacts/logs/${stem}_scored.log" 2>&1
        test "$(jq -r '.status' "$scored/run.json")" = completed
        sha256sum "$scored/run.json"
    fi
done
