#!/usr/bin/env bash
# Run both E4 VAL tasks using an independently verified student adapter.
set -euo pipefail
if [[ $# != 7 || ! $1 =~ ^(chengdu|porto)$ ||
      ! $2 =~ ^(baseline|distill|distill_weak)$ || $5 != --gpu ||
      ! $6 =~ ^[0-9]+$ || ! $7 =~ ^[a-zA-Z0-9_]+$ ]]; then
    echo "Usage: bash $0 CITY ARM SFT_RUN TERMINAL --gpu PHYSICAL_GPU ATTEMPT" >&2
    exit 2
fi
cd "$(dirname "$0")/.."
test -z "$(git status --porcelain)"

city=$1
arm=$2
sft=$3
terminal=$4
gpu=$6
attempt=$7
packet="artifacts/stage3_tasks/stage3_${city}_e4_pilot10_train_packet_seed42_20261122_attempt1"
prefix="stage3_${city}_e4_pilot10_${arm}"
tasks=(next_road given_route)

digest() {
    sha256sum "$1" | cut -d' ' -f1
}
sft_sha=$(digest "$sft/run.json")
terminal_sha=$(digest "$terminal")
packet_sha=$(digest "$packet/run.json")
jq -e --arg city "$city" --arg arm "$arm" --arg packet_sha "$packet_sha" '
    .kind == "stage3_e4_pilot10_student_sft" and .status == "completed"
    and .mode == "full" and .city == $city and .arm == $arm
    and .packet_sha256 == $packet_sha
' "$sft/run.json" >/dev/null
jq -e --arg sft_sha "$sft_sha" '
    .status == "passed" and .source_run_sha256 == $sft_sha
' "$terminal" >/dev/null

mkdir -p artifacts/logs
for task in "${tasks[@]}"; do
    stem="${prefix}_${task}_val_seed42_20261122_${attempt}"
    for path in "artifacts/inference/$stem" "artifacts/diagnostics/${stem}_scored" \
                "artifacts/logs/$stem.log" "artifacts/logs/${stem}_scored.log"; do
        if [[ -e "$path" ]]; then
            printf 'Use a new attempt ID because %s exists.\n' "$path" >&2
            exit 2
        fi
    done
done

export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
for task in "${tasks[@]}"; do
    stem="${prefix}_${task}_val_seed42_20261122_${attempt}"
    predictions="artifacts/inference/$stem"
    score="artifacts/diagnostics/${stem}_scored"
    shared=(--task "$task" --arm "$arm" --packet "$packet" --packet-sha256 "$packet_sha")
    CUDA_VISIBLE_DEVICES="$gpu" uv run --frozen python -m htp_reproduction.stage3_e4_pilot10_eval \
        --operation infer "${shared[@]}" --gpu "$gpu" --sft-run "$sft" --sft-sha256 "$sft_sha" \
        --terminal "$terminal" --terminal-sha256 "$terminal_sha" --output "$predictions" \
        >"artifacts/logs/$stem.log" 2>&1
    test "$(jq -r '.status' "$predictions/run.json")" = completed
    CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        uv run --frozen python -m htp_reproduction.stage3_e4_pilot10_eval \
        --operation score "${shared[@]}" --predictions "$predictions" \
        --predictions-sha256 "$(digest "$predictions/run.json")" --output "$score" \
        >"artifacts/logs/${stem}_scored.log" 2>&1
    test "$(jq -r '.status' "$score/run.json")" = completed
    sha256sum "$score/run.json"
done
