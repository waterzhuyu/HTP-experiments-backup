#!/usr/bin/env bash
# Fit, verify and generate with an E3-a E4 student, then score on the native decoder host.
set -euo pipefail

usage() {
    printf 'Usage: bash %s {check|train|infer|train-infer} CITY ARM ATTEMPT GPU [FEATURES]\n' "$0" >&2
    printf '       bash %s score CITY ARM ATTEMPT\n' "$0" >&2
    exit 2
}

[[ $# -ge 4 && $1 =~ ^(check|train|infer|train-infer|score)$ && $2 =~ ^(chengdu|porto)$ &&
   $3 =~ ^(baseline|distill|distill_weak)$ && $4 =~ ^[A-Za-z0-9_]+$ ]] || usage
operation=$1
city=$2
arm=$3
attempt=$4
shift 4
extra=()
if [[ $operation == score ]]; then
    [[ $# == 0 ]] || usage
else
    [[ $# -ge 1 && $1 =~ ^[0-9]+$ ]] || usage
    gpu=$1
    shift
    if [[ $arm == baseline ]]; then
        [[ $# == 0 ]] || usage
    else
        [[ $# == 1 ]] || usage
        features=$1
    fi
fi

cd "$(dirname "$0")/.."
test -z "$(git status --porcelain)"

stem="stage3_${city}_e4_pilot10_e3a"
packet="artifacts/stage3_tasks/${stem}_train_packet_seed42_20261122_attempt1"
val_packet="artifacts/stage4_val_packets/stage4_${city}_e3a_pilot10_val_prompts_seed42_20261122_attempt2"
preflight="artifacts/checks/${stem}_val_preflight_seed42_20261122_attempt2"
run="${stem}_${arm}_seed42_20261122_$attempt"
sft="artifacts/runs/$city/${run}_student"
terminal="artifacts/checks/${run}_student_terminal.json"
predictions="artifacts/inference/${run}_val"
scored="artifacts/diagnostics/${run}_val_scored"
logs="artifacts/logs/$run"

digest() {
    sha256sum "$1" | cut -d' ' -f1
}
new_paths() {
    for name in "$@"; do
        if [[ -e $name || -L $name ]]; then
            printf 'Attempt already has an artifact at %s\n' "$name" >&2
            exit 2
        fi
    done
}

train_sha=$(digest "$packet/run.json")
val_sha=$(digest "$val_packet/run.json")
common=(--train-packet "$packet" --train-packet-sha256 "$train_sha"
        --val-packet "$val_packet" --val-packet-sha256 "$val_sha")
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
mkdir -p artifacts/logs

if [[ $operation == score ]]; then
    new_paths "$scored" "${logs}_score.log"
    CUDA_VISIBLE_DEVICES='' uv run --frozen python -m htp_reproduction.stage3_e4_pilot10_e3a_val \
        --operation score --arm "$arm" "${common[@]}" --predictions "$predictions" \
        --predictions-sha256 "$(digest "$predictions/run.json")" --output "$scored" >"${logs}_score.log" 2>&1
    sha256sum "$scored/run.json"
    exit
fi

preflight_sha=$(digest "$preflight/run.json")
jq -e --arg city "$city" --arg train "$train_sha" --arg val "$val_sha" '
    .kind=="stage3_e4_pilot10_e3a_val" and .status=="completed" and .operation=="preflight"
    and .split=="validation" and .variant=="E3-a" and .city==$city
    and .test_dispatch_allowed==false and .type_evaluation_allowed==false
    and .train_packet_sha256==$train and .val_packet_sha256==$val
    and (.prompt_contract|keys)==["abnormal_stop","congestion","given_route","next_road"]
' "$preflight/run.json" >/dev/null
if [[ $arm != baseline ]]; then
    source_sha=$(jq -er '.teacher_inputs_sha256' "$packet/run.json")
    jq -e --arg city "$city" --arg input "$source_sha" '
        .kind=="stage3_e4_start_pilot10_frozen_features" and .status=="completed" and .mode=="full"
        and .city==$city and .split=="train" and .test_dispatch_allowed==false
        and .release_for_distillation==true and .labels_read==false and .inputs_sha256==$input
    ' "$features/run.json" >/dev/null
    extra=(--features "$features" --features-sha256 "$(digest "$features/run.json")")
fi
if [[ $operation == infer ]]; then
    new_paths "$predictions" "${logs}_val.log"
    jq -e --arg sft "$(digest "$sft/run.json")" --arg city "$city" --arg arm "$arm" '
        .kind=="stage3_e4_pilot10_e3a_student_sft_terminal" and .status=="passed"
        and .source_run_sha256==$sft and .city==$city and .arm==$arm
        and .variant=="E3-a" and .test_dispatch_allowed==false
    ' "$terminal" >/dev/null
else
    new_paths "$sft" "$terminal" "$predictions" "${logs}_sft.log" "${logs}_terminal.log" "${logs}_val.log"
fi
if [[ $operation == check ]]; then
    printf '%s %s E3-a train=%s val=%s preflight=%s\n' "$city" "$arm" "$train_sha" "$val_sha" "$preflight_sha"
    exit
fi

CUDA_VISIBLE_DEVICES="$gpu" uv run --frozen python -c \
    'import sys; from htp_reproduction.diagnose_pilot10_sft_replay import idle_unreserved; idle_unreserved(int(sys.argv[1]))' "$gpu"
if [[ $operation != infer ]]; then
    CUDA_VISIBLE_DEVICES="$gpu" uv run --frozen python -m htp_reproduction.stage3_e4_pilot10_e3a_sft \
        --mode full --arm "$arm" --gpu "$gpu" --packet "$packet" --packet-sha256 "$train_sha" \
        "${extra[@]}" --output "$sft" >"${logs}_sft.log" 2>&1
    sft_sha=$(digest "$sft/run.json")
    CUDA_VISIBLE_DEVICES='' uv run --frozen python -m htp_reproduction.verify_stage3_e4_pilot10_e3a_sft \
        --run "$sft" --run-sha256 "$sft_sha" --output "$terminal" >"${logs}_terminal.log" 2>&1
    test "$(jq -er .status "$terminal")" = passed
fi
if [[ $operation == train ]]; then
    sha256sum "$terminal"
    exit
fi

sft_sha=$(digest "$sft/run.json")
CUDA_VISIBLE_DEVICES="$gpu" uv run --frozen python -m htp_reproduction.stage3_e4_pilot10_e3a_val \
    --operation infer --arm "$arm" --gpu "$gpu" "${common[@]}" --preflight "$preflight" \
    --preflight-sha256 "$preflight_sha" --sft-run "$sft" --sft-sha256 "$sft_sha" \
    --terminal "$terminal" --terminal-sha256 "$(digest "$terminal")" --output "$predictions" >"${logs}_val.log" 2>&1
sha256sum "$predictions/run.json"
