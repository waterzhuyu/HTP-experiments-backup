#!/usr/bin/env bash
# Paired generation with original and shuffled conditions from one terminal H4 adapter.
set -euo pipefail
phase=all
case ${1-} in
    --check) phase=check; shift ;;
    --infer-only) phase=infer; shift ;;
    --score-only) phase=score; shift ;;
esac
if [[ $# != 7 || ! $1 =~ ^(chengdu|porto)$ || ! $2 =~ ^E3-[abc]$ ||
      ! $3 =~ ^(given_route|origin_destination)$ ||
      ! $4 =~ ^(g_only|u_only|joint_1_1|joint_2_1|joint_1_2)$ ||
      ! $5 =~ ^[0-9]+$ || ! $6 =~ ^[a-zA-Z0-9_]+$ || ! $7 =~ ^[a-zA-Z0-9_]+$ ]]; then
    printf 'Usage: %s [--check|--infer-only|--score-only] CITY E3_VARIANT TASK ARM PHYSICAL_GPU TRAIN_ATTEMPT ATTEMPT\n' "$0" >&2
    exit 2
fi
cd "$(dirname "$0")/.."
test -z "$(git status --porcelain)"

city=$1
variant=$2
task=$3
arm=$4
gpu=$5
train_attempt=$6
attempt=$7
layout=${variant,,}
layout=${layout/-/}
input="stage4_${city}_${layout}_pilot10"
packet="artifacts/stage4_train_packets/${input}_train_packet_seed42_20261122_attempt1"
preflight="artifacts/checks/stage4_${city}_pilot10_condition_shuffle_seed42_20261122_attempt3"
train="artifacts/runs/$city/${input}_${arm}_${train_attempt}_sft"
terminal="artifacts/checks/${input}_${arm}_${train_attempt}_sft_terminal.json"
stem="${input}_${arm}_${train_attempt}_condition_${task}_${attempt}"
inference="artifacts/inference/$stem"
score="artifacts/diagnostics/${stem}_scored"

digest() {
    sha256sum "$1" | cut -d' ' -f1
}

packet_sha=$(digest "$packet/run.json")
preflight_sha=$(digest "$preflight/run.json")
case "$phase" in
    infer) outputs=("$inference") ;;
    score) outputs=("$score") ;;
    *) outputs=("$inference" "$score") ;;
esac
for path in "${outputs[@]}"; do
    if [[ -e "$path" || -e "artifacts/logs/${path##*/}.log" ]]; then
        printf 'Use a new attempt ID because %s has an existing output or log.\n' "$path" >&2
        exit 2
    fi
done
jq -e --arg city "$city" --arg variant "$variant" --arg task "$task" '
    .status == "completed" and .kind == "stage4_pilot10_condition_shuffle_plan"
    and .city == $city and .seed == 42 and .split == "validation"
    and .validation_model_calls == 0 and .test_dispatch_allowed == false
    and .tasks[$task].rows > 0 and .sources[$variant].packet_sha256 != null
' "$preflight/run.json" >/dev/null
if [[ $phase != score ]]; then
    jq -e --arg city "$city" --arg variant "$variant" --arg arm "$arm" --arg packet "$packet_sha" '
        .status == "completed" and .city == $city and .variant == $variant and .arm == $arm
        and .contract.packet_sha256 == $packet and .test_dispatch_allowed == false
        and (.contract | has("backbone_initialization") or has("token_initialization") or has("continuous_inputs") | not)
    ' "$train/run.json" >/dev/null
    jq -e --arg train "$(realpath "$train")" --arg sha "$(digest "$train/run.json")" '
        .kind == "stage4_pilot10_joint_sft_terminal" and .status == "passed" and .test_dispatch_allowed == false
        and .sft_run == $train and .sft_run_sha256 == $sha
    ' "$terminal" >/dev/null
    terminal_sha=$(digest "$terminal")
fi
if [[ $phase == check ]]; then
    printf 'H4 condition adapter and plan checked: %s %s %s\n' "$city" "$variant" "$task"
    exit 0
fi

mkdir -p artifacts/logs
if [[ $phase != score ]]; then
    uv run --frozen python - "$gpu" <<'PY'
import sys
from htp_reproduction.diagnose_pilot10_sft_replay import idle_unreserved
idle_unreserved(int(sys.argv[1]))
PY
    export TOKENIZERS_PARALLELISM=false
    CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
        uv run --frozen python -m htp_reproduction.stage4_pilot10_condition_infer \
        --task "$task" --variant "$variant" --plan "$preflight" --plan-sha256 "$preflight_sha" \
        --train-packet "$packet" --terminal "$terminal" --terminal-sha256 "$terminal_sha" \
        --gpu "$gpu" --output "$inference" >"artifacts/logs/${inference##*/}.log" 2>&1
    test "$(jq -er .status "$inference/run.json")" = completed
fi
if [[ $phase == infer ]]; then exit 0; fi

CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    nice -n 10 ionice -c 3 uv run --frozen python -m htp_reproduction.stage4_pilot10_condition_score \
    --inference "$inference" --inference-sha256 "$(digest "$inference/run.json")" \
    --output "$score" >"artifacts/logs/${score##*/}.log" 2>&1
test "$(jq -er .status "$score/run.json")" = completed
sha256sum "$score/run.json"
