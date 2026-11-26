#!/usr/bin/env bash
# Engineer, train, independently certify, and score one E5 pilot10 arm.
set -euo pipefail
phase=all
case ${1-} in
    --check) phase=check; shift ;;
    --sft-only) phase=sft; shift ;;
    --infer-only) phase=infer; shift ;;
    --score-only) phase=score; shift ;;
esac
if [[ $# != 5 || ! $1 =~ ^(chengdu|porto)$ ||
      ! $2 =~ ^(road_only|rule_gap0s|rule_gap15s|rule_gap30s|rule_gap60s)$ ||
      ! $3 =~ ^(given_route|destination)$ || ! $4 =~ ^[0-9]+$ ||
      ! $5 =~ ^[a-zA-Z0-9_]+$ ]]; then
    printf 'Usage: %s [--check|--sft-only|--infer-only|--score-only] CITY LAYOUT TASK PHYSICAL_GPU ATTEMPT\n' "$0" >&2
    exit 2
fi
cd "$(dirname "$0")/.."
test -z "$(git status --porcelain)"

city=$1
layout=$2
task=$3
gpu=$4
attempt=$5
stem="stage3_${city}_e5_${layout}_pilot10_${task}"
pre="artifacts/checks/${stem}_sft_cpu_preflight_seed42_attempt1"
val="artifacts/checks/${stem}_val_input_preflight_seed42_20261122_attempt1"
host=${E5_RULE_HOST:-4090s}
case $host in
    4090s|3090s) ;;
    *) printf 'Unsupported E5 rule host: %s\n' "$host" >&2; exit 2 ;;
esac
name="${stem}_math_${host}_seed42_$attempt"
engineering="artifacts/checks/${name}_engineering"
fit="artifacts/runs/$city/${name}_sft"
terminal="artifacts/checks/${name}_sft_terminal.json"
infer="artifacts/inference/${name}_val"
score="artifacts/diagnostics/${name}_val_score"

digest() { sha256sum "$1" | cut -d' ' -f1; }
pre_sha=$(digest "$pre/run.json")
jq -e --arg city "$city" --arg layout "$layout" --arg task "$task" '
 .kind == "stage3_e5_pilot10_sft_cpu_preflight" and .status == "completed"
 and .city == $city and .layout == $layout and .task == $task and .seed == 42
 and .data_fraction == 0.1 and .test_dispatch_allowed == false
' "$pre/run.json" >/dev/null
jq -e --arg sha "$pre_sha" --arg city "$city" --arg layout "$layout" --arg task "$task" '
 .kind == "stage3_e5_pilot10_val" and .status == "completed" and .mode == "preflight"
 and .city == $city and .layout == $layout and .task == $task and .seed == 42
 and .preflight_sha256 == $sha and .validation_model_calls == 0 and .test_dispatch_allowed == false
' "$val/run.json" >/dev/null
case $phase in
    infer) outputs=("$infer") ;;
    score) outputs=("$score") ;;
    *) outputs=("$engineering" "$fit" "$terminal" "$infer" "$score") ;;
esac
for path in "${outputs[@]}"; do
    if [[ -e "$path" || -e "artifacts/logs/${path##*/}.log" ]]; then
        printf 'Use an independent attempt because %s or its launch log already exists.\n' "$path" >&2
        exit 2
    fi
done

if [[ $phase == check ]]; then
    printf 'E5 frozen inputs passed for %s %s %s.\nTraining path %s\nInference path %s\n' "$city" "$layout" "$task" "$fit" "$infer"
    exit 0
fi

export TOKENIZERS_PARALLELISM=false
mkdir -p artifacts/logs
if [[ $phase != score ]]; then
    uv run --frozen python - "$gpu" <<'PY'
import sys
from htp_reproduction.diagnose_pilot10_sft_replay import idle_unreserved
idle_unreserved(int(sys.argv[1]))
PY
fi
gpu_run() {
    CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
        uv run --frozen python -m "$@"
}
cpu_run() {
    CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        nice -n 10 ionice -c 3 uv run --frozen python -m "$@"
}
common=(--preflight "$pre" --preflight-sha256 "$pre_sha")
trainer=htp_reproduction.stage3_e5_pilot10_math_sft
validator=htp_reproduction.stage3_e5_pilot10_val
if [[ $phase == all || $phase == sft ]]; then
    printf 'E5 %s %s %s on GPU %s\n' "$city" "$layout" "$task" "$gpu"
    gpu_run "$trainer" "${common[@]}" --mode engineering --gpu "$gpu" --output "$engineering" \
        >"artifacts/logs/${engineering##*/}.log" 2>&1
    jq -e '.status == "completed" and .checkpoint_replay.passed' "$engineering/run.json" >/dev/null
    gpu_run "$trainer" "${common[@]}" --mode full --gpu "$gpu" \
        --engineering-run "$engineering" --engineering-sha256 "$(digest "$engineering/run.json")" --output "$fit" \
        >"artifacts/logs/${fit##*/}.log" 2>&1
    sft_sha=$(digest "$fit/run.json")
    cpu_run htp_reproduction.verify_stage3_e5_pilot10_math_sft --sft-run "$fit" --sft-sha256 "$sft_sha" --output "$terminal" \
        >"artifacts/logs/${terminal##*/}.log" 2>&1
    test "$(jq -er .status "$terminal")" = passed
fi
if [[ $phase == sft ]]; then exit 0; fi

sft_sha=$(digest "$fit/run.json")
proof=(--sft-run "$fit" --sft-sha256 "$sft_sha" --terminal "$terminal" --terminal-sha256 "$(digest "$terminal")")
if [[ $phase != score ]]; then
    gpu_run "$validator" "${common[@]}" "${proof[@]}" --mode infer --gpu "$gpu" --output "$infer" \
        >"artifacts/logs/${infer##*/}.log" 2>&1
    test "$(jq -er .status "$infer/run.json")" = completed
fi
if [[ $phase == infer ]]; then exit 0; fi

CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    nice -n 10 ionice -c 3 uv run --frozen python scripts/score_stage3_cached_vocab.py "$validator" \
    "${common[@]}" "${proof[@]}" --mode score --inference "$infer" \
    --inference-sha256 "$(digest "$infer/run.json")" --output "$score" \
    >"artifacts/logs/${score##*/}.log" 2>&1
test "$(jq -er .status "$score/run.json")" = completed
sha256sum "$score/run.json"
if [[ "$city" == porto && "$layout" == rule_gap0s ]]; then
    eq=artifacts/checks/stage3_e5_pilot10_rule_arm_input_equivalence_seed42_20261122_attempt1.json
    eq_sha=017b8db15627fa3a4ec30f5e76ff2cbe30b24461a1aedb1403957fac9f61f548
    workpoint="artifacts/diagnostics/stage3_porto_e5_equivalent_rules_pilot10_${task}_seed42_${attempt}.json"
    cpu_run htp_reproduction.stage3_e5_pilot10_equivalent_rules --task "$task" --equivalence "$eq" \
        --equivalence-sha256 "$eq_sha" --inference "$infer" --inference-sha256 "$(digest "$infer/run.json")" \
        --score "$score" --score-sha256 "$(digest "$score/run.json")" --output "$workpoint" \
        >"artifacts/logs/${workpoint##*/}.log" 2>&1
    test "$(jq -er .status "$workpoint")" = completed
    sha256sum "$workpoint"
fi
