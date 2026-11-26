#!/usr/bin/env bash
# Re-evaluate a certified identical E3-c adapter with the E5 road_only VAL protocol.
set -euo pipefail
phase=all
case ${1-} in
    --check) phase=check; shift ;;
    --infer-only) phase=infer; shift ;;
    --score-only) phase=score; shift ;;
esac
if [[ $# != 6 || ! $1 =~ ^(chengdu|porto)$ || ! $2 =~ ^(given_route|destination)$ ||
      ! $5 =~ ^[0-9]+$ || ! $6 =~ ^[a-zA-Z0-9_]+$ ]]; then
    printf 'Usage: %s [--check|--infer-only|--score-only] CITY TASK E3_SFT_OR_VERIFIED_COPY E3_TERMINAL PHYSICAL_GPU ATTEMPT\n' "$0" >&2
    exit 2
fi
cd "$(dirname "$0")/.."
test -z "$(git status --porcelain)"

city=$1
task=$2
fit=$3
terminal=$4
gpu=$5
attempt=$6
inference_host=${E5_BASELINE_HOST-4090s}
[[ $inference_host =~ ^(4090s|3090s)$ ]] || exit 2
tag="stage3_${city}_e5_road_only_pilot10_${task}"
pre="artifacts/checks/${tag}_sft_cpu_preflight_seed42_attempt1"
equivalence="artifacts/checks/${tag}_e3c_equivalence_seed42_20261122_attempt1.json"
inference="artifacts/inference/${tag}_reuse_e3c_math_${inference_host}_seed42_${attempt}"
score="artifacts/diagnostics/${tag}_reuse_e3c_math_${inference_host}_seed42_${attempt}_score"
case $phase in
    infer) outputs=("$inference") ;;
    score) outputs=("$score") ;;
    *) outputs=("$inference" "$score") ;;
esac
for path in "${outputs[@]}"; do
    if [[ -e "$path" || -e "artifacts/logs/${path##*/}.log" ]]; then
        printf 'Use an independent attempt because %s or its launch log already exists.\n' "$path" >&2
        exit 2
    fi
done
digest() { sha256sum "$1" | cut -d' ' -f1; }
pre_sha=$(digest "$pre/run.json")
jq -e --arg city "$city" --arg task "$task" --arg pre "$pre_sha" '
 .kind == "stage3_e5_pilot10_road_baseline_equivalence" and .status == "passed" and .city == $city
 and .task == $task and .preflight_sha256 == $pre and .exact_all_columns and .test_dispatch_allowed == false
' "$equivalence" >/dev/null
fit_sha=$(digest "$fit/run.json")
jq -e --arg city "$city" --arg task "$task" --arg fit "$fit_sha" '
 .kind == "stage2_pilot10_portable_sft_terminal" and .status == "passed" and .city == $city
 and .task == $task and .source_run_sha256 == $fit and .variant == "E3-c" and .test_dispatch_allowed == false
' "$terminal" >/dev/null

if [[ $phase == check ]]; then
    printf 'E5 exact baseline ready: %s %s\n' "$city" "$task"
    exit 0
fi

mkdir -p artifacts/logs
if [[ $phase != score ]]; then
    uv run --frozen python - "$gpu" <<'PY'
import sys
from htp_reproduction.diagnose_pilot10_sft_replay import idle_unreserved
idle_unreserved(int(sys.argv[1]))
PY
fi
export TOKENIZERS_PARALLELISM=false
common=(--preflight "$pre" --preflight-sha256 "$pre_sha" --sft-run "$fit" --sft-sha256 "$fit_sha"
        --terminal "$terminal" --terminal-sha256 "$(digest "$terminal")"
        --baseline-equivalence "$equivalence" --baseline-equivalence-sha256 "$(digest "$equivalence")")
module=htp_reproduction.stage3_e5_pilot10_val
if [[ $phase != score ]]; then
    CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
        uv run --frozen python -m "$module" "${common[@]}" --mode infer --gpu "$gpu" --output "$inference" \
        >"artifacts/logs/${inference##*/}.log" 2>&1
    test "$(jq -er .status "$inference/run.json")" = completed
fi
if [[ $phase == infer ]]; then exit 0; fi

CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    nice -n 10 ionice -c 3 uv run --frozen python scripts/score_stage3_cached_vocab.py "$module" \
    "${common[@]}" --mode score \
    --inference "$inference" --inference-sha256 "$(digest "$inference/run.json")" --output "$score" \
    >"artifacts/logs/${score##*/}.log" 2>&1
test "$(jq -er .status "$score/run.json")" = completed
sha256sum "$score/run.json"
