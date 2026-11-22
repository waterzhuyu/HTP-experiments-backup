#!/usr/bin/env bash
# Run one selected E-quant arm through native distortion and given-route VAL.
set -euo pipefail
check=false
prepare=false
sft_only=false
fit=
fit_sha=
while [[ "${1-}" == --* ]]; do
    case "$1" in
        --check) check=true; shift ;;
        --prepare-only) prepare=true; shift ;;
        --sft-only) sft_only=true; shift ;;
        --native-fit)
            [[ $# -ge 3 && $3 =~ ^[0-9a-f]{64}$ ]] || exit 2
            fit=$2
            fit_sha=$3
            shift 3 ;;
        *) exit 2 ;;
    esac
done
if [[ $# != 7 || ! $1 =~ ^(chengdu|porto)$ || ! $2 =~ ^E3-[abc]$ ||
      ! $4 =~ ^[0-9a-f]{64}$ || ! $5 =~ ^(rq|vq512|fsq512)$ ||
      ! $6 =~ ^[0-9]+$ || ! $7 =~ ^[a-zA-Z0-9_]+$ ]]; then
    printf 'Usage: %s [--check] [--native-fit DIR SHA] [--prepare-only | --sft-only] CITY E3_VARIANT RQ_CORPUS RQ_SHA QUANTIZER PHYSICAL_GPU ATTEMPT\n' "$0" >&2
    exit 2
fi
cd "$(dirname "$0")/.."
test -z "$(git status --porcelain)"
if [[ "$prepare" == true && "$sft_only" == true ]]; then
    printf 'Choose one terminal phase per run.\n' >&2
    exit 2
fi
city=$1
variant=$2
control=$(realpath -e "$3")
control_sha=$4
quantizer=$5
gpu=$6
attempt=$7
layout=${variant,,}
layout=${layout/-/}
stem="stage3_equant_${city}_${layout}_${quantizer}_pilot10_seed42_${attempt}"
native_run="artifacts/runs/${city}/${stem}_tokenizer"
distortion="artifacts/diagnostics/${stem}_native_distortion"
candidate="artifacts/stage3_tasks/${stem}_given_route_corpus"
engineering="artifacts/checks/${stem}_engineering"
sft="artifacts/runs/${city}/${stem}_sft"
terminal="artifacts/checks/${stem}_sft_terminal.json"
inference="artifacts/inference/${stem}_val"
score="artifacts/diagnostics/${stem}_val_score"

digest() { sha256sum "$1" | cut -d' ' -f1; }
[[ "$control" == "$PWD/artifacts/stage3_tasks/"* ]]
test "$(digest "$control/run.json")" = "$control_sha"
jq -e --arg city "$city" --arg variant "$variant" '
    .kind == "stage3_equant_pilot10_given_route_corpus" and .status == "completed"
    and .quantizer == "rq" and .city == $city and .variant == $variant and .test_dispatch_allowed == false
' "$control/run.json" >/dev/null
manifest=$(jq -er '.population_manifest' "$control/run.json")
rq_run=$(jq -er '.model_provenance.training_run' "$control/run.json")
if [[ -n "$fit" ]]; then
    [[ "$quantizer" != rq ]]
    native_run=$(realpath -e "$fit")
    [[ "$native_run" == "$PWD/artifacts/runs/$city/"* ]]
    test "$(digest "$native_run/run.json")" = "$fit_sha"
    jq -e --arg city "$city" --arg variant "$variant" --arg arm "$quantizer" \
        --arg manifest "$manifest" --arg manifest_sha "$(digest "$manifest/run.json")" '
        .kind == "stage3_equant_pilot10_training" and .status == "completed" and .seed == 42
        and .city == $city and .variant == $variant and .quantizer == $arm and .test_dispatch_allowed == false
        and .manifest == $manifest and .manifest_sha256 == $manifest_sha
        and .completed_epochs == 100 and .optimizer_steps == 2600 and .gpu_hours > 0
    ' "$native_run/run.json" >/dev/null
fi
if [[ "$prepare" == true && -z "$fit" ]]; then
    printf 'CPU preparation requires a completed fitted VQ or FSQ model.\n' >&2
    exit 2
fi
paths=("$engineering" "$sft" "$terminal" "$inference" "$score")
if [[ "$quantizer" != rq && -z "$fit" ]]; then paths+=("$native_run" "$distortion" "$candidate"); fi
for path in "${paths[@]}"; do
    if [[ -e "$path" || -e "artifacts/logs/${path##*/}.log" ]]; then
        printf 'Use a new attempt ID because %s has an existing output or log.\n' "$path" >&2
        exit 2
    fi
done
if [[ "$check" == true ]]; then
    printf 'Verified %s %s %s. Native %s; corpus %s; VAL %s\n' "$city" "$variant" "$quantizer" "$native_run" "$candidate" "$score"
    exit 0
fi
export TOKENIZERS_PARALLELISM=false
mkdir -p artifacts/logs artifacts/gpu_locks
exec 9>"artifacts/gpu_locks/${stem}.lock"
flock -n 9
idle_gpu() {
    uv run --frozen python - "$gpu" <<'PY'
import sys
from htp_reproduction.diagnose_pilot10_sft_replay import idle_unreserved
idle_unreserved(int(sys.argv[1]))
PY
}
gpu_run() {
    CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
        uv run --frozen python -m "$@"
}
cpu_run() {
    CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        nice -n 10 ionice -c 3 uv run --frozen python -m "$@"
}

common=(--corpus "$control" --corpus-sha256 "$control_sha")
if [[ "$quantizer" != rq ]]; then
    if [[ -z "$fit" ]]; then
        idle_gpu
        printf 'E-quant native %s training on GPU %s\n' "$quantizer" "$gpu"
        gpu_run htp_reproduction.stage3_equant_pilot10_train --city "$city" --variant "$variant" \
            --quantizer "$quantizer" --gpu "$gpu" --manifest "$manifest" --output "$native_run" \
            >"artifacts/logs/${native_run##*/}.log" 2>&1
        test "$(jq -er .status "$native_run/run.json")" = completed
    fi
    native_sha=$(digest "$native_run/run.json")
    fitted=(--equant-run "$native_run" --equant-sha256 "$native_sha")
    if [[ ! -e "$distortion" ]]; then
        (
            set -o noclobber
            cpu_run htp_reproduction.stage3_equant_pilot10_eval --city "$city" --variant "$variant" \
                --manifest "$manifest" --tokenizer "$rq_run" "${fitted[@]}" --output "$distortion" \
                >"artifacts/logs/${distortion##*/}.log" 2>&1
        )
    fi
    jq -e --slurpfile model "$native_run/run.json" --arg city "$city" --arg variant "$variant" --arg arm "$quantizer" '
        .status == "completed" and .city == $city and .variant == $variant and .method == $arm
        and .test_dispatch_allowed == false and .model_provenance == $model[0]
    ' "$distortion/run.json" >/dev/null
    if [[ ! -e "$candidate" ]]; then
        (
            set -o noclobber
            cpu_run htp_reproduction.stage3_equant_pilot10_corpus --city "$city" --variant "$variant" \
                --quantizer "$quantizer" "${fitted[@]}" \
                --snapshot artifacts/portable_sft/e3_all_tasks_20261121_attempt2/transfer_manifest.json \
                --snapshot-sha256 f8a94199924be097c8a3c89e3c8f9e898548b9db61ef5fb47e3a72055850dcdf \
                --output "$candidate" >"artifacts/logs/${candidate##*/}.log" 2>&1
        )
    fi
    jq -e --arg fit_sha "$native_sha" --arg city "$city" --arg variant "$variant" --arg arm "$quantizer" '
        .status == "completed" and .city == $city and .variant == $variant and .quantizer == $arm
        and .test_dispatch_allowed == false and .model_provenance.run_sha256 == $fit_sha
    ' "$candidate/run.json" >/dev/null
    if [[ "$prepare" == true ]]; then
        sha256sum "$distortion/run.json" "$candidate/run.json"
        exit 0
    fi
    common=(--corpus "$candidate" --corpus-sha256 "$(digest "$candidate/run.json")"
            --control-corpus "$control" --control-corpus-sha256 "$control_sha")
fi

idle_gpu
printf 'E-quant %s Qwen engineering and SFT\n' "$quantizer"
trainer=htp_reproduction.stage3_equant_pilot10_sft
gpu_run "$trainer" "${common[@]}" --gpu "$gpu" --mode engineering \
    --output "$engineering" >"artifacts/logs/${engineering##*/}.log" 2>&1
gpu_run "$trainer" "${common[@]}" --gpu "$gpu" --mode full --engineering-run "$engineering" \
    --output "$sft" >"artifacts/logs/${sft##*/}.log" 2>&1
test "$(jq -er .status "$sft/run.json")" = completed
sft_sha=$(digest "$sft/run.json")
cpu_run htp_reproduction.verify_stage3_equant_pilot10_sft --sft-run "$sft" --sft-sha256 "$sft_sha" \
    --output "$terminal" >"artifacts/logs/${terminal##*/}.log" 2>&1
test "$(jq -er .status "$terminal")" = passed
if [[ "$sft_only" == true ]]; then
    sha256sum "$sft/run.json" "$terminal"
    exit 0
fi
gpu_run htp_reproduction.stage3_equant_pilot10_generate --operation infer --gpu "$gpu" \
    --sft-run "$sft" --sft-sha256 "$sft_sha" --terminal "$terminal" --terminal-sha256 "$(digest "$terminal")" \
    --output "$inference" >"artifacts/logs/${inference##*/}.log" 2>&1
test "$(jq -er .status "$inference/run.json")" = completed
cpu_run htp_reproduction.stage3_equant_pilot10_generate --operation score --inference "$inference" \
    --inference-sha256 "$(digest "$inference/run.json")" --output "$score" >"artifacts/logs/${score##*/}.log" 2>&1
test "$(jq -er .status "$score/run.json")" = completed
sha256sum "$score/run.json" "$score/metrics.json"
