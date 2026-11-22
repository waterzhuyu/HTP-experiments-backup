#!/usr/bin/env bash
# Run one selected E-quant arm through native distortion and given-route VAL.
set -euo pipefail
if [[ $# != 7 || ! $1 =~ ^(chengdu|porto)$ || ! $2 =~ ^E3-[abc]$ ||
      ! $4 =~ ^[0-9a-f]{64}$ || ! $5 =~ ^(rq|vq512|fsq512)$ ||
      ! $6 =~ ^[0-9]+$ || ! $7 =~ ^[a-zA-Z0-9_]+$ ]]; then
    printf 'Usage: %s CITY E3_VARIANT RQ_CORPUS RQ_SHA QUANTIZER PHYSICAL_GPU ATTEMPT\n' "$0" >&2
    exit 2
fi
cd "$(dirname "$0")/.."
test -z "$(git status --porcelain)"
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
paths=("$engineering" "$sft" "$terminal" "$inference" "$score")
if [[ "$quantizer" != rq ]]; then paths+=("$native_run" "$distortion" "$candidate"); fi
for path in "${paths[@]}"; do
    if [[ -e "$path" || -e "artifacts/logs/${path##*/}.log" ]]; then
        printf 'Use a new attempt ID because %s has an existing output or log.\n' "$path" >&2
        exit 2
    fi
done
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

common=(--corpus "$control" --corpus-sha256 "$control_sha")
if [[ "$quantizer" != rq ]]; then
    printf 'E-quant native %s training on GPU %s\n' "$quantizer" "$gpu"
    gpu_run htp_reproduction.stage3_equant_pilot10_train --city "$city" --variant "$variant" \
        --quantizer "$quantizer" --gpu "$gpu" --manifest "$manifest" --output "$native_run" \
        >"artifacts/logs/${native_run##*/}.log" 2>&1
    test "$(jq -er .status "$native_run/run.json")" = completed
    native_sha=$(digest "$native_run/run.json")
    fitted=(--equant-run "$native_run" --equant-sha256 "$native_sha")
    cpu_run htp_reproduction.stage3_equant_pilot10_eval --city "$city" --variant "$variant" \
        --manifest "$manifest" --tokenizer "$rq_run" "${fitted[@]}" --output "$distortion" \
        >"artifacts/logs/${distortion##*/}.log" 2>&1
    test "$(jq -er .status "$distortion/run.json")" = completed
    cpu_run htp_reproduction.stage3_equant_pilot10_corpus --city "$city" --variant "$variant" \
        --quantizer "$quantizer" "${fitted[@]}" \
        --snapshot artifacts/portable_sft/e3_all_tasks_20261121_attempt2/transfer_manifest.json \
        --snapshot-sha256 f8a94199924be097c8a3c89e3c8f9e898548b9db61ef5fb47e3a72055850dcdf \
        --output "$candidate" >"artifacts/logs/${candidate##*/}.log" 2>&1
    common=(--corpus "$candidate" --corpus-sha256 "$(digest "$candidate/run.json")"
            --control-corpus "$control" --control-corpus-sha256 "$control_sha")
fi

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
gpu_run htp_reproduction.stage3_equant_pilot10_generate --operation infer --gpu "$gpu" \
    --sft-run "$sft" --sft-sha256 "$sft_sha" --terminal "$terminal" --terminal-sha256 "$(digest "$terminal")" \
    --output "$inference" >"artifacts/logs/${inference##*/}.log" 2>&1
test "$(jq -er .status "$inference/run.json")" = completed
cpu_run htp_reproduction.stage3_equant_pilot10_generate --operation score --inference "$inference" \
    --inference-sha256 "$(digest "$inference/run.json")" --output "$score" >"artifacts/logs/${score##*/}.log" 2>&1
test "$(jq -er .status "$score/run.json")" = completed
sha256sum "$score/run.json" "$score/metrics.json"
