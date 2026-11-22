#!/usr/bin/env bash
# Run local portable VAL inference, followed by the verified CPU scoring path.
set -euo pipefail
if [[ $# != 4 || ! $3 =~ ^[0-9]+$ || ! $4 =~ ^[a-zA-Z0-9_]+$ ]]; then
    printf 'Usage: %s SFT_RUN TERMINAL PHYSICAL_GPU ATTEMPT\n' "$0" >&2
    exit 2
fi
cd "$(dirname "$0")/.."
test -z "$(git status --porcelain)"

sft=$(realpath -e "$1")
terminal=$(realpath -e "$2")
gpu=$3
attempt=$4
[[ "$sft" == "$PWD/artifacts/runs/"* && "$terminal" == "$PWD/artifacts/checks/"* ]]
digest() {
    sha256sum "$1" | cut -d' ' -f1
}
r="$sft/run.json"
city=$(jq -er '.city' "$r")
variant=$(jq -er '.variant' "$r")
task=$(jq -er '.task' "$r")
case "$city:$variant:$task" in
    chengdu:E3-[abc]:given_route|porto:E3-[abc]:given_route|chengdu:E3-[abc]:destination|porto:E3-[abc]:destination) ;;
    *) printf 'Unsupported Stage 2 arm: %s %s %s\n' "$city" "$variant" "$task" >&2; exit 2 ;;
esac
jq -e '.kind == "stage2_pilot10_sft" and .status == "completed" and .mode == "full"
       and .seed == 42 and .data_fraction == 0.1 and .test_dispatch_allowed == false' "$r" >/dev/null
sft_sha=$(digest "$r")
jq -e --arg sft "$sft" --arg sha "$sft_sha" --arg city "$city" --arg variant "$variant" --arg task "$task" '
    .kind == "stage2_pilot10_portable_sft_terminal" and .status == "passed"
    and .sft_run == $sft and .source_run_sha256 == $sha
    and .city == $city and .variant == $variant and .task == $task
    and .test_dispatch_allowed == false
' "$terminal" >/dev/null
snapshot=$(jq -er '.transfer_manifest' "$r")
snapshot_sha=$(jq -er '.transfer_manifest_sha256' "$r")
[[ "$(realpath -e "$snapshot")" == "$PWD/artifacts/portable_sft/"* ]]
test "$(digest "$snapshot")" = "$snapshot_sha"

layout="${variant,,}"
stem="stage2_${city}_${layout/-/}_${task}_pilot10"
inference="artifacts/inference/${stem}_val_seed42_${attempt}"
decoded="artifacts/diagnostics/${stem}_portable_decode_seed42_${attempt}"
scored="artifacts/diagnostics/${stem}_portable_score_seed42_${attempt}"
outputs=("$inference" "$scored")
if [[ "$task" == given_route ]]; then outputs+=("$decoded"); fi
for path in "${outputs[@]}"; do
    if [[ -e "$path" || -e "artifacts/logs/${path##*/}.log" ]]; then
        printf 'Use a new attempt ID because %s has an existing output or log.\n' "$path" >&2
        exit 2
    fi
done

mkdir -p artifacts/logs
printf 'VAL inference %s, followed by CPU score %s\n' "$inference" "$scored"
TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    uv run --frozen python -m htp_reproduction.stage2_pilot10_portable_inference \
        --sft-run "$sft" --verification "$terminal" --snapshot "$snapshot" --snapshot-sha256 "$snapshot_sha" \
        --gpu "$gpu" --output "$inference" >"artifacts/logs/${inference##*/}.log" 2>&1
test "$(jq -er '.status' "$inference/run.json")" = completed

common=(--inference-run "$inference" --inference-sha256 "$(digest "$inference/run.json")"
        --sft-verification "$terminal" --sft-verification-sha256 "$(digest "$terminal")"
        --snapshot "$snapshot" --snapshot-sha256 "$snapshot_sha")
export TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ "$task" == given_route ]]; then
    nice -n 10 ionice -c 3 uv run --frozen python -m htp_reproduction.stage2_pilot10_portable_evaluate \
        --mode decode "${common[@]}" --output "$decoded" >"artifacts/logs/${decoded##*/}.log" 2>&1
    test "$(jq -er '.status' "$decoded/run.json")" = completed
    common+=(--decode-run "$decoded" --decode-sha256 "$(digest "$decoded/run.json")")
fi
nice -n 10 ionice -c 3 uv run --frozen python -m htp_reproduction.stage2_pilot10_portable_evaluate \
    --mode score "${common[@]}" --output "$scored" >"artifacts/logs/${scored##*/}.log" 2>&1
test "$(jq -er '.status' "$scored/run.json")" = completed
sha256sum "$scored/run.json" "$scored/metrics.json"
