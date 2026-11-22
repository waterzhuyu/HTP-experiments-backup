#!/usr/bin/env bash
# Score a completed Chengdu-source E2 VAL run with the authoritative local references.
set -euo pipefail
if [[ $# != 4 || ! $1 =~ ^(porto|chengdu)$ || ! $2 =~ ^(raw|factors)$ ]]; then
    printf 'Usage: bash %s TARGET REPRESENTATION PREDICTIONS SCORE_OUTPUT\n' "$0" >&2
    exit 2
fi
cd "$(dirname "$0")/.."
test -z "$(git status --porcelain)"
target=$1
rep=$2
predictions=$(realpath -e "$3")
output=$4
[[ "$(dirname "$predictions")" == "$PWD/artifacts/inference" && "$output" == artifacts/diagnostics/* ]]
corpus=artifacts/stage3_tasks/stage3_e2_pilot10_qwen_route_corpus_seed42_20261122_attempt1
corpus_sha=c193be55d003dad809f079e3302d8d82dff77b462ef8c3d3e11ed19224de6c26
conditions="artifacts/diagnostics/stage4_${target}_pilot10_od_conditions_seed42_20261122_attempt1"
domain=()
if [[ "$target" == porto ]]; then
    module=htp_reproduction.stage3_e2_pilot10_cross_city_eval
    conditions_sha=8590c1aa8a3d76ddc0f58b35e9cde9de2566a360b9f14aa15329d662963c11e5
else
    module=htp_reproduction.stage3_e2_pilot10_route_eval
    conditions_sha=ddfd5fd94f98302e9f5c1b65fb5419df5e3a1aab321e90f9c754ae73284d3457
    domain=(--domain chengdu --decode graph)
fi
file="$predictions/run.json"
jq -e --arg rep "$rep" --arg target "$target" '
    .operation == "infer" and .status == "completed" and .split == "validation"
    and .test_dispatch_allowed == false and .seed == 42
    and ((.contract.source_domain // .source_domain) == "chengdu")
    and ((.contract.target_domain // .domain) == $target)
    and ((.contract.representation // .representation) == $rep)
' "$file" >/dev/null
mkdir -p artifacts/logs
log="artifacts/logs/${output##*/}.log"
if [[ -e "$log" || -e "$output" ]]; then
    printf 'Use a fresh scoring output path. %s or %s already exists.\n' "$log" "$output" >&2
    exit 2
fi
set -o noclobber
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
    nice -n 10 ionice -c 3 uv run --frozen python -m "$module" --operation score --representation "$rep" \
    --corpus "$corpus" --corpus-sha256 "$corpus_sha" --conditions "$conditions" \
    --conditions-sha256 "$conditions_sha" "${domain[@]}" --predictions "$predictions" \
    --predictions-sha256 "$(sha256sum "$file" | cut -d' ' -f1)" --output "$output" >"$log" 2>&1
test "$(jq -er .status "$output/run.json")" = completed
sha256sum "$output/run.json"
