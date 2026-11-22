#!/usr/bin/env bash
# Infer or score a Porto E-POI validation arm without repeating its training.
set -euo pipefail

usage() {
    printf 'Usage: bash %s infer TASK ARM SFT TERMINAL --gpu GPU OUTPUT\n' "$0" >&2
    printf '       bash %s score TASK ARM PREDICTIONS OUTPUT\n' "$0" >&2
    exit 2
}
if [[ $# -lt 3 ]]; then usage; fi
operation=$1
task=$2
arm=$3
[[ "$task" =~ ^(given_route|next_road)$ && "$arm" =~ ^(masked|poi)$ ]] || usage
case "$operation" in
    infer)
        [[ $# == 8 && $6 == --gpu && $7 =~ ^[0-9]+$ ]] || usage
        sft=$4
        terminal=$5
        gpu=$7
        output=$8
        ;;
    score)
        [[ $# == 5 ]] || usage
        predictions=$4
        output=$5
        ;;
    *) usage ;;
esac
cd "$(dirname "$0")/.."
test -z "$(git status --porcelain)"
corpus=artifacts/stage3_tasks/stage3_porto_e_poi_pilot10_pairs_seed42_20261122_attempt1
proof=artifacts/checks/stage3_porto_e_poi_pilot10_pairs_seed42_20261122_attempt1_verified.json
csha=d9a53b90fedfaa70da8e38b7c6ce9504fe80e1471cd6ecf075dc5aeb38a683b8
psha=bb478a4480f3f5c217a42979934f06590bf28346a3d2dc54d0562b2d2133988d
common=(--corpus "$corpus" --corpus-sha256 "$csha" --verification "$proof" --verification-sha256 "$psha"
        --task "$task" --arm "$arm" --output "$output")
digest() { sha256sum "$1" | cut -d' ' -f1; }

log="artifacts/logs/${output##*/}.log"
if [[ -e "$output" || -e "$log" ]]; then
    printf 'Use a new attempt because %s or %s already exists.\n' "$output" "$log" >&2
    exit 2
fi
mkdir -p artifacts/logs
export TOKENIZERS_PARALLELISM=false
set -o noclobber
if [[ "$operation" == infer ]]; then
    sha=$(digest "$sft/run.json")
    terminal_sha=$(digest "$terminal")
    jq -e --arg sha "$sha" --arg arm "$arm" --arg task "$task" --arg csha "$csha" '
        .kind == "stage3_porto_e_poi_pilot10_sft_terminal" and .status == "passed"
        and .test_dispatch_allowed == false and .arm == $arm and .task == $task
        and .source_run_sha256 == $sha and .corpus_sha256 == $csha
    ' "$terminal" >/dev/null
    deadline=$(( SECONDS + 21600 ))
    while (( SECONDS < deadline )); do
        read -r uuid memory util < <(nvidia-smi -i "$gpu" --query-gpu=uuid,memory.used,utilization.gpu \
            --format=csv,noheader,nounits | tr -d ' ' | tr ',' ' ')
        jobs=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits)
        if [[ "$util" == 0 && "$memory" =~ ^[0-9]+$ && "$jobs" != *"$uuid"* ]] && (( memory <= 24 )); then
            CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
                uv run --frozen python -m htp_reproduction.stage3_e_poi_pilot10_eval "${common[@]}" \
                --operation infer --gpu "$gpu" --sft-run "$sft" --sft-sha256 "$sha" --terminal "$terminal" \
                --terminal-sha256 "$terminal_sha" >"$log" 2>&1
            break
        fi
        sleep 30
    done
    if [[ ! -f "$output/run.json" ]]; then
        printf 'No idle GPU %s before the inference deadline.\n' "$gpu" >&2
        exit 3
    fi
else
    CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        nice -n 10 ionice -c 3 uv run --frozen python -m htp_reproduction.stage3_e_poi_pilot10_eval \
        "${common[@]}" --operation score --predictions "$predictions" \
        --predictions-sha256 "$(digest "$predictions/run.json")" >"$log" 2>&1
fi
test "$(jq -er .status "$output/run.json")" = completed
sha256sum "$output/run.json"
