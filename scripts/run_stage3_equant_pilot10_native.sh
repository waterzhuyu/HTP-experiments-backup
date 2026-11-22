#!/usr/bin/env bash
# Fit one selected E3-a E-quant native model on either authorized GPU host.
set -euo pipefail
check=false
if [[ "${1-}" == --check ]]; then
    check=true
    shift
fi
if [[ $# != 4 || ! $1 =~ ^(chengdu|porto)$ || ! $2 =~ ^(vq512|fsq512)$ ||
      ! $3 =~ ^[0-9]+$ || ! $4 =~ ^[a-zA-Z0-9_]+$ ]]; then
    printf 'Usage: %s [--check] CITY QUANTIZER PHYSICAL_GPU ATTEMPT\n' "$0" >&2
    exit 2
fi
cd "$(dirname "$0")/.."
test -z "$(git status --porcelain)"

city=$1
method=$2
gpu=$3
attempt=$4
manifest="artifacts/pilot10/stage234_${city}_pilot10_population_seed42_attempt1"
review=artifacts/diagnostics/stage2_h2_primary_destination_gate_review_seed42_20261122_attempt2/run.json
stem="stage3_equant_${city}_e3a_${method}_pilot10_seed42_${attempt}_tokenizer"
output="artifacts/runs/$city/$stem"
log="artifacts/logs/$stem.log"
digest() { sha256sum "$1" | cut -d' ' -f1; }

test "$(digest "$review")" = 34cc5c2b1e0d413ecb6b392d57125819bd7c3a3535de9c88844e4e70029e0784
jq -e '.status == "completed" and .downstream_reference == "E3-a" and .test_dispatch_allowed == false' "$review" >/dev/null
jq -e --arg city "$city" '
    .kind == "stage234_pilot10_population" and .status == "completed"
    and .city == $city and .seed == 42 and .fraction == .1 and .test_dispatch_allowed == false
' "$manifest/run.json" >/dev/null
test ! -e "$output" && test ! -e "$log"
if [[ "$check" == true ]]; then
    printf 'Authenticated %s E3-a native %s fit. Output %s\n' "$city" "$method" "$output"
    exit 0
fi

jobs=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits)
attrs=$(nvidia-smi -i "$gpu" --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits)
IFS=, read -r uuid memory utilization <<<"${attrs// /}"
if [[ "$utilization" != 0 || ! "$memory" =~ ^[0-9]+$ || "$jobs" == *"$uuid"* ]] || (( memory > 24 )); then
    printf 'GPU %s is occupied.\n' "$gpu" >&2
    exit 3
fi
uv run --frozen python -c 'import sys; from htp_reproduction.diagnose_pilot10_sft_replay import idle_unreserved; idle_unreserved(int(sys.argv[1]))' "$gpu"
mkdir -p artifacts/logs
set -o noclobber
CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2     TOKENIZERS_PARALLELISM=false uv run --frozen python -m htp_reproduction.stage3_equant_pilot10_train     --city "$city" --variant E3-a --quantizer "$method" --gpu "$gpu" --manifest "$manifest" --output "$output" >"$log" 2>&1
jq -e '.status == "completed" and .completed_epochs == 100 and .optimizer_steps == 2600 and .gpu_hours > 0'     "$output/run.json" >/dev/null
sha256sum "$output/run.json"
