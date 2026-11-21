#!/usr/bin/env bash
# Run one matched D5 arm with the same SFT and effective inference policy as west factors attempt1.
set -euo pipefail

if [[ $# != 5 || ! $1 =~ ^porto_(west|east)$ || ! $2 =~ ^(raw|factors)$ ||
      $3 != --gpu || ! $4 =~ ^[0-9]+$ || ! $5 =~ ^[1-9][0-9]*$ ]]; then
    echo "Usage: bash $0 {porto_west|porto_east} {raw|factors} --gpu PHYSICAL_GPU ATTEMPT_NUMBER" >&2
    exit 2
fi
cd "$(dirname "$0")/.."
if [[ -n $(git status --porcelain) ]]; then
    echo 'Commit workspace changes before launching a recorded experiment.' >&2
    exit 2
fi

domain=$1
representation=$2
gpu=$4
attempt=$5
card_name=$(nvidia-smi -i "$gpu" --query-gpu=name --format=csv,noheader)
case "$card_name" in
    *4090*) hardware=4090s ;;
    *3090*) hardware=3090s ;;
    *) hardware=cuda ;;
esac
run="stage3_e2_${domain}_${representation}_qwen_math_${hardware}_seed42"
corpus=artifacts/stage3_tasks/stage3_e2_pilot10_qwen_route_corpus_seed42_20261122_attempt1
corpus_sha=c193be55d003dad809f079e3302d8d82dff77b462ef8c3d3e11ed19224de6c26
engineering="artifacts/checks/${run}_engineering_attempt$attempt"
full="artifacts/runs/porto/${run}_sft_attempt$attempt"

for p in "$engineering" "$full" "artifacts/checks/${full##*/}_validation_terminal_attempt$attempt.json" \
    "artifacts/logs/${engineering##*/}.log" "artifacts/logs/${full##*/}.log"; do
    if [[ -e "$p" ]]; then
        echo "Use a new attempt ID because $p exists." >&2
        exit 2
    fi
done

if [[ $(sha256sum "$corpus/run.json" | cut -d' ' -f1) != "$corpus_sha" ]]; then
    echo "Frozen regional corpus fingerprint differs." >&2
    exit 2
fi
common=(--domain "$domain" --representation "$representation"
        --corpus "$corpus" --corpus-sha256 "$corpus_sha" --gpu "$gpu")

export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES="$gpu"
uv run --frozen python - "$gpu" <<'PY'
import sys
from htp_reproduction.diagnose_pilot10_sft_replay import idle_unreserved
idle_unreserved(int(sys.argv[1]))
PY
uv run --frozen python -m htp_reproduction.stage3_e2_pilot10_route_sft "${common[@]}" \
    --mode engineering --output "$engineering" >"artifacts/logs/${engineering##*/}.log" 2>&1
uv run --frozen python -m htp_reproduction.stage3_e2_pilot10_route_sft "${common[@]}" \
    --mode full --engineering-run "$engineering" --output "$full" >"artifacts/logs/${full##*/}.log" 2>&1

exec bash scripts/run_e2_porto_region_qwen_validation.sh "$full" "$engineering" 0 "$gpu" "$attempt"
