#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: bash $0 [--sft-only|--infer-only] {chengdu|porto} {neutral|style} --gpu PHYSICAL_GPU ATTEMPT [--variant {E3-a|E3-c}]" >&2
  exit 2
}

phase=all
case ${1-} in
  --sft-only) phase=sft; shift ;;
  --infer-only) phase=infer; shift ;;
esac

if [[ ( $# != 5 && $# != 7 ) || ! ${1-} =~ ^(chengdu|porto)$ || ! ${2-} =~ ^(neutral|style)$ ||
      ${3-} != --gpu || ! ${4-} =~ ^[0-9]+$ || ! ${5-} =~ ^[a-zA-Z0-9_]+$ ]]; then
  usage
fi
if [[ $# == 7 && ( $6 != --variant || ! $7 =~ ^(E3-a|E3-c)$ ) ]]; then
  usage
fi
variant=${7-E3-c}

cd "$(dirname "$0")/.."
if [[ -n $(git status --porcelain) ]]; then
  echo "Commit workspace changes before launching a recorded experiment." >&2
  exit 2
fi

city=$1
arm=$2
gpu=$4
attempt=$5
stem="stage3_${city}_e_style_pilot10"
if [[ $variant == E3-a ]]; then
  stem+="_e3a"
fi
cohort="${stem}_route_pairs_seed42_20261122_attempt1"
corpus="artifacts/stage3_tasks/$cohort"
pair_check="artifacts/checks/${cohort}_verified.json"
run="${stem}_${arm}_seed42_20261122_${attempt}"
engineering="artifacts/checks/${run}_engineering"
full="artifacts/runs/${city}/${run}_sft"
terminal="artifacts/checks/${run}_sft_terminal.json"
emitted="artifacts/inference/${run}_blind_val"
log_prefix="artifacts/logs/$run"

digest() {
  sha256sum "$1" | cut -d' ' -f1
}

if [[ $phase == infer ]]; then
  new_paths=("$emitted" "${log_prefix}_blind_val.log")
else
  new_paths=("$engineering" "$full" "$terminal" "$emitted" "${log_prefix}_engineering.log"
             "${log_prefix}_sft.log" "${log_prefix}_terminal.log" "${log_prefix}_blind_val.log")
fi
for path in "${new_paths[@]}"; do
  if [[ -e $path ]]; then
    echo "Use a new attempt ID because $path exists." >&2
    exit 2
  fi
done
if [[ $phase == infer && ( ! -f $full/run.json || ! -f $terminal ) ]]; then
  echo "Inference requires completed SFT and its independent terminal receipt." >&2
  exit 2
fi

corpus_sha=$(digest "$corpus/run.json")
pair_check_sha=$(digest "$pair_check")
common=(--arm "$arm" --corpus "$corpus" --corpus-sha256 "$corpus_sha"
        --verification "$pair_check" --verification-sha256 "$pair_check_sha")
train=(uv run --frozen python -m htp_reproduction.stage3_e_style_pilot10_sft
       --city "$city" --variant "$variant" "${common[@]}" --gpu "$gpu")

CUDA_VISIBLE_DEVICES=$gpu uv run --frozen python - "$gpu" <<'PY'
import sys
from htp_reproduction.diagnose_pilot10_sft_replay import idle_unreserved
idle_unreserved(int(sys.argv[1]))
PY

if [[ $phase != infer ]]; then
  CUDA_VISIBLE_DEVICES=$gpu "${train[@]}" --mode engineering --output "$engineering" >"${log_prefix}_engineering.log" 2>&1
  CUDA_VISIBLE_DEVICES=$gpu "${train[@]}" --mode full --engineering-run "$engineering" --output "$full" >"${log_prefix}_sft.log" 2>&1

  sft_sha=$(digest "$full/run.json")
  CUDA_VISIBLE_DEVICES='' uv run --frozen python -m htp_reproduction.verify_stage3_e_style_pilot10_sft \
    --sft-run "$full" --sft-sha256 "$sft_sha" --engineering-run "$engineering" --output "$terminal" >"${log_prefix}_terminal.log" 2>&1
fi

if [[ $phase == sft ]]; then
  exit 0
fi

sft_sha=$(digest "$full/run.json")
CUDA_VISIBLE_DEVICES=$gpu uv run --frozen python -m htp_reproduction.stage3_e_style_pilot10_infer \
  --mode infer --gpu "$gpu" "${common[@]}" --sft-run "$full" --sft-sha256 "$sft_sha" \
  --terminal "$terminal" --terminal-sha256 "$(digest "$terminal")" --output "$emitted" >"${log_prefix}_blind_val.log" 2>&1
