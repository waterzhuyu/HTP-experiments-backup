#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 5 || $# -gt 6 || ! $1 =~ ^(chengdu|porto)$ ||
      ! $2 =~ ^(teacher|baseline|distill|distill_weak)$ || $3 != --gpu ||
      ! $4 =~ ^[0-9]+$ || ! $5 =~ ^[a-zA-Z0-9_]+$ ]]; then
  echo "Usage: bash $0 CITY {teacher|baseline|distill|distill_weak} --gpu PHYSICAL_GPU ATTEMPT [RELEASED_FEATURES]" >&2
  exit 2
fi
cd "$(dirname "$0")/.."
if [[ -n $(git status --porcelain) ]]; then
  echo 'Commit changes before dispatching a recorded run.' >&2
  exit 2
fi
city=$1
phase=$2
gpu=$4
attempt=$5
released=${6:-}
if [[ $phase == distill || $phase == distill_weak ]]; then
  [[ -n "$released" ]]
else
  [[ -z "$released" ]]
fi
digest() {
  sha256sum "$1" | cut -d' ' -f1
}
check_new() {
  for path in "$@"; do
    if [[ -e "$path" ]]; then
      echo "Use a new attempt ID because $path exists." >&2
      exit 2
    fi
  done
}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="$gpu"
uv run --frozen python - "$gpu" <<'PY'
import sys
from htp_reproduction.diagnose_pilot10_sft_replay import idle_unreserved
idle_unreserved(int(sys.argv[1]))
PY
prefix="stage3_${city}_e4_pilot10"
if [[ $phase == teacher ]]; then
  target="artifacts/runs/${city}/${prefix}_start_teacher_seed42_20261122_${attempt}"
  feature_dir="artifacts/diagnostics/${prefix}_start_features_seed42_20261122_${attempt}"
  inputs="artifacts/diagnostics/stage3_${city}_e4_start_pilot10_teacher_inputs_seed42_20261122_attempt2"
  log="artifacts/logs/${target##*/}"
  check_new "$target" "$feature_dir" "$log.log" "$log.features.log"
  uv run --frozen python -m htp_reproduction.stage3_e4_start_pilot10_teacher     --city "$city" --mode full --gpu "$gpu" --inputs "$inputs" --inputs-sha256 "$(digest "$inputs/run.json")"     --output "$target" >"$log.log" 2>&1
  uv run --frozen python -m htp_reproduction.stage3_e4_start_pilot10_features     --city "$city" --mode full --gpu "$gpu" --teacher "$target" --teacher-sha256 "$(digest "$target/run.json")"     --output "$feature_dir" >"$log.features.log" 2>&1
else
  target="artifacts/runs/${city}/${prefix}_${phase}_student_seed42_20261122_${attempt}"
  terminal="artifacts/checks/${target##*/}_terminal.json"
  packet="artifacts/stage3_tasks/${prefix}_train_packet_seed42_20261122_attempt1"
  log="artifacts/logs/${target##*/}"
  check_new "$target" "$terminal" "$log.log" "$log.terminal.log"
  extra=()
  if [[ -n "$released" ]]; then
    extra=(--features "$released" --features-sha256 "$(digest "$released/run.json")")
  fi
  uv run --frozen python -m htp_reproduction.stage3_e4_pilot10_student_sft     --mode full --arm "$phase" --gpu "$gpu" --packet "$packet" --packet-sha256 "$(digest "$packet/run.json")"     "${extra[@]}" --output "$target" >"$log.log" 2>&1
  CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1     uv run --frozen python -m htp_reproduction.verify_stage3_e4_pilot10_student_sft       --run "$target" --run-sha256 "$(digest "$target/run.json")" --output "$terminal" >"$log.terminal.log" 2>&1
fi
