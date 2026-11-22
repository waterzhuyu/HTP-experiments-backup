#!/usr/bin/env bash
# One Porto arm, from engineering replay to independently scored validation.
set -euo pipefail
cd /workspace/guozuyu/HTP-full-reproduction-20261113

check_only=false
if [[ ${1-} == --check ]]; then
    check_only=true
    shift
fi
test -z "$(git status --porcelain)"

task="${1:?given_route or next_road}"
arm="${2:?masked or poi}"
gpu="${3:?idle physical GPU index}"
attempt="${4:?new attempt}"
case "$task:$arm" in
    given_route:masked|given_route:poi|next_road:masked|next_road:poi) ;;
    *) exit 2 ;;
esac
[[ "$gpu" =~ ^[0-9]+$ && "$attempt" =~ ^[1-9][0-9]*$ ]]
corpus=artifacts/stage3_tasks/stage3_porto_e_poi_pilot10_pairs_seed42_20261122_attempt1
csha=d9a53b90fedfaa70da8e38b7c6ce9504fe80e1471cd6ecf075dc5aeb38a683b8
proof=artifacts/checks/stage3_porto_e_poi_pilot10_pairs_seed42_20261122_attempt1_verified.json
psha=bb478a4480f3f5c217a42979934f06590bf28346a3d2dc54d0562b2d2133988d

device=$(nvidia-smi -i "$gpu" --query-gpu=name --format=csv,noheader)
case "$device" in
    *3090*) host=3090s ;;
    *4090*) host=4090s ;;
    *) printf 'Unsupported GPU %s\n' "$device" >&2; exit 2 ;;
esac
train_check="artifacts/checks/stage3_porto_e_poi_pilot10_${task}_${arm}_seed42_20261122_preflight_attempt1/run.json"
val_check="artifacts/checks/stage3_porto_e_poi_pilot10_${task}_${arm}_val_preflight_seed42_20261122_attempt1/run.json"
if [[ "$host" == 3090s ]]; then
    train_check="artifacts/checks/stage3_porto_e_poi_pilot10_${task}_${arm}_seed42_20261122_preflight_3090s_attempt1/run.json"
    val_check="artifacts/checks/stage3_porto_e_poi_pilot10_${task}_${arm}_val_preflight_3090s_seed42_20261122_attempt1/run.json"
fi
for receipt in "$train_check" "$val_check"; do
    [[ $(jq -r '.status + ":" + .task + ":" + .arm + ":" + .corpus_sha256 + ":" + .verification_sha256' "$receipt") \
       == "completed:$task:$arm:$csha:$psha" ]]
done
tag="stage3_porto_e_poi_pilot10_${task}_${arm}_math_${host}_seed42"
engineering="artifacts/checks/${tag}_engineering_attempt$attempt"
full="artifacts/runs/porto/${tag}_sft_attempt$attempt"
terminal="artifacts/checks/${tag}_sft_terminal_attempt$attempt.json"
prediction="artifacts/inference/${tag}_val_attempt$attempt"
score="artifacts/diagnostics/${tag}_val_scored_attempt$attempt"
for path in "$engineering" "$full" "$terminal" "$prediction" "$score"; do test ! -e "$path"; done
if [[ "$check_only" == true ]]; then
    printf 'Frozen E-POI inputs verified for %s %s on %s.\n' "$task" "$arm" "$host"
    printf 'Planned training %s\nPlanned inference %s\n' "$full" "$prediction"
    exit 0
fi
CUDA_VISIBLE_DEVICES='' uv run --frozen python -c     'import sys; from htp_reproduction.diagnose_pilot10_sft_replay import idle_unreserved; idle_unreserved(int(sys.argv[1]))' "$gpu"
common=(--corpus "$corpus" --corpus-sha256 "$csha" --verification "$proof" --verification-sha256 "$psha" \
        --task "$task" --arm "$arm")
export TOKENIZERS_PARALLELISM=false
mkdir -p artifacts/logs

CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  uv run --frozen python -m htp_reproduction.stage3_e_poi_pilot10_sft "${common[@]}" \
  --mode engineering --gpu "$gpu" --output "$engineering" > "artifacts/logs/${engineering##*/}.log" 2>&1
CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  uv run --frozen python -m htp_reproduction.stage3_e_poi_pilot10_sft "${common[@]}" \
  --mode full --gpu "$gpu" --engineering-run "$engineering" --output "$full" > "artifacts/logs/${full##*/}.log" 2>&1
sftsha=$(sha256sum "$full/run.json" | cut -d' ' -f1)
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  uv run --frozen python -m htp_reproduction.verify_stage3_e_poi_pilot10_sft \
  --sft-run "$full" --sft-sha256 "$sftsha" --engineering-run "$engineering" \
  --output "$terminal" > "artifacts/logs/${terminal##*/}.log" 2>&1
bash scripts/run_porto_e_poi_pilot10_val_20261122.sh infer "$task" "$arm" "$full" "$terminal"     --gpu "$gpu" "$prediction"
if [[ "$host" == 4090s ]]; then
    exec bash scripts/run_porto_e_poi_pilot10_val_20261122.sh score "$task" "$arm" "$prediction" "$score"
fi
printf 'Completed portable E-POI inference %s\n' "$prediction"
