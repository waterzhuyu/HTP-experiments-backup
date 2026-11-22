#!/usr/bin/env bash
# Validate or infer a transferred full Porto SFT without the native data scorer.
set -euo pipefail
usage() {
    printf 'Usage: %s check {E3-a|E3-b|E3-c} ATTEMPT\n' "$0" >&2
    printf '       %s infer {E3-a|E3-b|E3-c} ATTEMPT PHYSICAL_GPU\n' "$0" >&2
    exit 2
}
[[ $# -ge 3 && $1 =~ ^(check|infer)$ && $2 =~ ^E3-[abc]$ && $3 =~ ^[a-zA-Z0-9_]+$ ]] || usage
if [[ $1 == infer ]]; then [[ $# == 4 && $4 =~ ^[0-9]+$ ]] || usage; else [[ $# == 3 ]] || usage; fi
mode=$1
variant=$2
attempt=$3
cd "$(dirname "$0")/.."
test -z "$(git status --porcelain)"
slug=${variant,,}
slug=${slug/-/}
stem=stage2_porto_"$slug"_destination_pilot10
sft=artifacts/runs/porto/"$stem"_portable_math_4090s_seed42_sft_attempt1
terminal=artifacts/checks/"$stem"_portable_math_4090s_seed42_sft_terminal_attempt1.json
snapshot=artifacts/portable_sft/e3_all_tasks_20261121_attempt2/transfer_manifest.json
receipt=artifacts/checks/"$stem"_val_backup_ready_seed42_"$attempt".json
out=artifacts/inference/"$stem"_val_seed42_"$attempt"
digest() { sha256sum "$1" | cut -d' ' -f1; }
sft_sha=$(digest "$sft/run.json")
terminal_sha=$(digest "$terminal")
snapshot_sha=$(jq -er .transfer_manifest_sha256 "$sft/run.json")
test "$(digest "$snapshot")" = "$snapshot_sha"
[[ "$(jq -r '.status + ":" + .variant + ":" + .source_run_sha256' "$terminal")" == "passed:$variant:$sft_sha" ]]
common=(--sft-run "$sft" --verification "$terminal" --snapshot "$snapshot" --snapshot-sha256 "$snapshot_sha")
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ $mode == check ]]; then
    CUDA_VISIBLE_DEVICES='' uv run --frozen python scripts/check_stage2_porto_destination_val_backup.py \
      --variant "$variant" "${common[@]}" --sft-run-sha256 "$sft_sha" \
      --verification-sha256 "$terminal_sha" --output "$receipt"
    sha256sum "$receipt"
    exit
fi
jq -e --arg sha "$sft_sha" --arg term "$terminal_sha" --arg snap "$snapshot_sha" --arg v "$variant" '
    .kind=="stage2_porto_destination_val_backup_readiness" and .status=="passed" and .variant==$v
    and .sft_sha256==$sha and .verification_sha256==$term and .snapshot_sha256==$snap
    and .optimizer_steps==1606 and .selected_unique_validation_rows==2422
    and .test_dispatch_allowed==false and .validation_model_calls==0
' "$receipt" >/dev/null
gpu=$4
test ! -e "$out"
CUDA_VISIBLE_DEVICES='' uv run --frozen python -c \
  'import sys; from htp_reproduction.diagnose_pilot10_sft_replay import idle_unreserved; idle_unreserved(int(sys.argv[1]))' "$gpu"
CUDA_VISIBLE_DEVICES="$gpu" uv run --frozen python -m htp_reproduction.stage2_pilot10_portable_inference \
  "${common[@]}" --gpu "$gpu" --output "$out"
sha256sum "$out/run.json"
